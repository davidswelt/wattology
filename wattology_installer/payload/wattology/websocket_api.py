"""WebSocket API backing the Wattology Dashboard Settings view."""

from __future__ import annotations

import base64
import datetime as dt
import logging
import math
from typing import Any

import voluptuous as vol

from .config_flow import (
    _CONTROLLABLE_DOMAIN_OPTIONS,
    _async_detect_topology_with_history,
    _build_override_groups,
    _current_assumed_rate,
    _parse_domain_list,
    _parse_sensor_list,
)
from .const import (
    CONF_CIRCUIT_SENSORS,
    CONF_DARK_LOADS,
    CONF_METERED_SENSORS,
    CONF_DEVICE_OVERRIDES,
    CONF_DOMAINS,
    CONF_HOURS,
    CONF_KWH_RATE,
    CONF_PHASE_SENSORS,
    CONF_TOTAL_SENSOR,
    DEFAULT_DOMAINS,
    DEFAULT_HOURS,
    DOMAIN,
    INTEGRATION_VERSION,
)
from .core.backends import TOPOLOGY_PREFETCH_HOURS
from .core.dark_loads import (
    MIN_DARK_LOAD_WATTS,
    dark_load_signatures,
    find_dark_load_collisions,
    normalize_dark_load,
    normalize_dark_loads_list,
)
from .core.topology import (
    check_recorder_config_warnings,
    discover_metered_power_sensors,
    discover_power_meter_topology,
    extract_circuit_phase_map,
    is_virtual_power_sensor,
    validate_topology_from_history,
)
from .energy_dashboard import (
    async_export_wattology_energy_to_dashboard,
    async_read_energy_dashboard_prefs,
    get_energy_dashboard_status_sync,
)
from .ha_native import NativeHAInterface, get_recorder_info_sync, snapshot_ha_context

_LOGGER = logging.getLogger(__name__)


def _find_entry_and_coordinator(hass: Any) -> tuple[Any, Any]:
    """Return `(config_entry, coordinator)` for the active Wattology entry."""
    entries = getattr(getattr(hass, "config_entries", None), "async_entries", None)
    entry_list = entries(DOMAIN) if callable(entries) else []
    entry = entry_list[0] if entry_list else None
    coord = None
    if entry is not None:
        coord = (hass.data.get(DOMAIN) or {}).get(entry.entry_id)
    if coord is None:
        dom_data = hass.data.get(DOMAIN) or {}
        for val in dom_data.values():
            if hasattr(val, "build_fit_config"):
                coord = val
                if entry is None:
                    entry = getattr(val, "entry", None)
                break
    return entry, coord


def _list_power_sensors(hass: Any) -> list[dict[str, str]]:
    """Return all physical HA `sensor.*` entities with `device_class == 'power'`."""
    out: list[dict[str, str]] = []
    if hass is None or getattr(hass, "states", None) is None:
        return out
    platform_map: dict[str, str] = {}
    try:
        from homeassistant.helpers import entity_registry as er

        ent_reg = er.async_get(hass)
        if ent_reg is not None and hasattr(ent_reg, "entities"):
            for ent in ent_reg.entities.values():
                plat = getattr(ent, "platform", None)
                if plat:
                    platform_map[str(ent.entity_id)] = str(plat).strip().lower()
    except Exception:
        pass
    for st in hass.states.async_all():
        eid = str(getattr(st, "entity_id", st.get("entity_id", "") if isinstance(st, dict) else ""))
        if not eid.startswith("sensor."):
            continue
        attrs = getattr(st, "attributes", None) if not isinstance(st, dict) else st.get("attributes")
        attrs = attrs or {}
        if str(attrs.get("device_class") or "").lower() != "power":
            continue
        # Exclude Wattology's own output sensors and virtual Powercalc estimators
        if is_virtual_power_sensor(eid, attrs, platform_map):
            continue
        raw_state = str(getattr(st, "state", st.get("state", "") if isinstance(st, dict) else ""))
        unit = str(attrs.get("unit_of_measurement") or "W")
        name = str(attrs.get("friendly_name") or eid.split(".", 1)[-1].replace("_", " ").title())
        state_disp = f"{raw_state} {unit}" if raw_state not in ("unknown", "unavailable", "") else raw_state
        out.append({"entity_id": eid, "name": name, "state": state_disp})
    out.sort(key=lambda x: x["name"].lower())
    return out


_TRIGGER_ENTITY_DOMAINS = frozenset({
    "automation",
    "button",
    "event",
    "input_boolean",
    "input_button",
    "light",
    "remote",
    "script",
    "switch",
})


def _list_trigger_entities(hass: Any) -> list[dict[str, str]]:
    """Return candidate HA entities that can serve as optional dark-load start triggers."""
    out: list[dict[str, str]] = []
    if hass is None or getattr(hass, "states", None) is None:
        return out
    for st in hass.states.async_all():
        eid = str(getattr(st, "entity_id", st.get("entity_id", "") if isinstance(st, dict) else ""))
        if "." not in eid:
            continue
        dom = eid.split(".", 1)[0].lower()
        if dom not in _TRIGGER_ENTITY_DOMAINS:
            continue
        attrs = getattr(st, "attributes", None) if not isinstance(st, dict) else st.get("attributes")
        attrs = attrs or {}
        if attrs.get("wattology_role") or eid.endswith(("_show_ac_phases", "_show_phase_residuals")):
            continue
        name = str(attrs.get("friendly_name") or eid.split(".", 1)[-1].replace("_", " ").title())
        out.append({"entity_id": eid, "name": name, "domain": dom})
    out.sort(key=lambda x: (x["name"].lower(), x["entity_id"]))
    return out


def build_settings_payload(
    hass: Any,
    *,
    energy_prefs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the full JSON payload consumed by `wattology-settings-card`."""
    entry, coord = _find_entry_and_coordinator(hass)
    opts = dict(getattr(entry, "options", None) or {})
    model = getattr(coord, "model", None) if coord is not None else None
    overrides: dict[str, float] = {
        str(k): float(v)
        for k, v in (opts.get(CONF_DEVICE_OVERRIDES) or {}).items()
        if v is not None and float(v) >= 0.0
    }

    cur_total = str(opts.get(CONF_TOTAL_SENSOR) or "").strip()
    if not cur_total or cur_total.lower() == "auto":
        cur_total = str((model or {}).get("total_sensor") or "")
    if cur_total.startswith("virtual:"):
        cur_total = ""

    det_phases, det_circuits = extract_circuit_phase_map(model)

    cur_phases = _parse_sensor_list(opts.get(CONF_PHASE_SENSORS))
    if not cur_phases and CONF_PHASE_SENSORS not in opts:
        cur_phases = det_phases

    raw_circuits = opts.get(CONF_CIRCUIT_SENSORS)
    if isinstance(raw_circuits, dict):
        cur_circuits = {
            str(c).strip(): [str(p).strip() for p in (ps or []) if str(p).strip() in cur_phases]
            for c, ps in raw_circuits.items()
            if str(c).strip() and not str(c).strip().startswith("virtual:")
        }
    elif CONF_CIRCUIT_SENSORS not in opts:
        cur_circuits = det_circuits
    else:
        cur_circuits = {}

    raw_metered = opts.get(CONF_METERED_SENSORS)
    if isinstance(raw_metered, list):
        cur_metered = _parse_sensor_list(raw_metered)
    elif CONF_METERED_SENSORS not in opts:
        cur_metered = _parse_sensor_list((model or {}).get("metered_sensors"))
    else:
        cur_metered = []

    cur_domains = _parse_domain_list(opts.get(CONF_DOMAINS))
    cur_hours = float(opts.get(CONF_HOURS, DEFAULT_HOURS))
    cur_rate = _current_assumed_rate(hass, coord, opts)

    topo_info: dict[str, Any] = {
        "topology": "unknown",
        "description": "Not yet learned",
        "total_sensor": cur_total or "—",
        "phase_sensors": cur_phases,
        "baseline_total": 0.0,
        "active_loads": 0,
        "r2": None,
        "mae": None,
        "updated_at": None,
    }
    if isinstance(model, dict):
        topo = model.get("meter_topology") or {}
        fit = model.get("fit") or {}
        feats = [f for f in (model.get("features") or []) if float(f.get("watts_total") or 0.0) >= 1.0]
        tot_test = (fit.get("total_metrics_sum_of_phases") or {}).get("test") or {}
        if not tot_test:
            tot_test = (fit.get("total_metrics_direct") or {}).get("test") or {}
        r2 = tot_test.get("r2")
        mae = tot_test.get("mae_w")
        topo_info = {
            "topology": str(topo.get("topology") or "unknown"),
            "description": str(topo.get("description") or topo.get("topology") or "Unknown"),
            "total_sensor": str(model.get("total_sensor") or cur_total or "—"),
            "phase_sensors": _parse_sensor_list(model.get("phase_sensors")),
            "baseline_total": round(float(model.get("baseline_total") or 0.0), 1),
            "active_loads": len(feats),
            "r2": round(float(r2), 2) if r2 is not None else None,
            "mae": round(float(mae), 0) if mae is not None else None,
            "updated_at": model.get("updated_at"),
        }

    # Build group member previews, 95% CI half-widths (1.96 * SE), and thermostatic metadata
    group_member_preview: dict[str, str] = {}
    ci95_by_key: dict[str, float] = {}
    thermo_by_key: dict[str, dict[str, Any]] = {}
    if isinstance(model, dict):
        states_by_id = {}
        if hass is not None and getattr(hass, "states", None) is not None:
            for st in hass.states.async_all():
                eid = str(getattr(st, "entity_id", st.get("entity_id", "") if isinstance(st, dict) else ""))
                if eid:
                    attrs = getattr(st, "attributes", None) if not isinstance(st, dict) else st.get("attributes")
                    states_by_id[eid] = str((attrs or {}).get("friendly_name") or eid.split(".", 1)[-1].replace("_", " ").title())
        for f in model.get("features") or []:
            members = [str(m) for m in (f.get("members") or []) if m]
            gkey = str(f.get("name") or (members[0] if members else ""))
            if len(members) > 1 and gkey:
                names = list(dict.fromkeys(states_by_id.get(m, m) for m in members))
                group_member_preview[gkey] = ", ".join(names)
            raw_se = f.get("watts_se")
            if raw_se is not None and gkey:
                try:
                    se_val = float(raw_se)
                    if se_val >= 0.0:
                        ci95_val = round(1.96 * se_val, 1)
                        ci95_by_key[gkey] = ci95_val
                        if len(members) == 1:
                            ci95_by_key[members[0]] = ci95_val
                except (TypeError, ValueError):
                    pass
            if f.get("thermostatic") and f.get("peak_watts") and gkey:
                try:
                    t_meta = {
                        "peak_watts": round(float(f["peak_watts"]), 0),
                        "duty_cycle": round(float(f.get("duty_cycle") or 0.0), 2),
                    }
                    thermo_by_key[gkey] = t_meta
                    if len(members) == 1:
                        thermo_by_key[members[0]] = t_meta
                except (TypeError, ValueError):
                    pass

    raw_groups = _build_override_groups(hass, coord, overrides)
    rooms_out: list[dict[str, Any]] = []
    for room_name, items in raw_groups.items():
        rooms_out.append({
            "room": room_name,
            "items": [
                {
                    "key": it["key"],
                    "name": it["label"].split(" (modeled ", 1)[0].split(" (inferred ", 1)[0].split(" (unobserved)", 1)[0],
                    "subtext": group_member_preview.get(it["key"]) or (it["key"] if "." in str(it["key"]) else ""),
                    "inferred": round(float(it.get("watts_inferred") or 0.0), 1),
                    "ci95": ci95_by_key.get(it["key"]),
                    "thermostatic": it["key"] in thermo_by_key,
                    "peak_watts": (thermo_by_key.get(it["key"]) or {}).get("peak_watts"),
                    "duty_cycle": (thermo_by_key.get(it["key"]) or {}).get("duty_cycle"),
                    "override": float(it["override"]) if it.get("override") is not None else None,
                }
                for it in items
            ],
        })

    currency = str(getattr(getattr(hass, "config", None), "currency", "USD") or "USD")
    status_str = str(getattr(coord, "status", "initializing") or "initializing")

    uncertain_names = [
        str(u.get("name") or "")
        for u in ((model or {}).get("uncertain_devices") or [])
        if isinstance(u, dict) and u.get("name") and str(u.get("key") or "") not in overrides
    ][:4]

    # Never display stale fit warnings from a previous sensor configuration after
    # the user has already edited/saved a new topology.
    pending_warnings = getattr(coord, "_pending_topology_warnings", None) if coord is not None else None
    if isinstance(pending_warnings, list):
        effective_warnings = list(pending_warnings)
    elif isinstance(model, dict):
        model_tot_raw = str(model.get("total_sensor") or "").strip()
        model_tot_norm = "" if model_tot_raw.startswith("virtual:") else model_tot_raw
        saved_sig = (
            cur_total,
            sorted(cur_phases),
            {k: sorted(v) for k, v in sorted(cur_circuits.items())},
        )
        model_sig = (
            model_tot_norm,
            sorted(det_phases),
            {k: sorted(v) for k, v in sorted(det_circuits.items())},
        )
        effective_warnings = list(model.get("warnings") or []) if saved_sig == model_sig else []
    else:
        effective_warnings = []

    # Surface live HA recorder configuration issues immediately (even while warming_up)
    rec_warnings = check_recorder_config_warnings(
        get_recorder_info_sync(hass),
        cur_total,
        cur_phases + list(cur_circuits.keys()),
    )
    if rec_warnings:
        effective_warnings = list(dict.fromkeys([*rec_warnings, *effective_warnings]))

    # Configured dark loads (enriched with live state + virtual binary_sensor entity_id)
    dark_loads_norm = normalize_dark_loads_list(opts.get(CONF_DARK_LOADS))
    live_now = coord.compute_live_rooms() if (coord is not None and getattr(coord, "model", None)) else None
    active_dark_map = (live_now or {}).get("active_dark_loads") or {}
    dark_eids = coord.get_dark_load_entity_ids() if (coord is not None and hasattr(coord, "get_dark_load_entity_ids")) else {}
    dark_loads_out: list[dict[str, Any]] = []
    for dl in dark_loads_norm:
        dl_id = dl["id"]
        w_live = round(float(active_dark_map.get(dl_id, 0.0)), 1)
        dark_loads_out.append({
            **dl,
            "active": w_live > 0.0,
            "watts_live": w_live,
            "entity_id": dark_eids.get(dl_id, ""),
        })
    dark_collisions = find_dark_load_collisions(dark_loads_norm)
    hyp_dark = list((live_now or {}).get("hypothesized_dark_loads") or [])

    # Available room/area names for the Settings dark-load room selector
    area_names: set[str] = {r["room"] for r in rooms_out if r["room"] not in ("Unobserved Devices", "Other Overrides")}
    for dl in dark_loads_norm:
        if dl.get("area"):
            area_names.add(str(dl["area"]))
    try:
        from homeassistant.helpers import area_registry as ar

        area_reg = ar.async_get(hass)
        if area_reg is not None and hasattr(area_reg, "async_list_areas"):
            for a_obj in area_reg.async_list_areas():
                an = str(getattr(a_obj, "name", "") or "").strip()
                if an:
                    area_names.add(an)
    except Exception:
        pass
    available_areas = sorted(area_names, key=lambda s: (s == "Unassigned", s.lower()))

    return {
        "topology": topo_info,
        "options": {
            "total_sensor": cur_total,
            "phase_sensors": cur_phases,
            "circuit_sensors": cur_circuits,
            "metered_sensors": cur_metered,
            "domains": cur_domains,
            "hours": cur_hours,
            "kwh_rate": cur_rate,
            "device_overrides": overrides,
        },
        "power_sensors": _list_power_sensors(hass),
        "trigger_entities": _list_trigger_entities(hass),
        "all_domains": list(_CONTROLLABLE_DOMAIN_OPTIONS),
        "rooms": rooms_out,
        "available_areas": available_areas,
        "dark_loads": dark_loads_out,
        "dark_load_collisions": dark_collisions,
        "hypothesized_dark_loads": hyp_dark,
        "min_dark_load_watts": MIN_DARK_LOAD_WATTS,
        "uncertain_devices": uncertain_names,
        "warnings": effective_warnings,
        "currency": currency,
        "status": status_str,
        "version": INTEGRATION_VERSION,
        "learning": status_str in ("learning", "fitting", "refitting"),
        "energy_dashboard": get_energy_dashboard_status_sync(hass, entry, coord, energy_prefs=energy_prefs),
    }


async def _async_validate_topology(
    hass: Any,
    total_sensor: str,
    phase_sensors: list[str],
    circuit_sensors: dict[str, list[str]],
) -> list[str]:
    """Quick 48h recorder check for phase/circuit sum & short-history warnings."""
    tot = str(total_sensor or "").strip()
    clean_phases = _parse_sensor_list(phase_sensors)
    phase_set = set(clean_phases)
    clean_circuits = {
        str(c).strip(): [str(p).strip() for p in (ps or []) if str(p).strip() in phase_set]
        for c, ps in (circuit_sensors or {}).items()
        if str(c).strip() and not str(c).strip().startswith("virtual:") and str(c).strip() not in phase_set
    }
    if not tot or tot.lower() == "auto" or tot.startswith("virtual:"):
        return []
    if not clean_phases and not clean_circuits:
        return []
    fetch_ids = list(dict.fromkeys([tot, *clean_phases, *clean_circuits.keys()]))
    snap = snapshot_ha_context(hass)

    def _run_sync() -> list[str]:
        if hass is None:
            return []
        try:
            end = dt.datetime.now(dt.timezone.utc)
            start = end - dt.timedelta(hours=TOPOLOGY_PREFETCH_HOURS)
            ha = NativeHAInterface(hass, snap)
            hist = ha.get_history(fetch_ids, start, end)
        except Exception:
            return []
        if not hist:
            return []
        return validate_topology_from_history(tot, clean_phases, clean_circuits, hist)

    rec = None
    try:
        from homeassistant.components.recorder import get_instance

        rec = get_instance(hass)
    except Exception:
        rec = None
    if rec is not None and hasattr(rec, "async_add_executor_job"):
        return await rec.async_add_executor_job(_run_sync)
    if hass is not None and hasattr(hass, "async_add_executor_job"):
        return await hass.async_add_executor_job(_run_sync)
    return _run_sync()


def _apply_options_update(hass: Any, entry: Any, coord: Any, merged: dict[str, Any]) -> None:
    """Persist updated options on the config entry and refresh live estimates/subscriptions."""
    if entry is not None:
        ce_mgr = getattr(hass, "config_entries", None)
        if ce_mgr is not None and hasattr(ce_mgr, "async_update_entry"):
            # `async_update_entry` triggers `_async_reload_entry` which refreshes subscriptions & live cache.
            ce_mgr.async_update_entry(entry, options=merged)
            return
        entry.options = merged
    if coord is not None:
        try:
            coord._refresh_live_subscription()
            coord.compute_live_rooms(force=True)
            coord.async_set_updated_data(coord._build_payload())
        except Exception as exc:
            _LOGGER.debug("Live refresh after options update skipped: %s", exc)


def async_register_websocket_commands(hass: Any) -> None:
    """Register Wattology WebSocket API commands once per HA instance."""
    if hass.data.get(f"{DOMAIN}_ws_registered"):
        return
    try:
        from homeassistant.components import websocket_api
    except Exception:
        return

    @websocket_api.websocket_command({vol.Required("type"): "wattology/get_config"})
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_get_config(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        energy_prefs = await async_read_energy_dashboard_prefs(hass)
        connection.send_result(msg["id"], build_settings_payload(hass, energy_prefs=energy_prefs))

    @websocket_api.websocket_command(
        {
            vol.Required("type"): "wattology/save_overrides",
            vol.Required("overrides"): {str: vol.Coerce(float)},
            vol.Optional("relearn", default=False): bool,
        }
    )
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_save_overrides(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        entry, coord = _find_entry_and_coordinator(hass)
        if entry is None:
            connection.send_error(msg["id"], "not_found", "Wattology config entry not found")
            return
        clean_ov = {}
        for k, v in (msg.get("overrides") or {}).items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv) and fv >= 0.0:
                clean_ov[str(k)] = round(fv, 1)
        merged = dict(getattr(entry, "options", None) or {})
        merged[CONF_DEVICE_OVERRIDES] = clean_ov
        _apply_options_update(hass, entry, coord, merged)

        if msg.get("relearn") and coord is not None:
            if hasattr(coord, "create_background_task"):
                coord.create_background_task(coord.async_request_refresh(), f"{DOMAIN}_override_refit")
            else:
                hass.async_create_task(coord.async_request_refresh())

        connection.send_result(msg["id"], build_settings_payload(hass))

    @websocket_api.websocket_command(
        {
            vol.Required("type"): "wattology/save_topology",
            vol.Optional("total_sensor", default="auto"): str,
            vol.Optional("phase_sensors", default=[]): [str],
            vol.Optional("circuit_sensors", default={}): {str: [str]},
            vol.Optional("metered_sensors"): [str],
            vol.Optional("domains", default=[]): [str],
            vol.Optional("hours", default=DEFAULT_HOURS): vol.Coerce(float),
            vol.Optional("kwh_rate", default=0.0): vol.Coerce(float),
        }
    )
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_save_topology(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        entry, coord = _find_entry_and_coordinator(hass)
        if entry is None:
            connection.send_error(msg["id"], "not_found", "Wattology config entry not found")
            return
        existing = dict(getattr(entry, "options", None) or {})
        preserved_overrides = dict(existing.get(CONF_DEVICE_OVERRIDES) or {})
        preserved_dark_loads = list(existing.get(CONF_DARK_LOADS) or [])
        clean_phases = _parse_sensor_list(msg.get("phase_sensors"))
        phase_set = set(clean_phases)
        clean_circuits = {
            str(c).strip(): [str(p).strip() for p in (ps or []) if str(p).strip() in phase_set]
            for c, ps in (msg.get("circuit_sensors") or {}).items()
            if str(c).strip() and not str(c).strip().startswith("virtual:") and str(c).strip() not in phase_set
        }
        merged = dict(existing)
        raw_total = str(msg.get("total_sensor") or "").strip()
        if raw_total and raw_total.lower() != "auto":
            clean_total = raw_total
        elif clean_phases or clean_circuits:
            clean_total = "virtual:sum_of_phases"
        else:
            clean_total = "auto"
        merged[CONF_TOTAL_SENSOR] = clean_total
        merged[CONF_PHASE_SENSORS] = clean_phases
        merged[CONF_CIRCUIT_SENSORS] = clean_circuits
        if "metered_sensors" in msg:
            used_topo = {clean_total, *clean_phases, *clean_circuits.keys()}
            merged[CONF_METERED_SENSORS] = [
                m for m in _parse_sensor_list(msg.get("metered_sensors")) if m not in used_topo
            ]
        merged[CONF_DOMAINS] = _parse_domain_list(msg.get("domains"))
        raw_rate = float(msg.get("kwh_rate", 0.0))
        merged[CONF_KWH_RATE] = raw_rate if (math.isfinite(raw_rate) and 0.0 <= raw_rate <= 100.0) else 0.0
        merged[CONF_DEVICE_OVERRIDES] = preserved_overrides
        merged[CONF_DARK_LOADS] = preserved_dark_loads

        model_keys = (
            CONF_TOTAL_SENSOR,
            CONF_PHASE_SENSORS,
            CONF_CIRCUIT_SENSORS,
            CONF_METERED_SENSORS,
            CONF_DOMAINS,
        )
        topology_changed = any(existing.get(k) != merged.get(k) for k in model_keys)
        prev_raw_total = str(existing.get(CONF_TOTAL_SENSOR) or "auto").strip()
        model_total = str(
            ((getattr(coord, "model", None) or {}).get("total_sensor") if coord is not None else "") or ""
        ).strip()
        prev_eff_total = model_total if (prev_raw_total == "auto" and model_total) else prev_raw_total
        if clean_total == "auto":
            total_changed = prev_raw_total != "auto"
        else:
            total_changed = prev_eff_total != clean_total
        _apply_options_update(hass, entry, coord, merged)

        refit_started = False
        if topology_changed and coord is not None:
            # Immediately replace stale warnings from the old model with live validation
            # of the newly saved sensor configuration (cleared once the new fit finishes).
            try:
                coord._pending_topology_warnings = await _async_validate_topology(
                    hass, clean_total, clean_phases, clean_circuits
                )
            except Exception:
                coord._pending_topology_warnings = []
            # Use fresh_start=True when total_sensor changed (old priors were fitted on a
            # different meter), while keeping incremental Kalman warm-start when only phases,
            # circuits, metered devices, or domains changed so rarely-used loads are preserved.
            use_fresh = total_changed and hasattr(coord, "async_request_fresh_refresh")
            coro = coord.async_request_fresh_refresh() if use_fresh else coord.async_request_refresh()
            if hasattr(coord, "create_background_task"):
                coord.create_background_task(coro, f"{DOMAIN}_topology_refit")
            else:
                hass.async_create_task(coro)
            refit_started = True

        payload = build_settings_payload(hass)
        payload["refit_started"] = refit_started
        connection.send_result(msg["id"], payload)

    @websocket_api.websocket_command(
        {
            vol.Required("type"): "wattology/validate_topology",
            vol.Optional("total_sensor", default=""): str,
            vol.Optional("phase_sensors", default=[]): [str],
            vol.Optional("circuit_sensors", default={}): {str: [str]},
        }
    )
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_validate_topology(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        warnings = await _async_validate_topology(
            hass,
            str(msg.get("total_sensor") or ""),
            list(msg.get("phase_sensors") or []),
            dict(msg.get("circuit_sensors") or {}),
        )
        connection.send_result(msg["id"], {"warnings": warnings})

    @websocket_api.websocket_command(
        {
            vol.Required("type"): "wattology/reset_topology",
            vol.Optional("apply", default=True): bool,
        }
    )
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_reset_topology(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        entry, coord = _find_entry_and_coordinator(hass)
        if entry is None:
            connection.send_error(msg["id"], "not_found", "Wattology config entry not found")
            return
        existing = dict(getattr(entry, "options", None) or {})
        preserved_overrides = dict(existing.get(CONF_DEVICE_OVERRIDES) or {})
        preserved_dark_loads = list(existing.get(CONF_DARK_LOADS) or [])

        detected_total = ""
        detected_phases: list[str] = []
        detected_circuits: dict[str, list[str]] = {}
        detected_metered: list[str] = []
        try:
            snap = snapshot_ha_context(hass)
            topo = await _async_detect_topology_with_history(hass)
            detected_total = str(topo.get("total_sensor") or "")
            if detected_total.startswith("virtual:"):
                detected_total = ""
            detected_phases, detected_circuits = extract_circuit_phase_map(topo)
            if "_detected_metered" in topo:
                detected_metered = _parse_sensor_list(topo.get("_detected_metered"))
            else:
                detected_metered = discover_metered_power_sensors(
                    snap["states"],
                    detected_total,
                    detected_phases + list(detected_circuits.keys()),
                    device_map=snap["device_map"],
                    platform_map=snap.get("platform_map"),
                )
        except Exception as exc:
            _LOGGER.debug("History-verified topology detection during reset fell back to auto: %s", exc)

        refit_started = False
        if msg.get("apply", True):
            merged: dict[str, Any] = {
                CONF_TOTAL_SENSOR: "auto",
                CONF_PHASE_SENSORS: "auto",
                CONF_HOURS: DEFAULT_HOURS,
                CONF_DOMAINS: _parse_domain_list(DEFAULT_DOMAINS),
                CONF_DEVICE_OVERRIDES: preserved_overrides,
                CONF_DARK_LOADS: preserved_dark_loads,
            }
            _apply_options_update(hass, entry, coord, merged)
            if coord is not None:
                coord._pending_topology_warnings = []
                coro = (
                    coord.async_request_fresh_refresh()
                    if hasattr(coord, "async_request_fresh_refresh")
                    else coord.async_request_refresh()
                )
                if hasattr(coord, "create_background_task"):
                    coord.create_background_task(coro, f"{DOMAIN}_reset_refit")
                else:
                    hass.async_create_task(coro)
                refit_started = True

        payload = build_settings_payload(hass)
        payload["refit_started"] = refit_started
        payload["detected"] = {
            "total_sensor": detected_total,
            "phase_sensors": detected_phases,
            "circuit_sensors": detected_circuits,
            "metered_sensors": detected_metered,
        }
        connection.send_result(msg["id"], payload)

    @websocket_api.websocket_command(
        {
            vol.Required("type"): "wattology/save_dark_load",
            vol.Optional("dark_load_id"): str,
            vol.Optional("append_to_id"): str,
            vol.Optional("name", default=""): str,
            vol.Optional("area", default="Unassigned"): str,
            vol.Optional("watts_total", default=0.0): vol.Coerce(float),
            vol.Optional("watts_by_phase", default={}): {str: vol.Coerce(float)},
            vol.Optional("phases", default=[]): [str],
            vol.Optional("signatures"): [dict],
            vol.Optional("start_triggers"): [str],
            vol.Optional("dismiss_sig"): str,
        }
    )
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_save_dark_load(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        entry, coord = _find_entry_and_coordinator(hass)
        if entry is None:
            connection.send_error(msg["id"], "not_found", "Wattology config entry not found")
            return
        existing = dict(getattr(entry, "options", None) or {})
        cur_list = normalize_dark_loads_list(existing.get(CONF_DARK_LOADS))
        append_to_id = str(msg.get("append_to_id") or "").strip()
        if append_to_id:
            target = next((d for d in cur_list if d["id"] == append_to_id), None)
            if target is None:
                connection.send_error(msg["id"], "not_found", "Target unmetered appliance not found")
                return
            incoming_sigs = dark_load_signatures(
                {
                    "watts_total": msg.get("watts_total"),
                    "watts_by_phase": msg.get("watts_by_phase"),
                    "phases": msg.get("phases"),
                    "signatures": msg.get("signatures"),
                }
            )
            if not incoming_sigs:
                connection.send_error(
                    msg["id"],
                    "invalid_dark_load",
                    f"Provide a wattage of at least {MIN_DARK_LOAD_WATTS:.0f} W.",
                )
                return
            other_ids = {d["id"] for d in cur_list if d["id"] != append_to_id}
            norm = normalize_dark_load(
                {
                    "id": target["id"],
                    "name": target["name"],
                    "area": target["area"],
                    "signatures": list(dark_load_signatures(target)) + incoming_sigs,
                    "start_triggers": target.get("start_triggers") or [],
                },
                existing_ids=other_ids,
            )
        else:
            edit_id = str(msg.get("dark_load_id") or "").strip()
            other_ids = {d["id"] for d in cur_list if d["id"] != edit_id}
            norm = normalize_dark_load(
                {
                    "id": edit_id,
                    "name": msg.get("name"),
                    "area": msg.get("area"),
                    "watts_total": msg.get("watts_total"),
                    "watts_by_phase": msg.get("watts_by_phase"),
                    "phases": msg.get("phases"),
                    "signatures": msg.get("signatures"),
                    "start_triggers": msg.get("start_triggers"),
                },
                existing_ids=other_ids,
            )
        if norm is None:
            connection.send_error(
                msg["id"],
                "invalid_dark_load",
                f"Provide a name and wattage of at least {MIN_DARK_LOAD_WATTS:.0f} W.",
            )
            return
        replaced = False
        new_list: list[dict[str, Any]] = []
        for item in cur_list:
            if item["id"] == norm["id"]:
                new_list.append(norm)
                replaced = True
            else:
                new_list.append(item)
        if not replaced:
            new_list.append(norm)

        merged = dict(existing)
        merged[CONF_DARK_LOADS] = new_list
        _apply_options_update(hass, entry, coord, merged)
        if coord is not None:
            if msg.get("dismiss_sig") and hasattr(coord, "_dismissed_hypotheses"):
                coord._dismissed_hypotheses.pop(str(msg["dismiss_sig"]), None)
            if hasattr(coord, "_rejected_dark_loads"):
                coord._rejected_dark_loads.pop(norm["id"], None)
            if hasattr(coord, "_dispatch_live_update"):
                coord._dispatch_live_update()
        connection.send_result(msg["id"], build_settings_payload(hass))

    @websocket_api.websocket_command(
        {
            vol.Required("type"): "wattology/delete_dark_load",
            vol.Required("dark_load_id"): str,
        }
    )
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_delete_dark_load(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        entry, coord = _find_entry_and_coordinator(hass)
        if entry is None:
            connection.send_error(msg["id"], "not_found", "Wattology config entry not found")
            return
        dl_id = str(msg.get("dark_load_id") or "").strip()
        existing = dict(getattr(entry, "options", None) or {})
        cur_list = normalize_dark_loads_list(existing.get(CONF_DARK_LOADS))
        new_list = [d for d in cur_list if d["id"] != dl_id]
        merged = dict(existing)
        merged[CONF_DARK_LOADS] = new_list
        _apply_options_update(hass, entry, coord, merged)
        if coord is not None and hasattr(coord, "_dispatch_live_update"):
            coord._dispatch_live_update()
        connection.send_result(msg["id"], build_settings_payload(hass))

    @websocket_api.websocket_command(
        {
            vol.Required("type"): "wattology/dismiss_dark_hypothesis",
            vol.Required("sig"): str,
        }
    )
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_dismiss_dark_hypothesis(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        _entry, coord = _find_entry_and_coordinator(hass)
        if coord is not None and hasattr(coord, "dismiss_dark_hypothesis"):
            coord.dismiss_dark_hypothesis(str(msg.get("sig") or ""))
        connection.send_result(msg["id"], build_settings_payload(hass))

    @websocket_api.websocket_command(
        {
            vol.Required("type"): "wattology/reject_dark_load",
            vol.Required("dark_load_id"): str,
        }
    )
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_reject_dark_load(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        _entry, coord = _find_entry_and_coordinator(hass)
        if coord is not None and hasattr(coord, "reject_dark_load"):
            coord.reject_dark_load(str(msg.get("dark_load_id") or ""))
        connection.send_result(msg["id"], build_settings_payload(hass))

    @websocket_api.websocket_command(
        {
            vol.Required("type"): "wattology/capture_dark_load",
            vol.Required("action"): vol.In(["start", "measure"]),
        }
    )
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_capture_dark_load(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        _entry, coord = _find_entry_and_coordinator(hass)
        if coord is None:
            connection.send_error(msg["id"], "not_found", "Wattology coordinator not available")
            return
        action = str(msg.get("action") or "")
        if action == "start":
            connection.send_result(msg["id"], coord.capture_dark_load_start())
        else:
            connection.send_result(msg["id"], coord.capture_dark_load_measure())

    @websocket_api.websocket_command({vol.Required("type"): "wattology/export_replay_bundle"})
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_export_replay_bundle(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        """Record strictly what `PowerEstimator.fit()` reads, anonymize it, and return `.json.gz`."""
        _entry, coord = _find_entry_and_coordinator(hass)
        if coord is None:
            connection.send_error(msg["id"], "not_found", "Wattology coordinator not found")
            return
        from .core.backends import MemoryModelStore, PowerEstimator
        from .core.replay import (
            RecordingHAInterface,
            anonymize_recording,
            serialize_replay_bundle_gzip,
        )
        from .ha_native import NativeHAInterface

        snapshot = snapshot_ha_context(hass)
        cfg = coord.build_fit_config()
        cfg.fresh_start = True
        now_utc = dt.datetime.now(dt.timezone.utc)

        def _capture_sync() -> dict[str, Any]:
            inner = NativeHAInterface(hass, snapshot, history_fn=coord._history_fn)
            rec = RecordingHAInterface(inner)
            est = PowerEstimator(ha=rec, store=MemoryModelStore())
            fitted_model: dict[str, Any] | None = None
            fit_error: str | None = None
            try:
                fitted_model = est.fit(cfg, now=now_utc)
            except Exception as exc:
                fit_error = str(exc)
                # Still export whatever states/history were read before failing so failures are debuggable!
                _LOGGER.debug("Replay bundle capture fit raised (still exporting reads): %s", exc)
            return rec.to_bundle(
                fit_config=cfg,
                now=now_utc,
                fitted_model=fitted_model or coord.model,
                fit_error=fit_error,
            )

        try:
            raw_bundle = await coord._async_run_recorder_job(_capture_sync)
            anon_bundle = await hass.async_add_executor_job(anonymize_recording, raw_bundle)
            gz_bytes = await hass.async_add_executor_job(serialize_replay_bundle_gzip, anon_bundle)
            hist_rows = sum(len(v) for v in (anon_bundle.get("history") or {}).values())
            fname = f"wattology-replay-{now_utc.strftime('%Y%m%d-%H%M')}.json.gz"
            connection.send_result(
                msg["id"],
                {
                    "filename": fname,
                    "content_b64": base64.b64encode(gz_bytes).decode("ascii"),
                    "stats": {
                        "states": len(anon_bundle.get("states") or []),
                        "history_entities": len(anon_bundle.get("history") or {}),
                        "history_rows": hist_rows,
                        "bytes_gz": len(gz_bytes),
                    },
                },
            )
        except Exception as exc:
            _LOGGER.warning("Failed to export Wattology replay bundle: %s", exc)
            connection.send_error(msg["id"], "export_failed", str(exc))

    @websocket_api.websocket_command({vol.Required("type"): "wattology/export_energy_dashboard"})
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_export_energy_dashboard(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        """Opt-in append of Wattology room & baseline kWh sensors to HA Energy Dashboard."""
        entry, coord = _find_entry_and_coordinator(hass)
        if entry is None:
            connection.send_error(msg["id"], "not_found", "Wattology config entry not found")
            return
        res = await async_export_wattology_energy_to_dashboard(hass, entry, coord)
        if not res.get("available"):
            connection.send_error(
                msg["id"],
                "unavailable",
                "Home Assistant Energy Dashboard is not configured or unavailable.",
            )
            return
        energy_prefs = await async_read_energy_dashboard_prefs(hass)
        payload = build_settings_payload(hass, energy_prefs=energy_prefs)
        payload["energy_dashboard"] = res["status"]
        payload["exported_names"] = res["added"]
        payload["already_present_names"] = res["already_present"]
        connection.send_result(msg["id"], payload)

    @websocket_api.websocket_command({vol.Required("type"): "wattology/reset_energy"})
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_reset_energy(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        """Reset all Wattology cumulative room & baseline kWh sensors to 0.0 kWh."""
        _entry, coord = _find_entry_and_coordinator(hass)
        if coord is None:
            connection.send_error(msg["id"], "not_found", "Wattology coordinator not found")
            return
        coord.async_reset_cumulative_energy()
        connection.send_result(msg["id"], {"ok": True})

    websocket_api.async_register_command(hass, ws_get_config)
    websocket_api.async_register_command(hass, ws_save_overrides)
    websocket_api.async_register_command(hass, ws_save_topology)
    websocket_api.async_register_command(hass, ws_validate_topology)
    websocket_api.async_register_command(hass, ws_reset_topology)
    websocket_api.async_register_command(hass, ws_save_dark_load)
    websocket_api.async_register_command(hass, ws_delete_dark_load)
    websocket_api.async_register_command(hass, ws_dismiss_dark_hypothesis)
    websocket_api.async_register_command(hass, ws_reject_dark_load)
    websocket_api.async_register_command(hass, ws_capture_dark_load)
    websocket_api.async_register_command(hass, ws_export_replay_bundle)
    websocket_api.async_register_command(hass, ws_export_energy_dashboard)
    websocket_api.async_register_command(hass, ws_reset_energy)
    hass.data[f"{DOMAIN}_ws_registered"] = True

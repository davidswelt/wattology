"""WebSocket API backing the Wattology Dashboard Settings view."""

from __future__ import annotations

import logging
from typing import Any

import voluptuous as vol

from .config_flow import (
    _CONTROLLABLE_DOMAIN_OPTIONS,
    _build_override_groups,
    _current_assumed_rate,
    _parse_domain_list,
    _parse_sensor_list,
)
from .const import (
    CONF_DEVICE_OVERRIDES,
    CONF_DOMAINS,
    CONF_HOURS,
    CONF_KWH_RATE,
    CONF_PHASE_SENSORS,
    CONF_TOTAL_SENSOR,
    DEFAULT_DOMAINS,
    DEFAULT_HOURS,
    DOMAIN,
)
from .core.topology import discover_power_meter_topology
from .ha_native import snapshot_ha_context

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
    """Return all HA `sensor.*` entities with `device_class == 'power'`."""
    out: list[dict[str, str]] = []
    if hass is None or getattr(hass, "states", None) is None:
        return out
    for st in hass.states.async_all():
        eid = str(getattr(st, "entity_id", st.get("entity_id", "") if isinstance(st, dict) else ""))
        if not eid.startswith("sensor."):
            continue
        attrs = getattr(st, "attributes", None) if not isinstance(st, dict) else st.get("attributes")
        attrs = attrs or {}
        if str(attrs.get("device_class") or "").lower() != "power":
            continue
        # Exclude Wattology's own estimated sensors so users don't pick outputs as meter inputs
        if "wattology" in eid.lower() and "estimated" in eid.lower():
            continue
        raw_state = str(getattr(st, "state", st.get("state", "") if isinstance(st, dict) else ""))
        unit = str(attrs.get("unit_of_measurement") or "W")
        name = str(attrs.get("friendly_name") or eid.split(".", 1)[-1].replace("_", " ").title())
        state_disp = f"{raw_state} {unit}" if raw_state not in ("unknown", "unavailable", "") else raw_state
        out.append({"entity_id": eid, "name": name, "state": state_disp})
    out.sort(key=lambda x: x["name"].lower())
    return out


def build_settings_payload(hass: Any) -> dict[str, Any]:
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

    cur_phases = _parse_sensor_list(opts.get(CONF_PHASE_SENSORS))
    if not cur_phases and CONF_PHASE_SENSORS not in opts and model:
        cur_phases = _parse_sensor_list(model.get("phase_sensors"))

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
        r2 = fit.get("test_r2") if fit.get("test_r2") is not None else fit.get("r2")
        mae = fit.get("test_mae") if fit.get("test_mae") is not None else fit.get("mae")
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

    raw_groups = _build_override_groups(hass, coord, overrides)
    rooms_out: list[dict[str, Any]] = []
    for room_name, items in raw_groups.items():
        rooms_out.append({
            "room": room_name,
            "items": [
                {
                    "key": it["key"],
                    "name": it["label"].split(" (inferred ", 1)[0].split(" (unobserved)", 1)[0],
                    "inferred": round(float(it.get("watts_inferred") or 0.0), 1),
                    "override": float(it["override"]) if it.get("override") is not None else None,
                }
                for it in items
            ],
        })

    currency = str(getattr(getattr(hass, "config", None), "currency", "USD") or "USD")
    status_str = str(getattr(coord, "status", "initializing") or "initializing")

    return {
        "topology": topo_info,
        "options": {
            "total_sensor": cur_total,
            "phase_sensors": cur_phases,
            "domains": cur_domains,
            "hours": cur_hours,
            "kwh_rate": cur_rate,
            "device_overrides": overrides,
        },
        "power_sensors": _list_power_sensors(hass),
        "all_domains": list(_CONTROLLABLE_DOMAIN_OPTIONS),
        "rooms": rooms_out,
        "currency": currency,
        "status": status_str,
        "learning": status_str in ("learning", "fitting", "refitting"),
    }


def _apply_options_update(hass: Any, entry: Any, coord: Any, merged: dict[str, Any]) -> None:
    """Persist updated options on the config entry and refresh live estimates immediately."""
    if entry is not None:
        ce_mgr = getattr(hass, "config_entries", None)
        if ce_mgr is not None and hasattr(ce_mgr, "async_update_entry"):
            ce_mgr.async_update_entry(entry, options=merged)
        else:
            entry.options = merged
    if coord is not None:
        try:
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
        connection.send_result(msg["id"], build_settings_payload(hass))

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
        clean_ov = {
            str(k): round(float(v), 1)
            for k, v in (msg.get("overrides") or {}).items()
            if float(v) >= 0.0
        }
        merged = dict(getattr(entry, "options", None) or {})
        merged[CONF_DEVICE_OVERRIDES] = clean_ov
        _apply_options_update(hass, entry, coord, merged)

        if msg.get("relearn") and coord is not None:
            hass.async_create_task(coord.async_request_refresh())

        connection.send_result(msg["id"], build_settings_payload(hass))

    @websocket_api.websocket_command(
        {
            vol.Required("type"): "wattology/save_topology",
            vol.Optional("total_sensor", default="auto"): str,
            vol.Optional("phase_sensors", default=[]): [str],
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
        merged = dict(existing)
        merged[CONF_TOTAL_SENSOR] = str(msg.get("total_sensor") or "auto").strip() or "auto"
        merged[CONF_PHASE_SENSORS] = _parse_sensor_list(msg.get("phase_sensors"))
        merged[CONF_DOMAINS] = _parse_domain_list(msg.get("domains"))
        merged[CONF_HOURS] = max(24.0, min(720.0, float(msg.get("hours", DEFAULT_HOURS))))
        merged[CONF_KWH_RATE] = max(0.0, float(msg.get("kwh_rate", 0.0)))
        merged[CONF_DEVICE_OVERRIDES] = preserved_overrides
        _apply_options_update(hass, entry, coord, merged)
        connection.send_result(msg["id"], build_settings_payload(hass))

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

        detected_total = ""
        detected_phases: list[str] = []
        try:
            snap = snapshot_ha_context(hass)
            topo = discover_power_meter_topology(
                snap["states"],
                device_map=snap["device_map"],
            )
            detected_total = str(topo.get("total_sensor") or "")
            detected_phases = _parse_sensor_list(topo.get("phase_sensors"))
        except Exception as exc:
            _LOGGER.debug("Live topology detection during reset fell back to auto: %s", exc)

        merged: dict[str, Any] = {
            CONF_TOTAL_SENSOR: detected_total or "auto",
            CONF_PHASE_SENSORS: detected_phases,
            CONF_HOURS: DEFAULT_HOURS,
            CONF_DOMAINS: _parse_domain_list(DEFAULT_DOMAINS),
            CONF_DEVICE_OVERRIDES: preserved_overrides,
        }
        if msg.get("apply", True):
            _apply_options_update(hass, entry, coord, merged)
        payload = build_settings_payload(hass)
        payload["detected"] = {
            "total_sensor": detected_total,
            "phase_sensors": detected_phases,
        }
        connection.send_result(msg["id"], payload)

    @websocket_api.websocket_command({vol.Required("type"): "wattology/relearn"})
    @websocket_api.require_admin
    @websocket_api.async_response
    async def ws_relearn(hass: Any, connection: Any, msg: dict[str, Any]) -> None:
        _entry, coord = _find_entry_and_coordinator(hass)
        if coord is None:
            connection.send_error(msg["id"], "not_found", "Wattology coordinator not found")
            return
        hass.async_create_task(coord.async_request_refresh())
        connection.send_result(msg["id"], {"started": True})

    websocket_api.async_register_command(hass, ws_get_config)
    websocket_api.async_register_command(hass, ws_save_overrides)
    websocket_api.async_register_command(hass, ws_save_topology)
    websocket_api.async_register_command(hass, ws_reset_topology)
    websocket_api.async_register_command(hass, ws_relearn)
    hass.data[f"{DOMAIN}_ws_registered"] = True

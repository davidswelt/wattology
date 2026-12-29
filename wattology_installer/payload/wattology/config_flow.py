"""Zero-config ConfigFlow, Reconfigure (Meter & Model Settings), and multi-device Overrides OptionsFlow."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import voluptuous as vol
from homeassistant import config_entries
from homeassistant.core import callback
from homeassistant.helpers import selector

try:
    from homeassistant.data_entry_flow import section as flow_section
except ImportError:  # pragma: no cover - fallback for older HA / minimal stubs
    flow_section = None

from .const import (
    CONF_CIRCUIT_SENSORS,
    CONF_DARK_LOADS,
    CONF_DEVICE_OVERRIDES,
    CONF_DOMAINS,
    CONF_HOURS,
    CONF_KWH_RATE,
    CONF_METERED_SENSORS,
    CONF_PHASE_SENSORS,
    CONF_TOTAL_SENSOR,
    DEFAULT_DOMAINS,
    DEFAULT_HOURS,
    DOMAIN,
)
from .core.audit import discover_ha_kwh_rate
from .core.backends import TOPOLOGY_PREFETCH_HOURS
from .core.model import format_feature_display_name
from .core.topology import (
    discover_metered_power_sensors,
    discover_power_meter_topology,
    extract_circuit_phase_map,
    filter_metered_consumers_from_history,
    is_virtual_power_sensor,
    select_topology_probe_devices,
)
from .energy_dashboard import (
    async_read_energy_dashboard_prefs,
    extract_energy_dashboard_hints,
)
from .ha_native import NativeHAInterface, snapshot_ha_context

_CONTROLLABLE_DOMAIN_OPTIONS: list[str] = [
    "light",
    "switch",
    "fan",
    "climate",
    "media_player",
    "humidifier",
    "water_heater",
    "vacuum",
]


def _parse_domain_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [x.strip() for x in val.split(",") if x.strip()]
    return [x.strip() for x in DEFAULT_DOMAINS.split(",") if x.strip()]


def _parse_sensor_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip() and not str(x).startswith("virtual:")]
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in ("auto", "none"):
            return []
        return [x.strip() for x in s.split(",") if x.strip() and not x.startswith("virtual:")]
    return []


def _current_assumed_rate(hass: Any, coordinator: Any, opts: dict[str, Any]) -> float:
    """Resolve the current effective electricity tariff (/kWh) to pre-populate the UI."""
    saved = opts.get(CONF_KWH_RATE)
    if saved is not None:
        try:
            f = float(saved)
            if f > 0.0:
                return round(f, 4)
        except (TypeError, ValueError):
            pass

    model = getattr(coordinator, "model", None) if coordinator is not None else None
    if isinstance(model, dict):
        cached = model.get("_cached_kwh_rate")
        if isinstance(cached, dict) and cached.get("rate"):
            try:
                return round(float(cached["rate"]), 4)
            except (TypeError, ValueError):
                pass
        last_audit = getattr(coordinator, "last_audit", None) or model.get("_last_audit")
        if isinstance(last_audit, dict):
            loc_rate = (last_audit.get("location") or {}).get("kwh_rate")
            if loc_rate:
                try:
                    return round(float(loc_rate), 4)
                except (TypeError, ValueError):
                    pass

    if hass is not None and getattr(hass, "states", None) is not None:
        try:
            energy_prefs: dict[str, Any] | None = None
            hdata = getattr(hass, "data", None)
            if isinstance(hdata, dict):
                for key in ("energy", "energy_manager"):
                    mgr = hdata.get(key)
                    if isinstance(mgr, dict) and "energy_sources" in mgr:
                        energy_prefs = mgr
                        break
                    mgr_data = getattr(mgr, "data", None)
                    if isinstance(mgr_data, dict):
                        energy_prefs = mgr_data
                        break
            states_by_id = {
                str(getattr(s, "entity_id", s.get("entity_id", "") if isinstance(s, dict) else "")): (
                    s if isinstance(s, dict) else {"entity_id": s.entity_id, "state": s.state, "attributes": dict(s.attributes)}
                )
                for s in hass.states.async_all()
            }
            found = discover_ha_kwh_rate(states_by_id, energy_prefs)
            if found is not None:
                return round(float(found[0]), 4)
        except Exception:
            pass

    return 0.20


def _format_topology_overview(coordinator: Any, opts: dict[str, Any]) -> str:
    """Format a human-readable summary of detected meter topology & active overrides."""
    model = getattr(coordinator, "model", None) if coordinator is not None else None
    overrides: dict[str, Any] = dict(opts.get(CONF_DEVICE_OVERRIDES) or {})
    if not model:
        return (
            "**Detected topology:** Not yet learned (warming up or waiting for history).\n"
            f"**Device overrides:** {len(overrides)}"
        )
    topo = model.get("meter_topology") or {}
    desc = str(topo.get("description") or topo.get("topology") or "Unknown")
    tot = str(model.get("total_sensor") or "—")
    phases = [str(p) for p in (model.get("phase_sensors") or []) if p]
    parent_phases = [str(p) for p in (model.get("parent_phase_sensors") or []) if p]
    circuits = [str(c) for c in (model.get("monitored_circuits") or []) if c]
    feats = [f for f in (model.get("features") or []) if float(f.get("watts_total") or 0.0) >= 1.0]
    base_w = float(model.get("baseline_total") or 0.0)

    lines = [
        f"**Detected topology:** {desc}",
        f"**Total meter:** `{tot}`",
    ]
    if parent_phases:
        lines.append("**Main phases:** " + ", ".join(f"`{p}`" for p in parent_phases))
    if circuits:
        lines.append(
            f"**Monitored circuits ({len(circuits)}):** "
            + ", ".join(f"`{c}`" for c in circuits[:10])
            + ("…" if len(circuits) > 10 else "")
        )
    elif phases:
        lines.append(f"**Channels ({len(phases)}):** " + ", ".join(f"`{p}`" for p in phases))
    lines.append(f"**Learned loads:** {len(feats)} active loads · Baseline {base_w:.0f} W")
    lines.append(f"**Manual device overrides:** {len(overrides)}")
    return "\n".join(lines)


def _build_override_groups(
    hass: Any, coordinator: Any, overrides: dict[str, float]
) -> dict[str, list[dict[str, Any]]]:
    """Group learned loads, unobserved devices, and active overrides by room/area."""
    model = getattr(coordinator, "model", None) if coordinator is not None else None
    states_map: dict[str, Any] = {}
    if hass is not None and getattr(hass, "states", None) is not None:
        for st in hass.states.async_all():
            eid = str(getattr(st, "entity_id", st.get("entity_id", "") if isinstance(st, dict) else ""))
            if eid:
                states_map[eid] = st

    def _fname(eid: str) -> str:
        st = states_map.get(eid)
        if st is not None:
            attrs = getattr(st, "attributes", None) if not isinstance(st, dict) else st.get("attributes")
            fn = str((attrs or {}).get("friendly_name") or "").strip()
            if fn:
                return fn
        return eid.split(".", 1)[-1].replace("_", " ").title()

    seen: set[str] = set()
    by_room: dict[str, list[dict[str, Any]]] = defaultdict(list)

    if model:
        feats = sorted(
            model.get("features") or [],
            key=lambda f: -float(f.get("watts_total") or 0.0),
        )
        for f in feats:
            members = [str(m) for m in (f.get("members") or []) if m]
            if not members:
                continue
            key = members[0] if len(members) == 1 else str(f.get("name") or members[0])
            if key in seen:
                continue
            seen.add(key)
            area = str(f.get("area") or "Unassigned")
            w_inf = float(f.get("watts_total") or 0.0)
            ai_names = model.get("_ai_group_names") if isinstance(model.get("_ai_group_names"), dict) else None
            disp, _ = format_feature_display_name(members, area, _fname, ai_names)
            if f.get("thermostatic") and f.get("peak_watts"):
                lbl = f"{disp} (inferred {w_inf:.0f} W avg · thermostatic, ~{float(f['peak_watts']):.0f} W peak)"
            else:
                lbl = f"{disp} (inferred {w_inf:.0f} W)"
            by_room[area].append({
                "key": key,
                "label": lbl,
                "override": overrides.get(key),
                "watts_inferred": w_inf,
            })

        for eid in sorted(model.get("unobserved_devices") or []):
            if eid not in seen:
                seen.add(eid)
                by_room["Unobserved Devices"].append({
                    "key": eid,
                    "label": f"{_fname(eid)} (unobserved)",
                    "override": overrides.get(eid),
                    "watts_inferred": 0.0,
                })

    for k, v in sorted(overrides.items()):
        if k not in seen:
            seen.add(k)
            by_room["Other Overrides"].append({
                "key": k,
                "label": f"{_fname(k)} (`{k}`)",
                "override": v,
                "watts_inferred": 0.0,
            })

    # Ensure unique field labels within each room
    ordered: dict[str, list[dict[str, Any]]] = {}
    for room in sorted(by_room.keys(), key=lambda r: (r in ("Unassigned", "Unobserved Devices", "Other Overrides"), r)):
        items = by_room[room]
        used_labels: set[str] = set()
        for item in items:
            lbl = item["label"]
            if lbl in used_labels:
                lbl = f"{lbl} [{item['key']}]"
            used_labels.add(lbl)
            item["label"] = lbl
        ordered[room] = items
    return ordered


async def _async_detect_topology_with_history(hass: Any) -> dict[str, Any]:
    """Run the same 48h history-verified topology detection used by `PowerEstimator.fit()`.

    Falls back to static detection if the recorder DB is unavailable or empty.
    """
    import datetime as dt

    snap = snapshot_ha_context(hass)
    states = snap["states"]
    device_map = snap["device_map"]
    platform_map = snap.get("platform_map") or {}
    energy_prefs = await async_read_energy_dashboard_prefs(hass)
    energy_hints = extract_energy_dashboard_hints(energy_prefs)
    solar_battery_excl = {
        str(e)
        for e in (
            *(energy_hints.get("solar_power") or ()),
            *(energy_hints.get("battery_power") or ()),
        )
        if e
    }
    candidate_power_ids = discover_metered_power_sensors(
        states, "", [], platform_map=platform_map
    )
    probe_dev_ids = (
        select_topology_probe_devices(states, snap.get("entity_category_map"))
        if len(candidate_power_ids) >= 2
        else []
    )
    fetch_ids = list(dict.fromkeys(candidate_power_ids + probe_dev_ids))

    def _run_sync() -> dict[str, Any]:
        hist: dict[str, Any] = {}
        if fetch_ids and hass is not None:
            try:
                end = dt.datetime.now(dt.timezone.utc)
                start = end - dt.timedelta(hours=TOPOLOGY_PREFETCH_HOURS)
                ha = NativeHAInterface(hass, snap)
                hist = ha.get_history(fetch_ids, start, end)
            except Exception:
                hist = {}
        topo = discover_power_meter_topology(
            states,
            history_by_entity=hist or None,
            device_map=device_map,
            platform_map=platform_map,
            exclude_generation=solar_battery_excl or None,
        )
        # Also compute physics-filtered metered consumer devices from the same 48h history
        # so the setup confirmation screen shows the exact consumers Wattology will track.
        try:
            tot_s = str(topo.get("total_sensor") or "")
            ph_list = [str(p) for p in (topo.get("phase_sensors") or []) if p]
            parent_list = [str(p) for p in (topo.get("parent_phase_sensors") or []) if p]
            circ_list = [str(c) for c in (topo.get("monitored_circuits") or []) if c]
            excl_phases = list(dict.fromkeys(ph_list + parent_list + circ_list))
            raw_metered = discover_metered_power_sensors(
                states,
                tot_s,
                excl_phases,
                exclude_sensors=solar_battery_excl or None,
                device_map=device_map,
                platform_map=platform_map,
            )
            if raw_metered and hist:
                states_by_id = {str(s.get("entity_id") or ""): s for s in states if s.get("entity_id")}
                filtered_m, _ = filter_metered_consumers_from_history(
                    raw_metered, hist, states_by_id, tot_s
                )
                topo["_detected_metered"] = filtered_m
            else:
                topo["_detected_metered"] = raw_metered
        except Exception:
            pass
        return topo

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


class WattologyConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Zero-config setup flow + Reconfigure flow (Meter & Model Settings + Topology Reset)."""

    VERSION = 1

    def __init__(self) -> None:
        super().__init__()
        self._detected_setup: dict[str, Any] | None = None

    def _own_wattology_sensor_ids(self) -> list[str]:
        """Return Wattology's own and virtual Powercalc sensor IDs so users cannot pick them as meters."""
        own_ids: list[str] = []
        if self.hass is not None and getattr(self.hass, "states", None) is not None:
            snap = snapshot_ha_context(self.hass)
            platform_map = snap.get("platform_map") or {}
            for st in snap.get("states") or []:
                eid = str(st.get("entity_id") or "")
                attrs = st.get("attributes") or {}
                if eid.startswith("sensor.") and is_virtual_power_sensor(eid, attrs, platform_map):
                    own_ids.append(eid)
        return own_ids

    async def _async_prepare_detected_setup(self) -> tuple[dict[str, Any], str]:
        """Run fresh 48h topology + metered consumer detection for setup / reconfigure confirmation."""
        det_found = False
        det_total = ""
        det_phases: list[str] = []
        det_circuits: dict[str, list[str]] = {}
        det_metered: list[str] = []
        detected_summary = (
            "No active power meter detected yet. Pick your whole-house meter below, "
            "or leave blank to auto-detect once sensors report."
        )
        try:
            topo = await _async_detect_topology_with_history(self.hass)
            det_found = True
            raw_tot = str(topo.get("total_sensor") or "").strip()
            det_total = "" if raw_tot.startswith("virtual:") else raw_tot
            det_phases, det_circuits = extract_circuit_phase_map(topo)
            if "_detected_metered" in topo:
                det_metered = _parse_sensor_list(topo.get("_detected_metered"))
            elif self.hass is not None and getattr(self.hass, "states", None) is not None:
                snap = snapshot_ha_context(self.hass)
                excl = list(dict.fromkeys(det_phases + list(det_circuits.keys())))
                det_metered = discover_metered_power_sensors(
                    snap["states"],
                    raw_tot,
                    excl,
                    device_map=snap["device_map"],
                    platform_map=snap.get("platform_map"),
                )
            lines = [
                f"{topo['topology']} — {topo['description']} ({raw_tot or 'auto'})",
            ]
            if det_circuits:
                preview_c = ", ".join(f"`{c}`" for c in list(det_circuits.keys())[:6])
                extra_c = f" (+{len(det_circuits) - 6} more)" if len(det_circuits) > 6 else ""
                lines.append(
                    f"Detected circuits ({len(det_circuits)}): {preview_c}{extra_c} "
                    "(circuit-to-phase mapping can be fine-tuned later in Wattology → Settings)."
                )
            detected_summary = "\n".join(lines)
        except ValueError:
            pass
        except Exception:
            pass

        # Fallback: if auto-detection found no meter yet, pre-suggest the grid power
        # sensor already configured in Home Assistant's Energy Dashboard.
        if not det_found and not det_total and self.hass is not None:
            try:
                energy_prefs = await async_read_energy_dashboard_prefs(self.hass)
                hints = extract_energy_dashboard_hints(energy_prefs)
                own_set = set(self._own_wattology_sensor_ids())
                states_mgr = getattr(self.hass, "states", None)
                known_eids: set[str] = set()
                if states_mgr is not None and hasattr(states_mgr, "async_all"):
                    for s in states_mgr.async_all():
                        eid = str(getattr(s, "entity_id", s.get("entity_id", "") if isinstance(s, dict) else ""))
                        if eid:
                            known_eids.add(eid)
                for cand in hints.get("grid_power") or []:
                    if cand in own_set:
                        continue
                    exists = (
                        (cand in known_eids)
                        or (states_mgr is not None and hasattr(states_mgr, "get") and states_mgr.get(cand) is not None)
                    )
                    if exists:
                        det_total = cand
                        detected_summary = (
                            f"Pre-filled from Home Assistant Energy Dashboard (`{cand}`). "
                            "Confirm or adjust your meter sensors below."
                        )
                        break
            except Exception:
                pass

        det = {
            "detected": det_found,
            "total": det_total,
            "phases": det_phases,
            "circuits": det_circuits,
            "metered": det_metered,
        }
        return det, detected_summary

    def _build_confirmed_topology_options(
        self,
        user_input: dict[str, Any],
        det: dict[str, Any],
    ) -> dict[str, Any]:
        """Extract confirmed/edited topology options and prevent total/phase double-counting."""
        det_found = bool(det.get("detected"))
        det_total = str(det.get("total") or "")
        det_phases = list(det.get("phases") or [])
        det_circuits = dict(det.get("circuits") or {})
        det_metered = list(det.get("metered") or [])

        if not user_input:
            chosen_total = det_total
            chosen_phases = det_phases
            chosen_metered = det_metered
        else:
            chosen_total = str(user_input.get(CONF_TOTAL_SENSOR) or "").strip()
            if chosen_total.startswith("virtual:") or chosen_total.lower() == "auto":
                chosen_total = ""
            chosen_phases = (
                _parse_sensor_list(user_input.get(CONF_PHASE_SENSORS))
                if CONF_PHASE_SENSORS in user_input
                else det_phases
            )
            chosen_metered = (
                _parse_sensor_list(user_input.get(CONF_METERED_SENSORS))
                if CONF_METERED_SENSORS in user_input
                else det_metered
            )

        excl_set = set(chosen_phases)
        if chosen_total:
            excl_set.add(chosen_total)
        chosen_metered = [m for m in chosen_metered if m not in excl_set]

        keep_circuits = bool(det_circuits and chosen_total == det_total and chosen_phases == det_phases)
        options: dict[str, Any] = {}
        if det_found or chosen_total or chosen_phases or chosen_metered:
            if chosen_total:
                options[CONF_TOTAL_SENSOR] = chosen_total
            elif chosen_phases or keep_circuits:
                # Phase-only / circuit-only setup with no separate whole-house meter:
                # lock to virtual:sum_of_phases so later "Learn Loads" runs never
                # re-detect or override total_sensor.
                options[CONF_TOTAL_SENSOR] = "virtual:sum_of_phases"
            else:
                options[CONF_TOTAL_SENSOR] = "auto"
            options[CONF_PHASE_SENSORS] = chosen_phases
            options[CONF_METERED_SENSORS] = chosen_metered
            if keep_circuits:
                options[CONF_CIRCUIT_SENSORS] = det_circuits
        return options

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        await self.async_set_unique_id(DOMAIN)
        self._abort_if_unique_id_configured()

        if user_input is not None:
            options = self._build_confirmed_topology_options(user_input, self._detected_setup or {})
            return self.async_create_entry(title="Wattology", data={}, options=options)

        det, detected_summary = await self._async_prepare_detected_setup()
        self._detected_setup = det

        own_sensor_ids = self._own_wattology_sensor_ids()
        det_total = str(det["total"])
        total_key = (
            vol.Optional(CONF_TOTAL_SENSOR, description={"suggested_value": det_total})
            if det_total
            else vol.Optional(CONF_TOTAL_SENSOR)
        )
        schema = vol.Schema(
            {
                total_key: selector.EntitySelector(
                    selector.EntitySelectorConfig(
                        domain="sensor",
                        device_class="power",
                        exclude_entities=own_sensor_ids,
                    )
                ),
                vol.Optional(CONF_PHASE_SENSORS, default=det["phases"]): selector.EntitySelector(
                    selector.EntitySelectorConfig(
                        domain="sensor",
                        device_class="power",
                        multiple=True,
                        exclude_entities=own_sensor_ids,
                    )
                ),
                vol.Optional(CONF_METERED_SENSORS, default=det["metered"]): selector.EntitySelector(
                    selector.EntitySelectorConfig(
                        domain="sensor",
                        device_class="power",
                        multiple=True,
                        exclude_entities=own_sensor_ids,
                    )
                ),
            }
        )
        return self.async_show_form(
            step_id="user",
            data_schema=schema,
            description_placeholders={"detected_summary": detected_summary},
        )

    def _resolve_reconfigure_entry(self) -> Any:
        getter = getattr(self, "_get_reconfigure_entry", None)
        if callable(getter):
            return getter()
        entries = getattr(getattr(self.hass, "config_entries", None), "async_entries", None)
        if callable(entries):
            found = entries(DOMAIN)
            if found:
                return found[0]
        return None

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Fresh-start Reconfigure: re-detect topology, let user confirm/edit, then fresh-learn."""
        entry = self._resolve_reconfigure_entry()
        if entry is None:
            return self.async_abort(reason="already_configured")
        existing_opts = dict(getattr(entry, "options", None) or {})
        preserved_overrides = dict(existing_opts.get(CONF_DEVICE_OVERRIDES) or {})
        preserved_dark_loads = list(existing_opts.get(CONF_DARK_LOADS) or [])

        if user_input is not None:
            confirmed = self._build_confirmed_topology_options(user_input, self._detected_setup or {})
            merged: dict[str, Any] = {
                CONF_TOTAL_SENSOR: confirmed.get(CONF_TOTAL_SENSOR, "auto"),
                CONF_PHASE_SENSORS: confirmed.get(CONF_PHASE_SENSORS, []),
                CONF_METERED_SENSORS: confirmed.get(CONF_METERED_SENSORS, []),
                CONF_HOURS: existing_opts.get(CONF_HOURS, DEFAULT_HOURS),
                CONF_DOMAINS: _parse_domain_list(user_input.get(CONF_DOMAINS)),
                CONF_DEVICE_OVERRIDES: preserved_overrides,
                CONF_DARK_LOADS: preserved_dark_loads,
            }
            if CONF_CIRCUIT_SENSORS in confirmed:
                merged[CONF_CIRCUIT_SENSORS] = confirmed[CONF_CIRCUIT_SENSORS]
            raw_rate_in = user_input.get(CONF_KWH_RATE)
            try:
                rate_val = float(raw_rate_in) if raw_rate_in not in (None, "") else 0.0
                if not math.isfinite(rate_val) or rate_val < 0.0:
                    rate_val = 0.0
            except (TypeError, ValueError):
                rate_val = 0.0
            merged[CONF_KWH_RATE] = rate_val
            self._detected_setup = None
            if self.hass is not None and isinstance(getattr(self.hass, "data", None), dict):
                self.hass.data.setdefault(DOMAIN, {})["_pending_fresh_refit"] = getattr(
                    entry, "entry_id", ""
                )
            return self.async_update_reload_and_abort(entry, options=merged)

        det, detected_summary = await self._async_prepare_detected_setup()
        self._detected_setup = det

        coord = (
            (self.hass.data.get(DOMAIN) or {}).get(getattr(entry, "entry_id", ""))
            if self.hass is not None
            else None
        )
        own_sensor_ids = self._own_wattology_sensor_ids()
        det_total = str(det["total"])
        cur_domains = _parse_domain_list(existing_opts.get(CONF_DOMAINS))
        cur_rate = _current_assumed_rate(self.hass, coord, existing_opts)

        total_key = (
            vol.Optional(CONF_TOTAL_SENSOR, description={"suggested_value": det_total})
            if det_total
            else vol.Optional(CONF_TOTAL_SENSOR)
        )
        schema = vol.Schema(
            {
                total_key: selector.EntitySelector(
                    selector.EntitySelectorConfig(
                        domain="sensor",
                        device_class="power",
                        exclude_entities=own_sensor_ids,
                    )
                ),
                vol.Optional(CONF_PHASE_SENSORS, default=det["phases"]): selector.EntitySelector(
                    selector.EntitySelectorConfig(
                        domain="sensor",
                        device_class="power",
                        multiple=True,
                        exclude_entities=own_sensor_ids,
                    )
                ),
                vol.Optional(CONF_METERED_SENSORS, default=det["metered"]): selector.EntitySelector(
                    selector.EntitySelectorConfig(
                        domain="sensor",
                        device_class="power",
                        multiple=True,
                        exclude_entities=own_sensor_ids,
                    )
                ),
                vol.Optional(CONF_DOMAINS, default=cur_domains): selector.SelectSelector(
                    selector.SelectSelectorConfig(
                        options=_CONTROLLABLE_DOMAIN_OPTIONS,
                        multiple=True,
                        mode=selector.SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Optional(CONF_KWH_RATE, default=cur_rate): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.0, max=10000.0, step=0.0001, mode=selector.NumberSelectorMode.BOX
                    )
                ),
            }
        )
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=schema,
            description_placeholders={"topology_overview": detected_summary},
        )

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: config_entries.ConfigEntry,
    ) -> config_entries.OptionsFlow:
        return WattologyOptionsFlow()


class WattologyOptionsFlow(config_entries.OptionsFlow):
    """Direct multi-device power override screen (opens straight from the gear icon)."""

    def __init__(self) -> None:
        self._section_key_map: dict[str, dict[str, str]] = {}
        self._use_sections: bool = False

    def _coordinator(self) -> Any:
        if self.hass is None:
            return None
        return (self.hass.data.get(DOMAIN) or {}).get(self.config_entry.entry_id)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Edit or clear power overrides for any number of devices in one form."""
        opts = dict(self.config_entry.options or {})
        existing_overrides: dict[str, float] = {}
        raw_ov = opts.get(CONF_DEVICE_OVERRIDES)
        if isinstance(raw_ov, dict):
            for k, v in raw_ov.items():
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv) and fv >= 0.0:
                    existing_overrides[str(k)] = fv

        if user_input is not None:
            new_overrides: dict[str, float] = {}
            for room_name, field_map in self._section_key_map.items():
                room_vals = (
                    user_input.get(room_name)
                    if self._use_sections
                    else user_input
                )
                if not isinstance(room_vals, dict):
                    continue
                for field_label, dev_key in field_map.items():
                    raw = room_vals.get(field_label)
                    if raw is None or str(raw).strip() == "":
                        continue
                    try:
                        w = float(raw)
                    except (TypeError, ValueError):
                        continue
                    if w >= 0.0:
                        new_overrides[dev_key] = round(w, 1)

            merged = dict(opts)
            merged[CONF_DEVICE_OVERRIDES] = new_overrides
            return self.async_create_entry(title="", data=merged)

        groups = _build_override_groups(self.hass, self._coordinator(), existing_overrides)
        self._section_key_map = {}
        self._use_sections = flow_section is not None and len(groups) > 0

        schema_dict: dict[Any, Any] = {}
        num_selector = selector.NumberSelector(
            selector.NumberSelectorConfig(
                min=0.0,
                max=20000.0,
                step=1.0,
                unit_of_measurement="W",
                mode=selector.NumberSelectorMode.BOX,
            )
        )

        expand_all = len(groups) <= 2
        for room_name, items in groups.items():
            field_map: dict[str, str] = {}
            room_fields: dict[Any, Any] = {}
            has_override = False
            for item in items:
                lbl = item["label"]
                field_map[lbl] = item["key"]
                ov = item["override"]
                if ov is not None:
                    has_override = True
                    key = vol.Optional(lbl, description={"suggested_value": float(ov)})
                else:
                    key = vol.Optional(lbl)
                room_fields[key] = num_selector

            self._section_key_map[room_name] = field_map
            if self._use_sections and flow_section is not None:
                schema_dict[vol.Required(room_name)] = flow_section(
                    vol.Schema(room_fields),
                    {"collapsed": not (expand_all or has_override)},
                )
            else:
                schema_dict.update(room_fields)

        if existing_overrides:
            ov_lines = "\n".join(f"- `{k}`: **{v:.0f} W**" for k, v in sorted(existing_overrides.items()))
        else:
            ov_lines = "_None configured yet._"

        return self.async_show_form(
            step_id="init",
            data_schema=vol.Schema(schema_dict),
            description_placeholders={"current_overrides": ov_lines},
        )

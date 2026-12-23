"""Zero-config ConfigFlow and native-selector OptionsFlow for Wattology."""

from __future__ import annotations

from typing import Any

import voluptuous as vol
from homeassistant import config_entries
from homeassistant.core import callback
from homeassistant.helpers import selector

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
from .core.audit import discover_ha_kwh_rate
from .core.topology import discover_power_meter_topology
from .ha_native import snapshot_ha_context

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
            states_by_id = {
                str(getattr(s, "entity_id", s.get("entity_id", "") if isinstance(s, dict) else "")): (
                    s if isinstance(s, dict) else {"entity_id": s.entity_id, "state": s.state, "attributes": dict(s.attributes)}
                )
                for s in hass.states.async_all()
            }
            found = discover_ha_kwh_rate(states_by_id)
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


def _build_override_options(hass: Any, coordinator: Any, overrides: dict[str, Any]) -> list[dict[str, str]]:
    """Build `SelectOptionDict` list of learned loads & controllable devices for overrides."""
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
    options: list[dict[str, str]] = []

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
            if len(members) >= 4:
                kind = "lights" if all(m.startswith("light.") for m in members) else "devices"
                disp = f"Group of {len(members)} {kind}"
            elif len(members) == 1:
                disp = _fname(members[0])
            else:
                disp = " & ".join(dict.fromkeys(_fname(m) for m in members))
            ov_tag = f" [override: {float(overrides[key]):.0f} W]" if key in overrides else ""
            options.append({
                "value": key,
                "label": f"{disp} ({area}) — inferred {w_inf:.0f} W{ov_tag}",
            })

        for eid in sorted(model.get("unobserved_devices") or []):
            if eid not in seen:
                seen.add(eid)
                ov_tag = f" [override: {float(overrides[eid]):.0f} W]" if eid in overrides else ""
                options.append({
                    "value": eid,
                    "label": f"{_fname(eid)} (unobserved){ov_tag}",
                })

    for k, v in overrides.items():
        if k not in seen:
            seen.add(k)
            options.append({"value": k, "label": f"{_fname(k)} [override: {float(v):.0f} W]"})

    return options


class WattologyConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Zero-config setup flow: auto-detects meter topology and starts on a single click."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        await self.async_set_unique_id(DOMAIN)
        self._abort_if_unique_id_configured()

        if user_input is not None:
            return self.async_create_entry(title="Wattology", data={})

        detected_summary = "Automatic detection (will verify from recorder history on startup)"
        try:
            snap = snapshot_ha_context(self.hass)
            topo = discover_power_meter_topology(
                snap["states"],
                device_map=snap["device_map"],
            )
            detected_summary = f"{topo['topology']} — {topo['description']} ({topo['total_sensor']})"
        except ValueError:
            detected_summary = "No active power meter detected yet (will auto-detect as soon as sensors report)"
        except Exception:
            pass

        return self.async_show_form(
            step_id="user",
            data_schema=vol.Schema({}),
            description_placeholders={"detected_summary": detected_summary},
        )

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: config_entries.ConfigEntry,
    ) -> config_entries.OptionsFlow:
        return WattologyOptionsFlow()


class WattologyOptionsFlow(config_entries.OptionsFlow):
    """Menu-based configuration page using native HA entity/select/number choosers."""

    def __init__(self) -> None:
        self._pending_reset_opts: dict[str, Any] | None = None

    def _coordinator(self) -> Any:
        if self.hass is None:
            return None
        return (self.hass.data.get(DOMAIN) or {}).get(self.config_entry.entry_id)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        opts = dict(self.config_entry.options or {})
        overview = _format_topology_overview(self._coordinator(), opts)
        return self.async_show_menu(
            step_id="init",
            menu_options=["meters", "device_overrides", "reset_settings"],
            description_placeholders={"topology_overview": overview},
        )

    async def async_step_meters(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        opts = (
            dict(self._pending_reset_opts)
            if self._pending_reset_opts is not None
            else dict(self.config_entry.options or {})
        )
        if user_input is not None:
            merged = dict(opts)
            merged[CONF_TOTAL_SENSOR] = str(user_input.get(CONF_TOTAL_SENSOR) or "auto")
            merged[CONF_PHASE_SENSORS] = _parse_sensor_list(user_input.get(CONF_PHASE_SENSORS))
            merged[CONF_HOURS] = float(user_input.get(CONF_HOURS, DEFAULT_HOURS))
            merged[CONF_DOMAINS] = _parse_domain_list(user_input.get(CONF_DOMAINS))
            merged[CONF_KWH_RATE] = float(user_input.get(CONF_KWH_RATE, 0.0))
            self._pending_reset_opts = None
            return self.async_create_entry(title="", data=merged)

        coord = self._coordinator()
        model = getattr(coord, "model", None) if coord is not None else None
        overview = _format_topology_overview(coord, opts)

        # Pre-populate total & phase/circuit sensors with currently configured or detected entities
        cur_total = str(opts.get(CONF_TOTAL_SENSOR) or "").strip()
        if not cur_total or cur_total.lower() == "auto":
            cur_total = str((model or {}).get("total_sensor") or "")

        cur_phases = _parse_sensor_list(opts.get(CONF_PHASE_SENSORS))
        if not cur_phases and CONF_PHASE_SENSORS not in opts and model:
            cur_phases = _parse_sensor_list(model.get("phase_sensors"))

        cur_domains = _parse_domain_list(opts.get(CONF_DOMAINS))
        cur_hours = float(opts.get(CONF_HOURS, DEFAULT_HOURS))
        cur_rate = _current_assumed_rate(self.hass, coord, opts)

        total_key = (
            vol.Optional(CONF_TOTAL_SENSOR, default=cur_total)
            if cur_total
            else vol.Optional(CONF_TOTAL_SENSOR)
        )
        schema = vol.Schema(
            {
                total_key: selector.EntitySelector(
                    selector.EntitySelectorConfig(domain="sensor", device_class="power")
                ),
                vol.Optional(CONF_PHASE_SENSORS, default=cur_phases): selector.EntitySelector(
                    selector.EntitySelectorConfig(domain="sensor", device_class="power", multiple=True)
                ),
                vol.Optional(CONF_DOMAINS, default=cur_domains): selector.SelectSelector(
                    selector.SelectSelectorConfig(
                        options=_CONTROLLABLE_DOMAIN_OPTIONS,
                        multiple=True,
                        mode=selector.SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Optional(CONF_HOURS, default=cur_hours): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=24, max=720, step=24, unit_of_measurement="h", mode=selector.NumberSelectorMode.BOX
                    )
                ),
                vol.Optional(CONF_KWH_RATE, default=cur_rate): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.0, max=5.0, step=0.001, mode=selector.NumberSelectorMode.BOX
                    )
                ),
            }
        )
        return self.async_show_form(
            step_id="meters",
            data_schema=schema,
            description_placeholders={"topology_overview": overview},
        )

    async def async_step_device_overrides(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        opts = dict(self.config_entry.options or {})
        overrides: dict[str, float] = {
            str(k): float(v) for k, v in (opts.get(CONF_DEVICE_OVERRIDES) or {}).items()
        }

        if user_input is not None:
            target = str(user_input.get("device_key") or "").strip()
            raw_w = user_input.get("watts")
            if target:
                if raw_w is None or str(raw_w).strip() == "" or float(raw_w) < 0.0:
                    overrides.pop(target, None)
                else:
                    overrides[target] = round(float(raw_w), 1)
            merged = dict(opts)
            merged[CONF_DEVICE_OVERRIDES] = overrides
            return self.async_create_entry(title="", data=merged)

        select_opts = _build_override_options(self.hass, self._coordinator(), overrides)
        if overrides:
            ov_lines = "\n".join(f"- `{k}`: **{v:.0f} W**" for k, v in sorted(overrides.items()))
        else:
            ov_lines = "_None configured yet._"

        device_selector: Any = (
            selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=select_opts,
                    mode=selector.SelectSelectorMode.DROPDOWN,
                )
            )
            if select_opts
            else str
        )
        schema = vol.Schema(
            {
                vol.Required("device_key"): device_selector,
                vol.Optional("watts", default=-1.0): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=-1.0, max=20000.0, step=1.0, unit_of_measurement="W", mode=selector.NumberSelectorMode.BOX
                    )
                ),
            }
        )
        return self.async_show_form(
            step_id="device_overrides",
            data_schema=schema,
            description_placeholders={"current_overrides": ov_lines},
        )

    async def async_step_reset_settings(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Reset all custom settings & overrides, re-detect topology, and pre-fill the form."""
        if user_input is not None:
            # Re-detect meter topology from live HA states + device map (or history via Learn Loads)
            detected_total = ""
            detected_phases: list[str] = []
            try:
                snap = snapshot_ha_context(self.hass)
                topo = discover_power_meter_topology(
                    snap["states"],
                    device_map=snap["device_map"],
                )
                detected_total = str(topo.get("total_sensor") or "")
                detected_phases = _parse_sensor_list(topo.get("phase_sensors"))
            except Exception:
                pass

            # Trigger a background Learn Loads pass with cleared options so history-verified
            # topology & model also refresh cleanly
            coord = self._coordinator()
            if coord is not None and self.hass is not None:
                self._pending_reset_opts = {
                    CONF_TOTAL_SENSOR: detected_total or "auto",
                    CONF_PHASE_SENSORS: detected_phases,
                    CONF_HOURS: DEFAULT_HOURS,
                    CONF_DOMAINS: _parse_domain_list(DEFAULT_DOMAINS),
                    CONF_DEVICE_OVERRIDES: {},
                }
                return await self.async_step_meters()

            return self.async_create_entry(title="", data={})

        return self.async_show_form(
            step_id="reset_settings",
            data_schema=vol.Schema({}),
        )

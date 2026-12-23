"""Zero-config ConfigFlow and menu-based OptionsFlow (topology view + device overrides) for Wattology."""

from __future__ import annotations

from typing import Any

import voluptuous as vol
from homeassistant import config_entries
from homeassistant.core import callback

from .const import (
    CONF_DEVICE_OVERRIDES,
    CONF_DIMMER_GAMMA,
    CONF_DOMAINS,
    CONF_HALF_LIFE_HOURS,
    CONF_HOURS,
    CONF_KWH_RATE,
    CONF_PHASE_SENSORS,
    CONF_REFIT_INTERVAL_HOURS,
    CONF_TOTAL_SENSOR,
    DEFAULT_DIMMER_GAMMA,
    DEFAULT_DOMAINS,
    DEFAULT_HALF_LIFE_HOURS,
    DEFAULT_HOURS,
    DEFAULT_PHASE_SENSORS,
    DEFAULT_REFIT_INTERVAL_HOURS,
    DEFAULT_TOTAL_SENSOR,
    DOMAIN,
)
from .core.topology import discover_power_meter_topology
from .ha_native import snapshot_ha_context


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
        lines.append(f"**Monitored circuits ({len(circuits)}):** " + ", ".join(f"`{c}`" for c in circuits[:10]) + ("…" if len(circuits) > 10 else ""))
    elif phases:
        lines.append(f"**Channels ({len(phases)}):** " + ", ".join(f"`{p}`" for p in phases))
    lines.append(f"**Learned loads:** {len(feats)} active loads · Baseline {base_w:.0f} W")
    lines.append(f"**Manual device overrides:** {len(overrides)}")
    return "\n".join(lines)


def _build_override_choices(hass: Any, coordinator: Any, overrides: dict[str, Any]) -> dict[str, str]:
    """Build dropdown `{key: label}` of learned loads & controllable devices for overrides."""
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

    choices: dict[str, str] = {}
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
            choices[key] = f"{disp} ({area}) — inferred {w_inf:.0f} W{ov_tag}"

        # Also allow overriding unobserved controllable entities
        for eid in sorted(model.get("unobserved_devices") or []):
            if eid not in choices:
                ov_tag = f" [override: {float(overrides[eid]):.0f} W]" if eid in overrides else ""
                choices[eid] = f"{_fname(eid)} (unobserved){ov_tag}"

    # Ensure any existing override key is always selectable so it can be edited/cleared
    for k, v in overrides.items():
        if k not in choices:
            choices[k] = f"{_fname(k)} [override: {float(v):.0f} W]"

    return choices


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
    """Menu-based configuration page: topology overview, meter settings, and device overrides."""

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
            menu_options=["meters", "device_overrides"],
            description_placeholders={"topology_overview": overview},
        )

    async def async_step_meters(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        opts = dict(self.config_entry.options or {})
        if user_input is not None:
            merged = dict(opts)
            merged.update(user_input)
            return self.async_create_entry(title="", data=merged)

        overview = _format_topology_overview(self._coordinator(), opts)
        schema = vol.Schema(
            {
                vol.Optional(
                    CONF_TOTAL_SENSOR,
                    default=opts.get(CONF_TOTAL_SENSOR, DEFAULT_TOTAL_SENSOR),
                ): str,
                vol.Optional(
                    CONF_PHASE_SENSORS,
                    default=opts.get(CONF_PHASE_SENSORS, DEFAULT_PHASE_SENSORS),
                ): str,
                vol.Optional(
                    CONF_HOURS,
                    default=float(opts.get(CONF_HOURS, DEFAULT_HOURS)),
                ): vol.Coerce(float),
                vol.Optional(
                    CONF_REFIT_INTERVAL_HOURS,
                    default=float(opts.get(CONF_REFIT_INTERVAL_HOURS, DEFAULT_REFIT_INTERVAL_HOURS)),
                ): vol.Coerce(float),
                vol.Optional(
                    CONF_DOMAINS,
                    default=opts.get(CONF_DOMAINS, DEFAULT_DOMAINS),
                ): str,
                vol.Optional(
                    CONF_HALF_LIFE_HOURS,
                    default=float(opts.get(CONF_HALF_LIFE_HOURS, DEFAULT_HALF_LIFE_HOURS)),
                ): vol.Coerce(float),
                vol.Optional(
                    CONF_DIMMER_GAMMA,
                    default=float(opts.get(CONF_DIMMER_GAMMA, DEFAULT_DIMMER_GAMMA)),
                ): vol.Coerce(float),
                vol.Optional(
                    CONF_KWH_RATE,
                    default=float(opts.get(CONF_KWH_RATE, 0.0)),
                ): vol.Coerce(float),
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

        choices = _build_override_choices(self.hass, self._coordinator(), overrides)
        if overrides:
            ov_lines = "\n".join(f"- `{k}`: **{v:.0f} W**" for k, v in sorted(overrides.items()))
        else:
            ov_lines = "_None configured yet._"

        key_validator: Any = vol.In(choices) if choices else str
        schema = vol.Schema(
            {
                vol.Required("device_key"): key_validator,
                vol.Optional("watts", default=-1.0): vol.Coerce(float),
            }
        )
        return self.async_show_form(
            step_id="device_overrides",
            data_schema=schema,
            description_placeholders={"current_overrides": ov_lines},
        )

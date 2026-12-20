"""Zero-config ConfigFlow and optional OptionsFlow for Power Estimator."""

from __future__ import annotations

from typing import Any

import voluptuous as vol
from homeassistant import config_entries
from homeassistant.core import callback

from .const import (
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


class PowerEstimatorConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Zero-config setup flow: auto-detects meter topology and starts on a single click."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        await self.async_set_unique_id(DOMAIN)
        self._abort_if_unique_id_configured()

        if user_input is not None:
            # Zero-conf entry: all sensor/topology settings stay `"auto"` so
            # the coordinator continuously verifies topology from recorder history.
            return self.async_create_entry(title="Power Estimator", data={})

        # Preview what topology looks like right now (non-blocking, safe on cold start)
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
        return PowerEstimatorOptionsFlow()


class PowerEstimatorOptionsFlow(config_entries.OptionsFlow):
    """Optional advanced settings (all pre-filled with zero-conf defaults)."""

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        if user_input is not None:
            return self.async_create_entry(title="", data=user_input)

        opts = self.config_entry.options or {}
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
        return self.async_show_form(step_id="init", data_schema=schema)

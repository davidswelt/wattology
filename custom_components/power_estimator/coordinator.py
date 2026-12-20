"""DataUpdateCoordinator for Power Estimator: persisted startup, background refits, and cold-start safety."""

from __future__ import annotations

import datetime as dt
import logging
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator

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
from .core.backends import FitConfig, PowerEstimator
from .core.model import estimate_current_room_power
from .core.trends import build_long_term_trend, render_long_term_energy_svg
from .ha_native import (
    BufferedModelStore,
    NativeHAInterface,
    create_ha_store,
    fetch_monthly_long_term_stats,
    find_companion_energy_sensor,
    snapshot_ha_context,
    state_obj_to_dict,
)

_LOGGER = logging.getLogger(__name__)


class PowerEstimatorCoordinator(DataUpdateCoordinator[dict[str, Any]]):
    """Manages periodic background NNLS fitting, `.storage` persistence, and live inference."""

    def __init__(
        self,
        hass: HomeAssistant,
        entry: Any,
        *,
        store: Any | None = None,
        history_fn: Any | None = None,
        stats_fn: Any | None = None,
        fetch_temps: bool = True,
    ) -> None:
        self.entry = entry
        self._store = store or create_ha_store(hass, entry.entry_id)
        self._history_fn = history_fn
        self._stats_fn = stats_fn
        self._fetch_temps = fetch_temps
        self.model: dict[str, Any] | None = None
        self.last_audit: dict[str, Any] | None = None
        self.long_term_trend: dict[str, Any] | None = None
        self.long_term_svg: bytes | None = None
        self.long_term_updated_at: dt.datetime | None = None
        self.status: str = "initializing"
        self.last_error: str | None = None

        refit_h = float(self._get_opt(CONF_REFIT_INTERVAL_HOURS, DEFAULT_REFIT_INTERVAL_HOURS))
        super().__init__(
            hass,
            _LOGGER,
            config_entry=entry,
            name=f"{DOMAIN}_{entry.entry_id}",
            update_interval=dt.timedelta(hours=max(1.0, refit_h)),
        )

    def _get_opt(self, key: str, default: Any) -> Any:
        opts = getattr(self.entry, "options", None) or {}
        data = getattr(self.entry, "data", None) or {}
        if key in opts:
            return opts[key]
        if key in data:
            return data[key]
        return default

    def build_fit_config(self) -> FitConfig:
        """Build a `FitConfig` from zero-conf defaults + any user options."""
        return FitConfig(
            total_sensor=str(self._get_opt(CONF_TOTAL_SENSOR, DEFAULT_TOTAL_SENSOR)),
            phase_sensors=str(self._get_opt(CONF_PHASE_SENSORS, DEFAULT_PHASE_SENSORS)),
            hours=float(self._get_opt(CONF_HOURS, DEFAULT_HOURS)),
            domains=str(self._get_opt(CONF_DOMAINS, DEFAULT_DOMAINS)),
            half_life_hours=float(self._get_opt(CONF_HALF_LIFE_HOURS, DEFAULT_HALF_LIFE_HOURS)),
            dimmer_gamma=float(self._get_opt(CONF_DIMMER_GAMMA, DEFAULT_DIMMER_GAMMA)),
            regression="delta",
        )

    async def async_load_persisted(self) -> bool:
        """Load a previously fitted model from HA `.storage` so sensors work immediately at boot."""
        try:
            saved = await self._store.async_load()
        except Exception as exc:
            _LOGGER.warning("Could not load persisted Power Estimator model: %s", exc)
            return False
        if isinstance(saved, dict) and "features" in saved:
            self.model = saved
            self.status = "ready"
            self.data = self._build_payload()
            return True
        self.status = "warming_up"
        self.data = self._build_payload()
        return False

    def _build_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "last_error": self.last_error,
            "model": self.model,
            "audit": self.last_audit,
            "long_term_trend": self.long_term_trend,
        }

    def _compute_long_term_sync(
        self,
        snapshot: dict[str, Any],
        total_sensor: str,
    ) -> tuple[dict[str, Any], bytes] | None:
        if not total_sensor:
            return None
        energy_sensor = find_companion_energy_sensor(
            snapshot.get("states") or [],
            total_sensor,
            snapshot.get("device_map") or {},
        )
        stat_ids = [total_sensor] + ([energy_sensor] if energy_sensor else [])
        if self._stats_fn is not None:
            stats_map = self._stats_fn(self.hass, stat_ids)
        else:
            stats_map = fetch_monthly_long_term_stats(self.hass, stat_ids)
        power_rows = stats_map.get(total_sensor) or []
        energy_rows = stats_map.get(energy_sensor) if energy_sensor else None
        if not power_rows and not energy_rows:
            return None
        trend = build_long_term_trend(
            power_rows,
            energy_rows,
            ha_config=snapshot.get("ha_config"),
            fetch_temps=self._fetch_temps,
        )
        svg = render_long_term_energy_svg(trend)
        return trend, svg

    async def _async_update_data(self) -> dict[str, Any]:
        """Run a non-blocking background refit in HA's executor thread."""
        snapshot = snapshot_ha_context(self.hass)
        cfg = self.build_fit_config()

        def _fit_sync() -> dict[str, Any]:
            ha = NativeHAInterface(self.hass, snapshot, history_fn=self._history_fn)
            buf = BufferedModelStore(self.model)
            est = PowerEstimator(ha=ha, store=buf, log_cb=lambda m: _LOGGER.debug("%s", m))
            return est.fit(cfg)

        try:
            new_model = await self.hass.async_add_executor_job(_fit_sync)
        except ValueError as exc:
            # Cold-start or sparse history: keep existing model (if any) and retry cleanly
            self.last_error = str(exc)
            self.status = "ready" if self.model is not None else "warming_up"
            _LOGGER.info("Power Estimator waiting for more history: %s", exc)
            return self._build_payload()
        except Exception as exc:
            self.last_error = str(exc)
            self.status = "error" if self.model is None else "ready"
            _LOGGER.warning("Power Estimator refit failed: %s", exc)
            return self._build_payload()

        self.model = new_model
        self.status = "ready"
        self.last_error = None
        try:
            await self._store.async_save(new_model)
        except Exception as exc:
            _LOGGER.warning("Failed to persist Power Estimator model: %s", exc)

        # Refresh long-term monthly energy + outside temperature SVG (non-fatal)
        try:
            tot_s = str(new_model.get("total_sensor") or "")
            lt = await self.hass.async_add_executor_job(self._compute_long_term_sync, snapshot, tot_s)
            if lt is not None:
                self.long_term_trend, self.long_term_svg = lt
                self.long_term_updated_at = dt.datetime.now(dt.timezone.utc)
        except Exception as exc:
            _LOGGER.debug("Long-term trend refresh skipped: %s", exc)

        return self._build_payload()

    async def async_run_audit(self) -> dict[str, Any] | None:
        """Run a deterministic energy audit in the executor thread."""
        if self.model is None:
            return None
        snapshot = snapshot_ha_context(self.hass)
        hours = float(self._get_opt(CONF_HOURS, DEFAULT_HOURS))
        kwh_raw = float(self._get_opt(CONF_KWH_RATE, 0.0) or 0.0)
        kwh_rate = kwh_raw if kwh_raw > 0.0 else None

        def _audit_sync() -> dict[str, Any]:
            ha = NativeHAInterface(self.hass, snapshot, history_fn=self._history_fn)
            buf = BufferedModelStore(self.model)
            est = PowerEstimator(ha=ha, store=buf)
            return est.run_audit(model=self.model, hours=hours, kwh_rate=kwh_rate, use_ai=False)

        try:
            self.last_audit = await self.hass.async_add_executor_job(_audit_sync)
            self.async_set_updated_data(self._build_payload())
            return self.last_audit
        except Exception as exc:
            _LOGGER.warning("Power Estimator energy audit failed: %s", exc)
            return None

    def get_tracked_entity_ids(self) -> set[str]:
        """Return all entity_ids whose live state changes affect room power estimates."""
        if not self.model:
            return set()
        tracked: set[str] = set()
        tot = str(self.model.get("total_sensor") or "")
        if tot and not tot.startswith("virtual:"):
            tracked.add(tot)
        for mc in self.model.get("metered_consumers") or []:
            eid = str(mc.get("entity_id") or "")
            if eid:
                tracked.add(eid)
        for feat in self.model.get("features") or []:
            for m in feat.get("members") or []:
                tracked.add(str(m))
        return tracked

    def compute_live_rooms(self) -> dict[str, Any] | None:
        """Compute current live room power (W) directly from `hass.states` in memory."""
        if not self.model:
            return None
        states_by_id = {
            str(getattr(s, "entity_id", s.get("entity_id", "") if isinstance(s, dict) else "")): state_obj_to_dict(s)
            for s in self.hass.states.async_all()
        }
        return estimate_current_room_power(self.model, states_by_id)

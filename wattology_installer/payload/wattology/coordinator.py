"""DataUpdateCoordinator for Wattology: persisted startup, background refits, live cache, and cold-start safety."""

from __future__ import annotations

import asyncio
from collections import deque
import copy
import datetime as dt
import logging
import math
import time
from typing import Any, Callable

from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.event import (
    async_call_later,
    async_track_state_change_event,
    async_track_time_interval,
)
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator

from .const import (
    CONF_CIRCUIT_SENSORS,
    CONF_DARK_LOADS,
    CONF_METERED_SENSORS,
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
from .core.audit import (
    build_ai_audit_prompt,
    build_rate_lookup_prompt,
    discover_ha_kwh_rate,
    parse_rate_from_llm_response,
)
from .core.backends import FitConfig, PowerEstimator
from .core.dark_loads import (
    MIN_DARK_LOAD_WATTS,
    _active_non_light_device_ids,
    build_residual_samples_from_history,
    detect_recent_dark_triggers,
    detect_unidentified_loads,
    format_phase_labels,
    normalize_dark_loads_list,
)
from .core.ha_integration import MAX_AI_TASK_ATTEMPTS, rank_ai_task_entities
from .core.model import (
    AI_GROUP_NAMES_PROMPT_VERSION,
    GROUP_NAME_MAX_CHARS,
    build_group_naming_prompt,
    estimate_current_room_power,
    group_members_signature,
    parse_group_naming_response,
    resolve_virtual_total_channels,
)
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

# Minimum interval (seconds) between live sensor state broadcasts so 1s power
# meters do not flood Home Assistant's recorder with 100k+ rows/day.
LIVE_MIN_UPDATE_INTERVAL_S = 10.0


class WattologyCoordinator(DataUpdateCoordinator[dict[str, Any]]):
    """Manages periodic background NNLS fitting, `.storage` persistence, and cached live inference."""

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
        self.audit_running: bool = False
        self.audit_updated_at: str | None = None
        self.long_term_trend: dict[str, Any] | None = None
        self.long_term_svg: bytes | None = None
        self.long_term_updated_at: dt.datetime | None = None
        self.status: str = "initializing"
        self.last_error: str | None = None

        # Centralized live-state tracking & cache (1 listener instead of N per sensor)
        self._live_rooms_cache: dict[str, Any] | None = None
        self._live_listeners: list[Callable[[dict[str, Any] | None], None]] = []
        self._energy_reset_listeners: list[Callable[[], None]] = []
        self._unsub_state_listener: Any = None
        self._unsub_energy_timer: Any = None
        self._unsub_warmup_retry: Any = None
        self._unsub_live_throttle: Any = None
        self._last_live_dispatch: float = 0.0
        self._tracked_ids: set[str] = set()
        self.show_ac_phases: bool = False
        self.show_phase_residuals: bool = False
        self._shutdown: bool = False
        self._fit_lock: asyncio.Lock = asyncio.Lock()
        self._next_fit_fresh_start: bool = False
        self._pending_topology_warnings: list[str] | None = None
        # Live dark-load matching state, 65-minute residual ring buffer, and live capture
        self._active_dark_ids: set[str] = set()
        self._residual_history: deque[tuple[float, dict[str, float], float | None]] = deque(maxlen=1200)
        self._device_on_history: deque[tuple[float, frozenset[str]]] = deque(maxlen=1200)
        self._dismissed_hypotheses: dict[str, float] = {}
        self._rejected_dark_loads: dict[str, tuple[float, list[str]]] = {}
        self._dark_trigger_fired_ts: dict[str, float] = {}
        self._dark_capture_baseline: tuple[float, dict[str, float], float | None] | None = None
        # In-memory per-consumer cumulative kWh (persisted in model._consumer_energy, zero extra HA entities)
        self._consumer_energy: dict[str, dict[str, Any]] = {}
        self._consumer_last_watts: dict[str, float] = {}
        self._consumer_last_ts: float | None = None
        self._consumer_last_saved_ts: float = 0.0
        self._consumer_energy_dirty: bool = False

        refit_h = float(self._get_opt(CONF_REFIT_INTERVAL_HOURS, DEFAULT_REFIT_INTERVAL_HOURS))
        super().__init__(
            hass,
            _LOGGER,
            config_entry=entry,
            name=f"{DOMAIN}_{entry.entry_id}",
            update_interval=dt.timedelta(hours=refit_h) if refit_h > 0.0 else None,
        )

    def _get_opt(self, key: str, default: Any) -> Any:
        opts = getattr(self.entry, "options", None) or {}
        data = getattr(self.entry, "data", None) or {}
        if key in opts:
            return opts[key]
        if key in data:
            return data[key]
        return default

    async def _async_run_recorder_job(self, func: Callable[..., Any], *args: Any) -> Any:
        """Run DB-touching work on HA's recorder executor when available (avoids frame warnings)."""
        rec = None
        try:
            from homeassistant.components.recorder import get_instance

            rec = get_instance(self.hass)
        except Exception:
            rec = None
        if rec is not None and hasattr(rec, "async_add_executor_job"):
            return await rec.async_add_executor_job(func, *args)
        return await self.hass.async_add_executor_job(func, *args)

    def build_fit_config(self) -> FitConfig:
        """Build a `FitConfig` from zero-conf defaults + any user options."""
        tot_str = str(self._get_opt(CONF_TOTAL_SENSOR, DEFAULT_TOTAL_SENSOR) or DEFAULT_TOTAL_SENSOR)
        raw_phases = self._get_opt(CONF_PHASE_SENSORS, DEFAULT_PHASE_SENSORS)
        if isinstance(raw_phases, list):
            clean_p = [str(x).strip() for x in raw_phases if str(x).strip()]
            if clean_p:
                phase_str = ",".join(clean_p)
            else:
                # Empty list only forces single-meter ("none") when total_sensor is explicitly chosen
                phase_str = "none" if tot_str.lower() != "auto" else "auto"
        else:
            phase_str = str(raw_phases or DEFAULT_PHASE_SENSORS)

        raw_domains = self._get_opt(CONF_DOMAINS, DEFAULT_DOMAINS)
        if isinstance(raw_domains, list):
            clean_d = [str(x).strip() for x in raw_domains if str(x).strip()]
            domains_str = ",".join(clean_d) if clean_d else DEFAULT_DOMAINS
        else:
            domains_str = str(raw_domains or DEFAULT_DOMAINS)

        raw_ov = self._get_opt(CONF_DEVICE_OVERRIDES, {}) or {}
        clean_ov: dict[str, float] = {}
        if isinstance(raw_ov, dict):
            for k, v in raw_ov.items():
                if v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv) and fv >= 0.0:
                    clean_ov[str(k)] = fv

        def _safe_pos_float(raw: Any, default: float, lo: float, hi: float) -> float:
            try:
                val = float(raw)
                if not math.isfinite(val) or val <= 0.0:
                    return float(default)
                return max(lo, min(val, hi))
            except (TypeError, ValueError):
                return float(default)

        hours_val = _safe_pos_float(self._get_opt(CONF_HOURS, DEFAULT_HOURS), DEFAULT_HOURS, 1.0, 2160.0)
        half_life_val = _safe_pos_float(
            self._get_opt(CONF_HALF_LIFE_HOURS, DEFAULT_HALF_LIFE_HOURS),
            DEFAULT_HALF_LIFE_HOURS,
            1.0,
            2160.0,
        )
        dimmer_gamma_val = _safe_pos_float(
            self._get_opt(CONF_DIMMER_GAMMA, DEFAULT_DIMMER_GAMMA),
            DEFAULT_DIMMER_GAMMA,
            0.1,
            5.0,
        )

        raw_circuits = self._get_opt(CONF_CIRCUIT_SENSORS, None)
        clean_circuits: dict[str, list[str]] | None = None
        if isinstance(raw_circuits, dict) and raw_circuits:
            clean_circuits = {
                str(c).strip(): [str(p).strip() for p in (ps or []) if str(p).strip()]
                for c, ps in raw_circuits.items()
                if str(c).strip()
            }

        raw_metered = self._get_opt(CONF_METERED_SENSORS, None)
        if raw_metered is None:
            metered_str = "auto"
        elif isinstance(raw_metered, list):
            clean_m = [str(x).strip() for x in raw_metered if str(x).strip()]
            metered_str = ",".join(clean_m) if clean_m else "none"
        else:
            metered_str = str(raw_metered).strip() or "none"

        dark_loads_cfg = normalize_dark_loads_list(self._get_opt(CONF_DARK_LOADS, None))

        return FitConfig(
            total_sensor=tot_str,
            phase_sensors=phase_str,
            circuit_sensors=clean_circuits,
            metered_sensors=metered_str,
            hours=hours_val,
            domains=domains_str,
            half_life_hours=half_life_val,
            dimmer_gamma=dimmer_gamma_val,
            regression="delta",
            device_overrides=clean_ov or None,
            dark_loads=dark_loads_cfg or None,
        )

    async def async_load_persisted(self) -> bool:
        """Load a previously fitted model from HA `.storage` so sensors work immediately at boot."""
        try:
            saved = await self._store.async_load()
        except Exception as exc:
            _LOGGER.warning("Could not load persisted Wattology model: %s", exc)
            return False
        if isinstance(saved, dict) and "features" in saved:
            self.model = saved
            lt_saved = saved.get("_long_term_trend")
            if isinstance(lt_saved, dict) and lt_saved.get("months"):
                self.long_term_trend = lt_saved
                try:
                    self.long_term_svg = render_long_term_energy_svg(lt_saved)
                    self.long_term_updated_at = dt.datetime.now(dt.timezone.utc)
                except Exception:
                    pass
            audit_saved = saved.get("_last_audit")
            if isinstance(audit_saved, dict) and "findings" in audit_saved:
                self.last_audit = audit_saved
                self.audit_updated_at = saved.get("_audit_updated_at")
            self._load_consumer_energy(saved.get("_consumer_energy"))
            self.status = "ready"
            self._refresh_live_subscription()
            self.data = self._build_payload()
            self._maybe_schedule_group_naming_backfill()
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
            "audit_running": self.audit_running,
            "long_term_trend": self.long_term_trend,
        }

    async def async_save_model(self) -> None:
        """Persist current `self.model` to HA `.storage`."""
        if isinstance(self.model, dict):
            await self._store.async_save(self.model)

    def _schedule_warmup_retry(self, delay_seconds: float = 900.0) -> None:
        """Schedule a one-shot retry when cold-start has insufficient history yet."""
        if self._unsub_warmup_retry is not None:
            return
        try:
            from homeassistant.helpers.event import async_call_later

            @callback
            def _on_retry(_now: Any) -> None:
                self._unsub_warmup_retry = None
                if self.model is None:
                    self.hass.async_create_task(self.async_request_refresh())

            self._unsub_warmup_retry = async_call_later(self.hass, delay_seconds, _on_retry)
        except Exception:
            pass

    async def _async_compute_long_term(
        self,
        snapshot: dict[str, Any],
        total_sensor: str,
        phase_sensors: list[str] | None = None,
    ) -> tuple[dict[str, Any], bytes] | None:
        if not total_sensor:
            return None
        real_phases = [p for p in (phase_sensors or []) if p and not str(p).startswith("virtual:")]
        is_virtual_total = total_sensor.startswith("virtual:")
        if is_virtual_total and not real_phases:
            return None

        if is_virtual_total:
            stat_ids = list(real_phases)
            energy_sensor = None
        else:
            energy_sensor = find_companion_energy_sensor(
                snapshot.get("states") or [],
                total_sensor,
                snapshot.get("device_map") or {},
            )
            stat_ids = [total_sensor] + ([energy_sensor] if energy_sensor else [])

        # 1. Recorder DB query runs strictly on the recorder executor.
        #    `fetch_monthly_long_term_stats` requests HA unit conversion to W / kWh;
        #    custom `_stats_fn` callers may return native units, so normalize via snapshot.
        unit_by_eid = {
            str(s.get("entity_id") or ""): str((s.get("attributes") or {}).get("unit_of_measurement") or "").strip()
            for s in (snapshot.get("states") or [])
            if s.get("entity_id")
        }
        if self._stats_fn is not None:
            stats_map = await self._async_run_recorder_job(self._stats_fn, self.hass, stat_ids)
            power_unit = unit_by_eid.get(total_sensor, "W") if not is_virtual_total else "W"
            energy_unit = unit_by_eid.get(energy_sensor, "kWh") if energy_sensor else "kWh"
        else:
            stats_map = await self._async_run_recorder_job(fetch_monthly_long_term_stats, self.hass, stat_ids)
            power_unit = "W"
            energy_unit = "kWh"

        if is_virtual_total:
            # Sum monthly mean power across phases for no-total-sensor setups
            by_start: dict[float, float] = {}
            _p_factors = {"W": 1.0, "w": 1.0, "kW": 1000.0, "kw": 1000.0, "KW": 1000.0, "mW": 0.001, "MW": 1e6}
            for ps in real_phases:
                p_mult = _p_factors.get(unit_by_eid.get(ps, "W"), 1.0) if self._stats_fn is not None else 1.0
                for row in stats_map.get(ps) or []:
                    st_val = row.get("start")
                    m_val = row.get("mean")
                    if st_val is not None and m_val is not None:
                        by_start[float(st_val)] = by_start.get(float(st_val), 0.0) + float(m_val) * p_mult
            power_rows = [{"start": k, "mean": v} for k, v in sorted(by_start.items())]
            energy_rows = None
        else:
            power_rows = stats_map.get(total_sensor) or []
            energy_rows = stats_map.get(energy_sensor) if energy_sensor else None

        if not power_rows and not energy_rows:
            return None

        # 2. Optional Open-Meteo network fetch & SVG rendering run on the general executor (not recorder!)
        def _build_svg() -> tuple[dict[str, Any], bytes]:
            trend = build_long_term_trend(
                power_rows,
                energy_rows,
                ha_config=snapshot.get("ha_config"),
                fetch_temps=self._fetch_temps,
                power_unit=power_unit,
                energy_unit=energy_unit,
            )
            return trend, render_long_term_energy_svg(trend)

        return await self.hass.async_add_executor_job(_build_svg)

    def create_background_task(self, coro: Any, name: str) -> Any:
        """Spawn a task tied to the config entry lifecycle when supported by HA."""
        entry_bg = getattr(self.entry, "async_create_background_task", None)
        if callable(entry_bg) and self.hass is not None:
            return entry_bg(self.hass, coro, name)
        if self.hass is not None and hasattr(self.hass, "async_create_task"):
            return self.hass.async_create_task(coro)
        return None

    async def async_shutdown(self) -> None:
        """Mark coordinator shut down, flush pending consumer kWh, and cancel all timers/listeners."""
        self._shutdown = True
        self.async_shutdown_listeners()
        if self._consumer_energy_dirty and isinstance(self.model, dict):
            try:
                self.model["_consumer_energy"] = self._export_consumer_energy()
                self._consumer_energy_dirty = False
                await self.async_save_model()
            except Exception as exc:
                _LOGGER.debug("Shutdown flush of consumer energy skipped: %s", exc)
        parent_shutdown = getattr(super(), "async_shutdown", None)
        if callable(parent_shutdown):
            await parent_shutdown()

    async def async_request_fresh_refresh(self) -> None:
        """Trigger a background refit from scratch (`fresh_start=True`, skipping Kalman warm-start)."""
        self._next_fit_fresh_start = True
        await self.async_request_refresh()

    async def _async_update_data(self) -> dict[str, Any]:
        """Run a serialized, non-blocking background fit (recorder DB on recorder executor, fit persisted)."""
        async with self._fit_lock:
            if self._shutdown:
                return self._build_payload()
            prev_status = self.status
            self.status = "learning"
            self.async_set_updated_data(self._build_payload())

            snapshot = snapshot_ha_context(self.hass)
            cfg = self.build_fit_config()
            is_fresh = self._next_fit_fresh_start
            if is_fresh:
                cfg.fresh_start = True
                self._next_fit_fresh_start = False
            model_snapshot = None if cfg.fresh_start else (
                copy.deepcopy(self.model) if isinstance(self.model, dict) else None
            )

            def _fit_sync() -> dict[str, Any]:
                ha = NativeHAInterface(self.hass, snapshot, history_fn=self._history_fn)
                buf = BufferedModelStore(model_snapshot)
                est = PowerEstimator(ha=ha, store=buf, log_cb=lambda m: _LOGGER.debug("%s", m))
                return est.fit(cfg)

            try:
                new_model = await self._async_run_recorder_job(_fit_sync)
            except asyncio.CancelledError:
                if is_fresh:
                    self._next_fit_fresh_start = True
                self.status = "ready" if self.model is not None else prev_status
                raise
            except ValueError as exc:
                if is_fresh:
                    self._next_fit_fresh_start = True
                if self._shutdown:
                    return self._build_payload()
                # Cold-start or sparse history: keep existing model (if any) and auto-retry later
                self.last_error = str(exc)
                self.status = "ready" if self.model is not None else "warming_up"
                if self.model is None:
                    self._schedule_warmup_retry()
                _LOGGER.info("Wattology waiting for more history: %s", exc)
                return self._build_payload()
            except Exception as exc:
                if is_fresh:
                    self._next_fit_fresh_start = True
                if self._shutdown:
                    return self._build_payload()
                self.last_error = str(exc)
                self.status = "error" if self.model is None else "ready"
                _LOGGER.warning("Wattology refit failed: %s", exc)
                return self._build_payload()

            if self._shutdown:
                return self._build_payload()

            if self._unsub_warmup_retry is not None:
                try:
                    self._unsub_warmup_retry()
                except Exception:
                    pass
                self._unsub_warmup_retry = None

            # Preserve latest persisted audit report, cached tariff rate, dashboard version, and AI group names
            cur_model = self.model if isinstance(self.model, dict) else {}
            for carry_key in (
                "_last_audit",
                "_audit_updated_at",
                "_cached_kwh_rate",
                "_dashboard_version",
                "_ai_group_names",
                "_ai_group_names_v",
                "_consumer_energy",
            ):
                if carry_key in cur_model and carry_key not in new_model:
                    new_model[carry_key] = copy.deepcopy(cur_model[carry_key])
            if self._consumer_energy:
                new_model["_consumer_energy"] = self._export_consumer_energy()

            self.model = new_model
            self._pending_topology_warnings = None
            self.status = "ready"
            self.last_error = None
            self._live_rooms_cache = None
            self._refresh_live_subscription()
            # Propose short, distinguishable AI names for >=4-member groups in one batch query (non-fatal)
            try:
                if await self._async_refresh_group_names(new_model, snapshot):
                    self._live_rooms_cache = None
            except Exception as exc:
                _LOGGER.debug("AI group naming skipped: %s", exc)
            # Refresh long-term monthly energy + outside temperature SVG (non-fatal)
            try:
                tot_s = str(new_model.get("total_sensor") or "")
                ph_list = [str(p) for p in (new_model.get("phase_sensors") or []) if p]
                lt = await self._async_compute_long_term(snapshot, tot_s, ph_list)
                if not self._shutdown and lt is not None:
                    self.long_term_trend, self.long_term_svg = lt
                    self.long_term_updated_at = dt.datetime.now(dt.timezone.utc)
                    new_model["_long_term_trend"] = self.long_term_trend
            except Exception as exc:
                _LOGGER.debug("Long-term trend refresh skipped: %s", exc)

            if self._shutdown:
                return self._build_payload()

            try:
                await self._store.async_save(new_model)
            except Exception as exc:
                _LOGGER.warning("Failed to persist Wattology model: %s", exc)

            # Send a concise HA persistent notification summarizing what was learned
            if not self._shutdown:
                await self._async_notify_model_learned(new_model)

            return self._build_payload()

    async def _async_notify_model_learned(self, model: dict[str, Any]) -> None:
        """Post a user-friendly HA notification summarizing recognized meters and learned loads."""
        services = getattr(self.hass, "services", None)
        if services is None or not hasattr(services, "async_call"):
            return
        try:
            topo = model.get("meter_topology") or {}
            topo_desc = str(topo.get("description") or topo.get("topology") or "Unknown meter")
            total_s = str(model.get("total_sensor") or "")
            phases = [str(p) for p in (model.get("phase_sensors") or []) if p]
            feats = [f for f in (model.get("features") or []) if float(f.get("watts_total") or 0.0) >= 1.0]
            areas = sorted({str(f.get("area") or "Unassigned") for f in feats})
            fit = model.get("fit") or {}
            tot_m = (fit.get("total_metrics_sum_of_phases") or {}).get("test") or {}
            r2 = tot_m.get("r2")
            mae = tot_m.get("mae_w")
            base_w = float(model.get("baseline_total") or 0.0)

            lines = [
                f"**Meter:** {topo_desc}",
                f"**Total sensor:** `{total_s}`" if total_s else "",
                f"**Channels ({len(phases)}):** " + ", ".join(f"`{p}`" for p in phases) if phases else "",
                f"**Estimated loads:** {len(feats)} controllable loads across {len(areas)} rooms (Baseline: {base_w:.0f} W)",
            ]
            if r2 is not None and mae is not None:
                lines.append(f"**Accuracy:** R² = {float(r2):.2f}, ±{float(mae):.0f} W MAE")
            msg = "\n".join(line for line in lines if line)
            await services.async_call(
                "persistent_notification",
                "create",
                {
                    "title": "Wattology: Power Loads Learned",
                    "message": msg,
                    "notification_id": f"{DOMAIN}_learn_loads",
                },
            )
        except Exception as exc:
            _LOGGER.debug("Could not post Wattology learn notification: %s", exc)

    def _get_preferred_ai_task_entity_id(self) -> str | None:
        """Return Home Assistant's configured default `gen_data_entity_id`, if set."""
        if self.hass is None or not isinstance(getattr(self.hass, "data", None), dict):
            return None
        hass_data = self.hass.data
        candidate_keys: list[Any] = ["ai_task_preferences"]
        try:
            from homeassistant.components import ai_task as ai_task_comp

            for attr in ("DATA_PREFERENCES",):
                k = getattr(ai_task_comp, attr, None)
                if k is not None:
                    candidate_keys.insert(0, k)
        except Exception:
            pass
        try:
            from homeassistant.components.ai_task import const as ai_task_const

            k = getattr(ai_task_const, "DATA_PREFERENCES", None)
            if k is not None and k not in candidate_keys:
                candidate_keys.insert(0, k)
        except Exception:
            pass

        for key in candidate_keys:
            prefs = hass_data.get(key)
            if prefs is None:
                continue
            eid = (
                prefs.get("gen_data_entity_id")
                if isinstance(prefs, dict)
                else getattr(prefs, "gen_data_entity_id", None)
            )
            if isinstance(eid, str) and eid.startswith("ai_task."):
                return eid
        return None

    def _collect_ai_task_metadata(self, entity_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Read platform, model, disabled state, and loaded state for `ai_task.*` entities."""
        if self.hass is None or not entity_ids:
            return {}
        out: dict[str, dict[str, Any]] = {}
        ent_reg = None
        try:
            from homeassistant.helpers import entity_registry as er

            ent_reg = er.async_get(self.hass)
        except Exception:
            ent_reg = None
        if ent_reg is None:
            return out

        cfg_entries = getattr(self.hass, "config_entries", None)
        get_entry = getattr(cfg_entries, "async_get_entry", None) if cfg_entries is not None else None

        for eid in entity_ids:
            try:
                reg_ent = ent_reg.async_get(eid)
            except Exception:
                reg_ent = None
            if reg_ent is None:
                continue
            platform = str(getattr(reg_ent, "platform", "") or "")
            disabled = getattr(reg_ent, "disabled_by", None) is not None
            model_hint = ""
            entry_loaded: bool | None = None
            entry_id = getattr(reg_ent, "config_entry_id", None)
            sub_id = getattr(reg_ent, "config_subentry_id", None)
            if entry_id and callable(get_entry):
                try:
                    entry = get_entry(entry_id)
                    if entry is not None:
                        st_obj = getattr(entry, "state", None)
                        if st_obj is not None:
                            st_val = str(getattr(st_obj, "value", st_obj)).lower()
                            entry_loaded = st_val == "loaded"
                        sub_map = getattr(entry, "subentries", None)
                        if sub_id and isinstance(sub_map, dict) and sub_id in sub_map:
                            sub = sub_map[sub_id]
                            sub_data = getattr(sub, "data", None) or {}
                            if isinstance(sub_data, dict):
                                model_hint = str(
                                    sub_data.get("chat_model")
                                    or sub_data.get("model")
                                    or getattr(sub, "title", "")
                                    or ""
                                )
                        if not model_hint:
                            opts = getattr(entry, "options", None) or {}
                            if isinstance(opts, dict):
                                model_hint = str(opts.get("chat_model") or opts.get("model") or "")
                except Exception:
                    pass
            out[eid] = {
                "platform": platform,
                "model": model_hint,
                "disabled": disabled,
                "entry_loaded": entry_loaded,
            }
        return out

    def get_ranked_ai_task_entities(self, max_candidates: int | None = None) -> list[str]:
        """Return usable `ai_task.*` entities ranked: HA default -> Gemini -> Claude -> OpenAI -> other."""
        if self.hass is None or getattr(self.hass, "states", None) is None:
            return []
        try:
            all_states = self.hass.states.async_all()
        except Exception:
            return []
        ai_states = []
        ai_eids: list[str] = []
        for st in all_states:
            eid = str(getattr(st, "entity_id", st.get("entity_id", "") if isinstance(st, dict) else "")).strip()
            if eid.startswith("ai_task."):
                ai_states.append(st)
                ai_eids.append(eid)
        if not ai_states:
            return []
        meta = self._collect_ai_task_metadata(ai_eids)
        preferred = self._get_preferred_ai_task_entity_id()
        ranked = rank_ai_task_entities(ai_states, preferred_entity_id=preferred, metadata_by_id=meta)
        if max_candidates is not None and max_candidates > 0:
            return ranked[:max_candidates]
        return ranked

    def get_ai_task_entity_id(self) -> str | None:
        """Return the highest-priority available `ai_task.*` entity_id configured in HA, or None."""
        ranked = self.get_ranked_ai_task_entities(max_candidates=1)
        return ranked[0] if ranked else None

    async def _async_call_ai_task(
        self,
        task_name: str,
        instructions: str,
        *,
        parser: Callable[[Any], Any] | None = None,
        max_attempts: int = MAX_AI_TASK_ATTEMPTS,
        timeout_s: float = 45.0,
    ) -> tuple[Any, str | None]:
        """Try up to `max_attempts` ranked `ai_task.*` entities until one returns a valid response.

        Returns `(result, entity_id_used)`, or `(None, None)` if all attempts fail.
        """
        if self._shutdown or self.hass is None:
            return None, None
        services = getattr(self.hass, "services", None)
        if services is None or not hasattr(services, "async_call"):
            return None, None
        candidates = self.get_ranked_ai_task_entities(max_candidates=max(1, int(max_attempts)))
        if not candidates:
            return None, None

        for idx, ai_ent in enumerate(candidates):
            if self._shutdown:
                return None, None
            try:
                resp = await asyncio.wait_for(
                    services.async_call(
                        "ai_task",
                        "generate_data",
                        {
                            "entity_id": ai_ent,
                            "task_name": task_name,
                            "instructions": instructions,
                        },
                        blocking=True,
                        return_response=True,
                    ),
                    timeout=timeout_s,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                _LOGGER.warning(
                    "Wattology AI task '%s' failed on %s (%d/%d): %s",
                    task_name,
                    ai_ent,
                    idx + 1,
                    len(candidates),
                    exc,
                )
                continue

            if self._shutdown:
                return None, None

            if parser is not None:
                try:
                    parsed = parser(resp)
                except Exception as exc:
                    _LOGGER.warning(
                        "Wattology AI task '%s' parser failed on %s (%d/%d): %s",
                        task_name,
                        ai_ent,
                        idx + 1,
                        len(candidates),
                        exc,
                    )
                    continue
                if parsed is not None and parsed != {} and parsed != "":
                    return parsed, ai_ent
                _LOGGER.warning(
                    "Wattology AI task '%s' returned unusable output on %s (%d/%d); trying next LLM",
                    task_name,
                    ai_ent,
                    idx + 1,
                    len(candidates),
                )
                continue

            text = (
                str(resp.get("data") or resp.get("text") or "").strip()
                if isinstance(resp, dict)
                else (str(resp).strip() if resp is not None else "")
            )
            if text:
                return text, ai_ent
            _LOGGER.warning(
                "Wattology AI task '%s' returned empty response on %s (%d/%d); trying next LLM",
                task_name,
                ai_ent,
                idx + 1,
                len(candidates),
            )
        return None, None

    def _friendly_name_map(self, snapshot: dict[str, Any] | None = None) -> dict[str, str]:
        fname_by_id: dict[str, str] = {}
        raw_states = (
            (snapshot.get("states") or [])
            if isinstance(snapshot, dict)
            else (
                self.hass.states.async_all()
                if self.hass is not None and getattr(self.hass, "states", None) is not None
                else []
            )
        )
        for st in raw_states:
            eid = str(getattr(st, "entity_id", st.get("entity_id", "") if isinstance(st, dict) else ""))
            if not eid:
                continue
            attrs = getattr(st, "attributes", None) if not isinstance(st, dict) else st.get("attributes")
            fn = str((attrs or {}).get("friendly_name") or "").strip()
            if fn:
                fname_by_id[eid] = fn
        return fname_by_id

    def _has_unnamed_large_groups(self, model: dict[str, Any] | None) -> bool:
        if not isinstance(model, dict):
            return False
        stale_prompt = int(model.get("_ai_group_names_v") or 0) < AI_GROUP_NAMES_PROMPT_VERSION
        cached = model.get("_ai_group_names")
        cached_map = {} if stale_prompt else (cached if isinstance(cached, dict) else {})
        fname_by_id = self._friendly_name_map()
        for f in model.get("features") or []:
            members = [str(m) for m in (f.get("members") or []) if m]
            if len(members) < 4:
                continue
            uniq_names = list(
                dict.fromkeys(
                    fname_by_id.get(m) or m.split(".", 1)[-1].replace("_", " ").strip().title()
                    for m in members
                )
            )
            if len(uniq_names) >= 4:
                sig = group_members_signature(members)
                if sig and not str(cached_map.get(sig) or "").strip():
                    return True
        return False

    def _maybe_schedule_group_naming_backfill(self) -> None:
        """Schedule a single non-blocking LLM group-naming pass for persisted models lacking names."""
        if self._shutdown or self.hass is None or not self._has_unnamed_large_groups(self.model):
            return
        can_spawn = callable(getattr(self.entry, "async_create_background_task", None)) or hasattr(
            self.hass, "async_create_task"
        )
        if not can_spawn:
            return

        def _launch(_event: Any = None) -> None:
            if not self._shutdown and self._has_unnamed_large_groups(self.model) and self.get_ai_task_entity_id():
                self.create_background_task(self._async_backfill_group_names(), "wattology_group_names")

        bus = getattr(self.hass, "bus", None)
        if not getattr(self.hass, "is_running", True) and bus is not None and hasattr(bus, "async_listen_once"):
            bus.async_listen_once("homeassistant_started", _launch)
        elif self.get_ai_task_entity_id():
            _launch()

    async def _async_backfill_group_names(self) -> None:
        if self._shutdown or not isinstance(self.model, dict):
            return
        try:
            updated = await self._async_refresh_group_names(self.model)
        except Exception as exc:
            _LOGGER.debug("Background AI group naming skipped: %s", exc)
            return
        if updated and not self._shutdown:
            self._live_rooms_cache = None
            try:
                await self._store.async_save(self.model)
            except Exception as exc:
                _LOGGER.debug("Could not persist AI group names: %s", exc)
            self.async_set_updated_data(self._build_payload())

    async def _async_refresh_group_names(
        self,
        model: dict[str, Any],
        snapshot: dict[str, Any] | None = None,
    ) -> bool:
        """Query HA's configured `ai_task.*` entity ONCE for short names of all >=4-unique-name groups."""
        if self._shutdown or not isinstance(model, dict):
            return False
        ai_ent = self.get_ai_task_entity_id()
        services = getattr(self.hass, "services", None) if self.hass is not None else None
        if not ai_ent or services is None or not hasattr(services, "async_call"):
            return False

        stale_prompt = int(model.get("_ai_group_names_v") or 0) < AI_GROUP_NAMES_PROMPT_VERSION
        cached: dict[str, str] = (
            {}
            if stale_prompt
            else (
                {str(k): str(v) for k, v in model["_ai_group_names"].items() if k and v}
                if isinstance(model.get("_ai_group_names"), dict)
                else {}
            )
        )

        fname_by_id = self._friendly_name_map(snapshot)

        def _fname(eid: str) -> str:
            return fname_by_id.get(eid) or eid.split(".", 1)[-1].replace("_", " ").strip().title()

        groups_to_name: list[dict[str, Any]] = []
        id_to_sig: dict[str, str] = {}
        seen_sigs: set[str] = set()
        for f in model.get("features") or []:
            members = [str(m) for m in (f.get("members") or []) if m]
            if len(members) < 4:
                continue
            uniq_names = list(dict.fromkeys(_fname(m) for m in members))
            if len(uniq_names) < 4:
                continue
            sig = group_members_signature(members)
            if not sig or sig in seen_sigs or cached.get(sig):
                continue
            seen_sigs.add(sig)
            gid = f"G{len(groups_to_name) + 1}"
            id_to_sig[gid] = sig
            kind = "lights" if all(m.startswith("light.") for m in members) else "devices"
            groups_to_name.append({
                "id": gid,
                "area": str(f.get("area") or "Unassigned"),
                "kind": kind,
                "member_names": uniq_names,
            })

        if not groups_to_name:
            return False

        existing_names = list(cached.values())
        prompt = build_group_naming_prompt(
            groups_to_name,
            max_chars=GROUP_NAME_MAX_CHARS,
            existing_names=existing_names,
        )
        existing_set = set(existing_names)
        parsed, _used_ent = await self._async_call_ai_task(
            "Wattology Group Names",
            prompt,
            parser=lambda resp: parse_group_naming_response(
                resp,
                id_to_sig,
                max_chars=GROUP_NAME_MAX_CHARS,
                existing_names=existing_set,
            ) or None,
            timeout_s=35.0,
        )
        if self._shutdown or not isinstance(parsed, dict) or not parsed:
            return False
        cached.update(parsed)
        model["_ai_group_names"] = cached
        model["_ai_group_names_v"] = AI_GROUP_NAMES_PROMPT_VERSION
        return True

    async def async_run_audit(self) -> dict[str, Any] | None:
        """Run a deterministic energy audit + native HA `ai_task` coaching report."""
        if self.model is None or self.audit_running:
            return None
        ai_ent = self.get_ai_task_entity_id()
        if not ai_ent:
            _LOGGER.warning("Cannot run AI Audit: no available ai_task.* entity configured.")
            return None

        self.audit_running = True
        self.async_set_updated_data(self._build_payload())

        snapshot = snapshot_ha_context(self.hass)
        hours = DEFAULT_HOURS
        kwh_raw = float(self._get_opt(CONF_KWH_RATE, 0.0) or 0.0)
        kwh_rate: float | None = kwh_raw if kwh_raw > 0.0 else None
        rate_source: str | None = "user_override" if kwh_rate is not None else None

        # Check HA's Energy Dashboard preferences + tariff sensors before asking the LLM
        energy_prefs: dict[str, Any] | None = None
        if kwh_rate is None:
            try:
                from homeassistant.components.energy.data import async_get_manager

                mgr = await async_get_manager(self.hass)
                if mgr is not None and isinstance(mgr.data, dict):
                    energy_prefs = mgr.data
            except Exception:
                pass
            states_by_id = {str(s.get("entity_id") or ""): s for s in (snapshot.get("states") or [])}
            ha_rate = discover_ha_kwh_rate(states_by_id, energy_prefs)
            if ha_rate is not None:
                kwh_rate, rate_source = ha_rate

        # If no HA tariff is configured, use cached or freshly LLM-estimated local $/kWh
        services = getattr(self.hass, "services", None)
        if kwh_rate is None and isinstance(self.model, dict):
            cached = self.model.get("_cached_kwh_rate")
            if isinstance(cached, dict) and cached.get("rate"):
                try:
                    cached_ts = dt.datetime.fromisoformat(str(cached.get("updated_at") or ""))
                    if (dt.datetime.now(dt.timezone.utc) - cached_ts).days < 30:
                        kwh_rate = float(cached["rate"])
                        rate_source = "llm_estimated"
                except Exception:
                    pass

        if kwh_rate is None and services is not None and hasattr(services, "async_call"):
            try:
                rate_prompt = build_rate_lookup_prompt(snapshot.get("ha_config"))

                def _parse_rate_resp(rate_resp: Any) -> float | None:
                    raw_txt = (
                        str(rate_resp.get("data") or rate_resp.get("text") or "")
                        if isinstance(rate_resp, dict)
                        else str(rate_resp or "")
                    )
                    return parse_rate_from_llm_response(raw_txt)

                parsed_rate, _ = await self._async_call_ai_task(
                    "Wattology Local Electricity Rate",
                    rate_prompt,
                    parser=_parse_rate_resp,
                    timeout_s=25.0,
                )
                if parsed_rate is not None:
                    kwh_rate = float(parsed_rate)
                    rate_source = "llm_estimated"
                    if isinstance(self.model, dict):
                        self.model["_cached_kwh_rate"] = {
                            "rate": float(parsed_rate),
                            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                        }
            except Exception as exc:
                _LOGGER.debug("LLM electricity rate lookup skipped: %s", exc)

        audit_model_snapshot = copy.deepcopy(self.model)

        def _audit_sync() -> dict[str, Any]:
            ha = NativeHAInterface(self.hass, snapshot, history_fn=self._history_fn)
            buf = BufferedModelStore(audit_model_snapshot)
            est = PowerEstimator(ha=ha, store=buf)
            return est.run_audit(
                model=audit_model_snapshot,
                hours=hours,
                kwh_rate=kwh_rate,
                rate_source=rate_source,
                energy_prefs=energy_prefs,
                use_ai=False,
            )

        try:
            audit = await self._async_run_recorder_job(_audit_sync)
            if self._shutdown:
                return None
            prompt = build_ai_audit_prompt(audit)
            ai_advice, used_ai_ent = await self._async_call_ai_task(
                "Wattology Energy Audit",
                prompt,
                timeout_s=60.0,
            )
            audit["ai_task_entity"] = used_ai_ent or ai_ent
            if ai_advice:
                audit["ai_advice"] = str(ai_advice)

            if self._shutdown:
                return None
            self.last_audit = audit
            self.audit_updated_at = dt.datetime.now(dt.timezone.utc).isoformat()
            if isinstance(self.model, dict):
                self.model["_last_audit"] = self.last_audit
                self.model["_audit_updated_at"] = self.audit_updated_at
                try:
                    await self._store.async_save(self.model)
                except Exception as exc:
                    _LOGGER.debug("Could not persist audit result: %s", exc)
                await self._async_notify_audit_complete(self.last_audit)
            return self.last_audit
        except Exception as exc:
            _LOGGER.warning("Wattology AI energy audit failed: %s", exc)
            return None
        finally:
            self.audit_running = False
            self.async_set_updated_data(self._build_payload())

    async def _async_notify_audit_complete(self, audit: dict[str, Any]) -> None:
        """Post a concise HA notification with the AI Energy Audit report."""
        services = getattr(self.hass, "services", None)
        if services is None or not hasattr(services, "async_call"):
            return
        try:
            ai_advice = str(audit.get("ai_advice") or "").strip()
            if ai_advice:
                msg = ai_advice
            else:
                findings = audit.get("findings") or []
                sym = str((audit.get("location") or {}).get("currency_symbol") or "$")
                if not findings:
                    msg = "No notable energy waste detected in recent history."
                else:
                    lines = [f"Found **{len(findings)}** potential energy savings opportunities:"]
                    for f in findings[:5]:
                        s_yr = f.get("potential_savings_year")
                        k_yr = f.get("potential_kwh_year")
                        tail = f" (~{sym}{float(s_yr):.0f}/yr, {float(k_yr):.0f} kWh/yr)" if s_yr and k_yr else ""
                        lines.append(f"- {f.get('summary') or f.get('entity')}{tail}")
                    msg = "\n".join(lines)
            await services.async_call(
                "persistent_notification",
                "create",
                {
                    "title": "Wattology: AI Energy Audit Complete",
                    "message": msg,
                    "notification_id": f"{DOMAIN}_energy_audit",
                },
            )
        except Exception as exc:
            _LOGGER.debug("Could not post Wattology audit notification: %s", exc)

    # ------------------------------------------------------------------
    # Centralized live state tracking, caching, and cumulative energy hooks
    # ------------------------------------------------------------------
    def async_add_live_listener(
        self, listener: Callable[[dict[str, Any] | None], None]
    ) -> Callable[[], None]:
        """Subscribe a live power/energy sensor to centralized state ticks."""
        self._live_listeners.append(listener)
        self._refresh_live_subscription()

        @callback
        def _unsub() -> None:
            if listener in self._live_listeners:
                self._live_listeners.remove(listener)

        return _unsub

    def async_add_energy_reset_listener(self, listener: Callable[[], None]) -> Callable[[], None]:
        """Subscribe a cumulative kWh sensor to Reset Cumulative Energy events."""
        self._energy_reset_listeners.append(listener)

        @callback
        def _unsub() -> None:
            if listener in self._energy_reset_listeners:
                self._energy_reset_listeners.remove(listener)

        return _unsub

    @staticmethod
    def _consumer_key(c: dict[str, Any]) -> str:
        dl_id = str(c.get("dark_load_id") or "").strip()
        if dl_id:
            return f"dark:{dl_id}"
        eid = str(c.get("entity_id") or "").strip()
        if eid:
            return f"ent:{eid}"
        return f"grp:{str(c.get('area_slug') or '')}:{str(c.get('name') or '')}"

    def _load_consumer_energy(self, raw: Any) -> None:
        self._consumer_energy.clear()
        if not isinstance(raw, dict):
            return
        for k, v in raw.items():
            if not isinstance(v, dict):
                continue
            try:
                kwh = max(0.0, float(v.get("kwh") or 0.0))
            except (TypeError, ValueError):
                continue
            if not (kwh == kwh and kwh < 1e9):
                continue
            self._consumer_energy[str(k)] = {
                "key": str(k),
                "name": str(v.get("name") or k),
                "area": str(v.get("area") or "Unassigned"),
                "area_slug": str(v.get("area_slug") or ""),
                "kind": str(v.get("kind") or "modeled"),
                "entity_id": str(v.get("entity_id") or ""),
                "dark_load_id": str(v.get("dark_load_id") or ""),
                "group_details": str(v.get("group_details") or ""),
                "kwh": kwh,
            }

    def _export_consumer_energy(self, max_entries: int = 100) -> dict[str, dict[str, Any]]:
        ranked = sorted(
            (v for v in self._consumer_energy.values() if float(v.get("kwh") or 0.0) >= 0.001),
            key=lambda x: -float(x.get("kwh") or 0.0),
        )[:max_entries]
        return {
            str(item["key"]): {
                "name": item["name"],
                "area": item["area"],
                "area_slug": item["area_slug"],
                "kind": item["kind"],
                "entity_id": item["entity_id"],
                "dark_load_id": item["dark_load_id"],
                "group_details": item["group_details"],
                "kwh": round(float(item["kwh"]), 4),
            }
            for item in ranked
        }

    def _integrate_consumer_energy(self, live: dict[str, Any], now_ts: float) -> None:
        """Integrate active consumer power (left-Riemann kWh) in memory and attach kWh to live payload."""
        if self._consumer_last_ts is not None:
            dt_s = float(now_ts) - self._consumer_last_ts
            if 0.0 < dt_s <= 3600.0:
                for ckey, prev_w in self._consumer_last_watts.items():
                    if prev_w > 0.0 and ckey in self._consumer_energy:
                        self._consumer_energy[ckey]["kwh"] += prev_w * dt_s / 3_600_000.0
                        self._consumer_energy_dirty = True
        self._consumer_last_ts = float(now_ts)

        next_last_watts: dict[str, float] = {}
        active_list = live.get("active_consumers") or []
        for c in active_list:
            ckey = self._consumer_key(c)
            w = max(0.0, float(c.get("watts") or 0.0))
            entry = self._consumer_energy.get(ckey)
            if entry is None:
                entry = {
                    "key": ckey,
                    "name": str(c.get("name") or ""),
                    "area": str(c.get("area") or "Unassigned"),
                    "area_slug": str(c.get("area_slug") or ""),
                    "kind": str(c.get("kind") or "modeled"),
                    "entity_id": str(c.get("entity_id") or ""),
                    "dark_load_id": str(c.get("dark_load_id") or ""),
                    "group_details": str(c.get("group_details") or ""),
                    "kwh": 0.0,
                }
                self._consumer_energy[ckey] = entry
            else:
                entry["name"] = str(c.get("name") or entry["name"])
                entry["area"] = str(c.get("area") or entry["area"])
                entry["area_slug"] = str(c.get("area_slug") or entry["area_slug"])
                entry["kind"] = str(c.get("kind") or entry["kind"])
                if c.get("entity_id"):
                    entry["entity_id"] = str(c["entity_id"])
                if c.get("dark_load_id"):
                    entry["dark_load_id"] = str(c["dark_load_id"])
                if c.get("group_details"):
                    entry["group_details"] = str(c["group_details"])
            c["kwh"] = round(float(entry["kwh"]), 2)
            if w > 0.0:
                next_last_watts[ckey] = w
        self._consumer_last_watts = next_last_watts

        by_kwh: list[dict[str, Any]] = []
        for ckey, entry in self._consumer_energy.items():
            kwh_val = float(entry.get("kwh") or 0.0)
            live_w = float(next_last_watts.get(ckey, 0.0))
            if kwh_val < 0.01 and live_w < 5.0:
                continue
            item: dict[str, Any] = {
                "name": entry["name"],
                "area": entry["area"],
                "area_slug": entry["area_slug"],
                "kind": entry["kind"],
                "watts": round(live_w, 1),
                "kwh": round(kwh_val, 2),
            }
            if entry.get("entity_id"):
                item["entity_id"] = entry["entity_id"]
            if entry.get("dark_load_id"):
                item["dark_load_id"] = entry["dark_load_id"]
            if entry.get("group_details"):
                item["group_details"] = entry["group_details"]
            by_kwh.append(item)
        by_kwh.sort(key=lambda x: (-float(x["kwh"]), -float(x["watts"]), str(x["name"])))
        live["top_consumers_by_kwh"] = by_kwh[:12]

        # Periodically persist accumulated per-consumer kWh into existing `.storage` model (every 10 min)
        if (
            self._consumer_energy_dirty
            and not self._shutdown
            and isinstance(self.model, dict)
            and (float(now_ts) - self._consumer_last_saved_ts) >= 600.0
        ):
            self.model["_consumer_energy"] = self._export_consumer_energy()
            self._consumer_last_saved_ts = float(now_ts)
            self._consumer_energy_dirty = False
            can_spawn = callable(getattr(self.entry, "async_create_background_task", None)) or hasattr(
                self.hass, "async_create_task"
            )
            if can_spawn:
                self.create_background_task(self.async_save_model(), f"{DOMAIN}_save_consumer_energy")

    @callback
    def async_reset_cumulative_energy(self) -> None:
        """Reset all native Wattology cumulative kWh sensors and per-consumer totals to 0.0."""
        self._consumer_energy.clear()
        self._consumer_last_watts.clear()
        self._consumer_last_ts = None
        self._consumer_energy_dirty = False
        if isinstance(self.model, dict):
            self.model["_consumer_energy"] = {}
            can_spawn = callable(getattr(self.entry, "async_create_background_task", None)) or hasattr(
                self.hass, "async_create_task"
            )
            if can_spawn:
                self.create_background_task(self.async_save_model(), f"{DOMAIN}_reset_consumer_energy")
        self._live_rooms_cache = None
        for listener in list(self._energy_reset_listeners):
            listener()
        if not self._shutdown and self._live_listeners:
            self._dispatch_live_update()

    @callback
    def async_shutdown_listeners(self) -> None:
        """Clean up centralized state and timer listeners on unload."""
        self._shutdown = True
        if self._unsub_state_listener is not None:
            self._unsub_state_listener()
            self._unsub_state_listener = None
        if self._unsub_energy_timer is not None:
            self._unsub_energy_timer()
            self._unsub_energy_timer = None
        if self._unsub_warmup_retry is not None:
            self._unsub_warmup_retry()
            self._unsub_warmup_retry = None
        if self._unsub_live_throttle is not None:
            self._unsub_live_throttle()
            self._unsub_live_throttle = None
        self._tracked_ids.clear()

    @callback
    def _refresh_live_subscription(self) -> None:
        if self.hass is None or self._shutdown:
            return
        new_ids = self.get_tracked_entity_ids()
        if new_ids != self._tracked_ids or self._unsub_state_listener is None:
            if self._unsub_state_listener is not None:
                self._unsub_state_listener()
                self._unsub_state_listener = None
            self._tracked_ids = set(new_ids)
            if new_ids:
                try:
                    self._unsub_state_listener = async_track_state_change_event(
                        self.hass, sorted(new_ids), self._on_live_tick
                    )
                except Exception:
                    pass
        if self._unsub_energy_timer is None and self.model is not None:
            try:
                self._unsub_energy_timer = async_track_time_interval(
                    self.hass, self._on_live_tick, dt.timedelta(seconds=60)
                )
            except Exception:
                pass

    @callback
    def _dispatch_live_update(self) -> None:
        if self._unsub_live_throttle is not None:
            self._unsub_live_throttle()
            self._unsub_live_throttle = None
        self._last_live_dispatch = time.monotonic()
        self._live_rooms_cache = None
        live = self.compute_live_rooms(force=True)
        for listener in list(self._live_listeners):
            listener(live)

    @callback
    def _on_live_throttle_flush(self, _now: Any = None) -> None:
        self._unsub_live_throttle = None
        self._dispatch_live_update()

    def _record_dark_trigger_event(self, event: Any, now_ts: float | None = None) -> None:
        """Record a live firing of any Unmetered Appliance's optional `start_triggers` entity."""
        data = getattr(event, "data", None)
        if not isinstance(data, dict):
            return
        eid = str(data.get("entity_id") or "")
        if not eid:
            return
        dark_loads = normalize_dark_loads_list(self._get_opt(CONF_DARK_LOADS, None))
        matched_ids = [dl["id"] for dl in dark_loads if eid in (dl.get("start_triggers") or [])]
        if not matched_ids:
            return
        new_st = data.get("new_state")
        old_st = data.get("old_state")
        if new_st is None:
            return
        new_val = str(
            new_st.get("state") if isinstance(new_st, dict) else getattr(new_st, "state", "")
        ).strip().lower()
        old_val = str(
            old_st.get("state") if isinstance(old_st, dict) else getattr(old_st, "state", "")
        ).strip().lower() if old_st is not None else ""
        if new_val in ("unknown", "unavailable", ""):
            return
        dom = eid.split(".", 1)[0].lower()
        fired = False
        if dom in ("button", "input_button", "event"):
            fired = new_val != old_val
        elif dom in ("script", "automation", "remote"):
            new_attrs = (new_st.get("attributes") if isinstance(new_st, dict) else getattr(new_st, "attributes", None)) or {}
            old_attrs = (old_st.get("attributes") if isinstance(old_st, dict) else getattr(old_st, "attributes", None)) or {} if old_st is not None else {}
            new_lt = new_attrs.get("last_triggered")
            old_lt = old_attrs.get("last_triggered")
            fired = (new_val == "on" and old_val != "on") or (bool(new_lt) and new_lt != old_lt)
        else:
            # switch / light / input_boolean: catch transition to ON (incl. sub-second relay flashes)
            fired = new_val == "on" and old_val != "on"
        if fired:
            cur_ts = float(now_ts) if now_ts is not None else time.time()
            for dl_id in matched_ids:
                self._dark_trigger_fired_ts[dl_id] = cur_ts

    @callback
    def _on_live_tick(self, _event_or_now: Any = None) -> None:
        if _event_or_now is not None and hasattr(_event_or_now, "data"):
            self._record_dark_trigger_event(_event_or_now)
        now = time.monotonic()
        elapsed = now - self._last_live_dispatch
        if self._last_live_dispatch <= 0.0 or elapsed >= LIVE_MIN_UPDATE_INTERVAL_S:
            self._dispatch_live_update()
            return
        if self._unsub_live_throttle is None and self.hass is not None:
            remaining = max(0.1, LIVE_MIN_UPDATE_INTERVAL_S - elapsed)
            try:
                self._unsub_live_throttle = async_call_later(
                    self.hass, remaining, self._on_live_throttle_flush
                )
            except Exception:
                self._dispatch_live_update()

    def get_tracked_entity_ids(self) -> set[str]:
        """Return all entity_ids whose live state changes affect room power estimates."""
        if not self.model:
            return set()
        tracked: set[str] = set()
        tot = str(self.model.get("total_sensor") or "")
        if tot and not tot.startswith("virtual:"):
            tracked.add(tot)
        elif tot.startswith("virtual:"):
            for ch in resolve_virtual_total_channels(
                self.model.get("phase_sensors"),
                self.model.get("parent_phase_sensors"),
                self.model.get("virtual_phase_residuals"),
            ):
                tracked.add(ch)
        for mc in self.model.get("metered_consumers") or []:
            eid = str(mc.get("entity_id") or "")
            if eid:
                tracked.add(eid)
        for cid in self.model.get("monitored_circuits") or []:
            eid = str(cid or "")
            if eid and not eid.startswith("virtual:"):
                tracked.add(eid)
        for p_key in ("phase_sensors", "parent_phase_sensors"):
            for pid in self.model.get(p_key) or []:
                eid = str(pid or "")
                if eid and not eid.startswith("virtual:"):
                    tracked.add(eid)
        for feat in self.model.get("features") or []:
            for m in feat.get("members") or []:
                tracked.add(str(m))
        for ov_key in (self._get_opt(CONF_DEVICE_OVERRIDES, None) or {}).keys():
            if "." in str(ov_key):
                tracked.add(str(ov_key))
        for dl in normalize_dark_loads_list(self._get_opt(CONF_DARK_LOADS, None)):
            for tid in dl.get("start_triggers") or []:
                if "." in str(tid):
                    tracked.add(str(tid))
        return tracked

    def get_dark_load_entity_ids(self) -> dict[str, str]:
        """Resolve `{dark_load_id: binary_sensor_entity_id}` via HA's entity registry."""
        dark_loads = normalize_dark_loads_list(self._get_opt(CONF_DARK_LOADS, None))
        if not dark_loads or self.hass is None:
            return {}
        try:
            from homeassistant.helpers import entity_registry as er

            ent_reg = er.async_get(self.hass)
        except Exception:
            return {}
        if ent_reg is None or not hasattr(ent_reg, "async_get_entity_id"):
            return {}
        out: dict[str, str] = {}
        for dl in dark_loads:
            dl_id = dl["id"]
            uid = f"{self.entry.entry_id}_dark_{dl_id}"
            try:
                eid = ent_reg.async_get_entity_id("binary_sensor", DOMAIN, uid)
            except Exception:
                eid = None
            if eid:
                out[dl_id] = str(eid)
        return out

    def dismiss_dark_hypothesis(self, sig: str, ttl_s: float = 86400.0) -> None:
        """Dismiss a hypothesized dark-load signature for `ttl_s` seconds (default 24 h)."""
        key = str(sig or "").strip()
        if not key:
            return
        self._dismissed_hypotheses[key] = time.time() + max(60.0, float(ttl_s))
        self._live_rooms_cache = None
        self._dispatch_live_update()

    def reject_dark_load(
        self, dl_id: str, *, ttl_s: float = 600.0, now_ts: float | None = None
    ) -> dict[str, Any] | None:
        """Mark an active dark-load detection as wrong for the current run.

        Suppresses `dl_id` until its target phase residual drops back to idle (<200 W)
        or `ttl_s` expires, and seeds the current unexplained residual so it appears
        immediately under Unidentified Loads (Last Hour) for one-click tracking.
        """
        key = str(dl_id or "").strip()
        if not key:
            return None
        cur_ts = float(now_ts) if now_ts is not None else time.time()
        dark_loads = normalize_dark_loads_list(self._get_opt(CONF_DARK_LOADS, None))
        dl = next((d for d in dark_loads if d["id"] == key), None)
        phases = list(dl.get("all_phases") or dl.get("phases") or []) if dl else []
        self._rejected_dark_loads[key] = (cur_ts + max(30.0, float(ttl_s)), phases)
        self._active_dark_ids.discard(key)
        self._dark_trigger_fired_ts.pop(key, None)
        self._live_rooms_cache = None
        live = self.compute_live_rooms(force=True, now_ts=cur_ts)
        if live:
            post_bp = dict(live.get("post_dark_residual_by_phase") or {})
            post_tot = live.get("post_dark_residual_total")
            elev = (
                sum(max(0.0, float(v)) for v in post_bp.values())
                if post_bp
                else (max(0.0, float(post_tot)) if post_tot is not None else 0.0)
            )
            if elev >= MIN_DARK_LOAD_WATTS:
                # Replace the last 15 s of pre-rejection samples (which had the falsely
                # matched load subtracted) so the true load surfaces immediately.
                while self._residual_history and self._residual_history[-1][0] >= (cur_ts - 16.0):
                    self._residual_history.pop()
                self._residual_history.append((cur_ts - 15.0, post_bp, post_tot))
                self._residual_history.append((cur_ts, post_bp, post_tot))
        self._live_rooms_cache = None
        self._dispatch_live_update()
        return self._live_rooms_cache

    async def async_seed_residual_history(self, lookback_minutes: float = 65.0) -> int:
        """Backfill the last ~60 min of post-HA residuals from Recorder after a restart."""
        if self._shutdown or not self.model or self.hass is None:
            return 0
        tracked = sorted(self.get_tracked_entity_ids())
        if not tracked:
            return 0
        snapshot = snapshot_ha_context(self.hass)
        model_snap = copy.deepcopy(self.model)
        overrides = dict(self._get_opt(CONF_DEVICE_OVERRIDES, None) or {})
        dark_loads = normalize_dark_loads_list(self._get_opt(CONF_DARK_LOADS, None))
        end_dt = dt.datetime.now(dt.timezone.utc)
        start_dt = end_dt - dt.timedelta(minutes=max(5.0, float(lookback_minutes)))

        def _seed_sync() -> tuple[list[tuple[float, dict[str, float], float | None]], list[tuple[float, frozenset[str]]]]:
            ha = NativeHAInterface(self.hass, snapshot, history_fn=self._history_fn)
            hist = ha.get_history(tracked, start_dt, end_dt)
            if not hist:
                return [], []
            return build_residual_samples_from_history(
                model_snap,
                hist,
                start_ts=start_dt.timestamp(),
                end_ts=end_dt.timestamp(),
                step_s=15.0,
                device_overrides=overrides,
                dark_loads=dark_loads,
                return_device_on=True,
            )

        try:
            seeded, seeded_devs = await self._async_run_recorder_job(_seed_sync)
        except Exception as exc:
            _LOGGER.debug("Skipping startup dark-load residual backfill: %s", exc)
            return 0
        if self._shutdown or not seeded:
            return 0

        # Prepend historical samples strictly older than any live samples already collected
        earliest_live = self._residual_history[0][0] if self._residual_history else float("inf")
        prefix = [s for s in seeded if s[0] < earliest_live]
        dev_prefix = [d for d in seeded_devs if d[0] < earliest_live]
        if prefix:
            combined = prefix + list(self._residual_history)
            cutoff = time.time() - 3900.0
            self._residual_history = deque(
                (s for s in combined if s[0] >= cutoff),
                maxlen=1200,
            )
            if dev_prefix:
                comb_devs = dev_prefix + list(self._device_on_history)
                self._device_on_history = deque(
                    (d for d in comb_devs if d[0] >= cutoff),
                    maxlen=1200,
                )
            self._live_rooms_cache = None
            self._dispatch_live_update()
        return len(prefix)

    def capture_dark_load_start(self) -> dict[str, Any]:
        """Snapshot current post-HA residuals before the user turns on an unmonitored appliance."""
        live = self.compute_live_rooms(force=True) or {}
        r_bp = dict(live.get("residual_by_phase") or {})
        r_tot = live.get("unaccounted_w")
        if r_tot is None and r_bp:
            r_tot = round(sum(r_bp.values()), 1)
        now_ts = time.time()
        self._dark_capture_baseline = (now_ts, r_bp, float(r_tot) if r_tot is not None else None)
        return {
            "started": True,
            "baseline_by_phase": r_bp,
            "baseline_total": round(float(r_tot), 1) if r_tot is not None else 0.0,
        }

    def capture_dark_load_measure(self) -> dict[str, Any]:
        """Measure ΔR_p since `capture_dark_load_start()` to capture an appliance's signature."""
        if self._dark_capture_baseline is None:
            return {"ok": False, "error": "Start capture before measuring."}
        _t0, base_bp, base_tot = self._dark_capture_baseline
        live = self.compute_live_rooms(force=True) or {}
        cur_bp = dict(live.get("residual_by_phase") or {})
        cur_tot = live.get("unaccounted_w")
        if cur_tot is None and cur_bp:
            cur_tot = round(sum(cur_bp.values()), 1)

        w_by_p: dict[str, float] = {}
        if cur_bp and base_bp:
            deltas = {ps: max(0.0, float(cur_bp.get(ps, 0.0)) - float(base_bp.get(ps, 0.0))) for ps in cur_bp}
            pos_sum = sum(deltas.values())
            for ps, dv in sorted(deltas.items()):
                if dv >= max(100.0, 0.20 * pos_sum):
                    w_by_p[ps] = round(dv, 0)
            w_tot = round(sum(w_by_p.values()), 0)
        elif cur_tot is not None and base_tot is not None:
            w_tot = round(max(0.0, float(cur_tot) - float(base_tot)), 0)
        else:
            w_tot = 0.0

        self._dark_capture_baseline = None
        if w_tot < MIN_DARK_LOAD_WATTS:
            return {
                "ok": False,
                "watts_total": w_tot,
                "error": (
                    f"Measured power jump was only {w_tot:.0f} W "
                    f"(minimum is {MIN_DARK_LOAD_WATTS:.0f} W). Make sure the appliance is actively heating/running."
                ),
            }
        phases = sorted(w_by_p.keys())
        return {
            "ok": True,
            "watts_total": w_tot,
            "watts_by_phase": w_by_p,
            "phases": phases,
            "phase_label": format_phase_labels(phases),
        }

    def compute_live_rooms(
        self, *, force: bool = False, now_ts: float | None = None
    ) -> dict[str, Any] | None:
        """Compute current live room power (W) using O(|tracked|) `hass.states.get()` with caching."""
        if not self.model:
            return None
        if not force and self._live_rooms_cache is not None:
            return self._live_rooms_cache

        tracked = self.get_tracked_entity_ids()
        states_by_id: dict[str, dict[str, Any]] = {}
        get_fn = getattr(self.hass.states, "get", None)
        if callable(get_fn) and tracked:
            for eid in tracked:
                st = get_fn(eid)
                if st is not None:
                    states_by_id[eid] = state_obj_to_dict(st)
        else:
            for s in self.hass.states.async_all():
                eid = str(getattr(s, "entity_id", s.get("entity_id", "") if isinstance(s, dict) else ""))
                if not tracked or eid in tracked:
                    states_by_id[eid] = state_obj_to_dict(s)

        cur_ts = float(now_ts) if now_ts is not None else time.time()
        # Prune expired dark-load rejections before matching
        if self._rejected_dark_loads:
            self._rejected_dark_loads = {
                k: v for k, v in self._rejected_dark_loads.items() if v[0] > cur_ts
            }
        active_rejected_ids = set(self._rejected_dark_loads.keys())

        overrides = self._get_opt(CONF_DEVICE_OVERRIDES, None) or {}
        dark_loads = normalize_dark_loads_list(self._get_opt(CONF_DARK_LOADS, None))
        dark_eids = self.get_dark_load_entity_ids() if dark_loads else {}
        if dark_loads:
            self._dark_trigger_fired_ts = detect_recent_dark_triggers(
                dark_loads,
                states_by_id,
                now_ts=cur_ts,
                prev_trigger_ts=self._dark_trigger_fired_ts,
            )
        else:
            self._dark_trigger_fired_ts.clear()
        triggered_dark_ids = set(self._dark_trigger_fired_ts.keys()) - active_rejected_ids
        live = estimate_current_room_power(
            self.model,
            states_by_id,
            device_overrides=overrides,
            dark_loads=dark_loads,
            prev_active_dark_ids=self._active_dark_ids,
            dark_entity_ids=dark_eids,
            excluded_dark_ids=active_rejected_ids,
            triggered_dark_ids=triggered_dark_ids,
        )
        self._active_dark_ids = set((live.get("active_dark_loads") or {}).keys())

        # Auto-reset a rejected dark load as soon as its phase residual returns to idle (<200 W)
        if self._rejected_dark_loads:
            pre_bp = live.get("residual_by_phase") or {}
            pre_tot = live.get("unaccounted_w")
            for rj_id, (_exp, rj_phases) in list(self._rejected_dark_loads.items()):
                if rj_phases and all(ps in pre_bp for ps in rj_phases):
                    if sum(max(0.0, float(pre_bp[ps])) for ps in rj_phases) < 200.0:
                        self._rejected_dark_loads.pop(rj_id, None)
                elif not rj_phases and pre_tot is not None and float(pre_tot) < 200.0 and not self._active_dark_ids:
                    self._rejected_dark_loads.pop(rj_id, None)
            active_rejected_ids = set(self._rejected_dark_loads.keys())

        # Record post-dark residual in rolling 65-minute ring buffer for unidentified-load hypotheses
        post_bp = dict(live.get("post_dark_residual_by_phase") or {})
        post_tot = live.get("post_dark_residual_total")
        should_append = True
        if self._residual_history:
            last_t, _last_bp, last_tot = self._residual_history[-1]
            dt_prev = cur_ts - last_t
            tot_jump = abs((post_tot or 0.0) - (last_tot or 0.0))
            if dt_prev < 2.0 and tot_jump < 50.0:
                should_append = False
        if should_append:
            self._residual_history.append((cur_ts, post_bp, post_tot))
            self._device_on_history.append((cur_ts, _active_non_light_device_ids(self.model, states_by_id)))
            cutoff = cur_ts - 3900.0
            while self._residual_history and self._residual_history[0][0] < cutoff:
                self._residual_history.popleft()
            while self._device_on_history and self._device_on_history[0][0] < cutoff:
                self._device_on_history.popleft()

        # Prune expired dismissals and compute hypothesized dark loads in the last hour
        active_dismissed = {k for k, exp in list(self._dismissed_hypotheses.items()) if exp > cur_ts}
        if len(active_dismissed) != len(self._dismissed_hypotheses):
            self._dismissed_hypotheses = {k: self._dismissed_hypotheses[k] for k in active_dismissed}
        non_rejected_dark = [d for d in dark_loads if d["id"] not in active_rejected_ids]
        dev_names = {
            eid: str((st.get("attributes") or {}).get("friendly_name") or eid.split(".", 1)[-1].replace("_", " ").title())
            for eid, st in states_by_id.items()
            if not eid.startswith("light.")
        }
        live["hypothesized_dark_loads"] = detect_unidentified_loads(
            list(self._residual_history),
            now_ts=cur_ts,
            min_watts=MIN_DARK_LOAD_WATTS,
            dismissed_sigs=active_dismissed,
            configured_dark_loads=non_rejected_dark,
            device_on_history=list(self._device_on_history),
            device_names=dev_names,
        )
        self._integrate_consumer_energy(live, cur_ts)
        self._live_rooms_cache = live
        return self._live_rooms_cache

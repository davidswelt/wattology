"""Abstract HA & storage interfaces, CLI/REST adapters, and the unified PowerEstimator orchestrator.

This module decouples the core disaggregation pipeline (`PowerEstimator`) from
how Home Assistant is accessed (`HAInterface`) and how fitted models are stored
(`ModelStore`):

  - **CLI / continuous development** uses `RestHAInterface` (HTTP REST API) +
    `JsonFileModelStore` (`nnls_model.json`).
  - **Future HA custom integration** plugs in a `NativeHAInterface(hass)`
    (in-memory `hass.states`, `device_registry`, `area_registry`, and
    `recorder.history`) + `HAStorageModelStore(hass, entry_id)`
    (`homeassistant.helpers.storage.Store`) with zero changes to `model.py`,
    `topology.py`, or `PowerEstimator`.
  - **Tests** use an in-memory `HAInterface` + `MemoryModelStore` (zero network,
    zero disk).
"""

from __future__ import annotations

import datetime as dt
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .audit import (
    build_ai_audit_prompt,
    build_energy_audit,
)
from .ha_integration import (
    HomeAssistantClient,
    discover_ai_task_entity,
    fetch_ai_task_energy_audit,
    fetch_ai_task_priors,
    fetch_history_chunked,
    fetch_linked_automation_groups,
    remove_room_sensors_from_ha,
    sync_room_sensors_to_ha,
)
from .model import (
    _extract_watts_series,
    apply_incremental_warm_start,
    attach_group_priors,
    build_event_dataset,
    build_features,
    build_metered_consumers_summary,
    build_priors_map,
    detect_momentary_power_triggers,
    estimate_current_room_power,
    extract_uncertain_devices,
    fit_nnls_model,
    format_history_span_warning,
    resolve_virtual_total_channels,
    suggest_active_learning_toggles,
    summarize_history_span,
    synthesize_virtual_total_series,
)
from .topology import (
    check_net_solar_meter_warnings,
    check_phase_sum_warnings,
    check_recorder_config_warnings,
    compile_manual_topology,
    discover_dimmable_entities,
    discover_entity_ids,
    discover_metered_power_sensors,
    discover_power_meter_topology,
    extract_leaf_light_groups,
    filter_metered_consumers_from_history,
    select_topology_probe_devices,
)

TOPOLOGY_PREFETCH_HOURS = 48.0
LOW_RAM_THRESHOLD_GB = 2.5
LOW_RAM_INITIAL_FIT_MAX_HOURS = 120.0


def _detect_total_ram_gb() -> float | None:
    """Return total host RAM in GiB on Linux via /proc/meminfo, or None elsewhere."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = float(parts[1])
                        return kb / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


# ---------------------------------------------------------------------------
# Abstract Ports (Interfaces)
# ---------------------------------------------------------------------------

class HAInterface(ABC):
    """Abstract interface for reading HA state/history and syncing sensors."""

    @abstractmethod
    def get_states(self) -> list[dict[str, Any]]:
        """Return all current entity state dicts (`entity_id`, `state`, `attributes`)."""

    @abstractmethod
    def get_area_map(self) -> dict[str, str]:
        """Return `{entity_id: area_name}`."""

    @abstractmethod
    def get_device_map(self) -> dict[str, str]:
        """Return `{entity_id: device_id}` from the device registry."""

    def get_entity_category_map(self) -> dict[str, str]:
        """Return `{entity_id: entity_category}` (`'config'` / `'diagnostic'`) from the entity registry."""
        return {}

    def get_platform_map(self) -> dict[str, str]:
        """Return `{entity_id: integration_platform}` (e.g. `'powercalc'`, `'emporia_vue'`) from entity registry."""
        return {}

    def get_energy_hints(self) -> dict[str, list[str]]:
        """Return HA Energy Dashboard power-sensor hints (`grid_power`, `solar_power`, `battery_power`)."""
        return {}

    def get_recorder_info(self) -> dict[str, Any]:
        """Return HA recorder retention (`keep_days`) and `excluded_entities` diagnostics, if available."""
        return {}

    @abstractmethod
    def get_history(
        self,
        entity_ids: list[str],
        start: dt.datetime,
        end: dt.datetime,
        progress_cb: Callable[[int, int, bool], None] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return `{entity_id: [state_rows...]}` over `[start, end]`."""

    def get_config(self) -> dict[str, Any]:
        """Return HA core config (`time_zone`, `country`, `currency`, `latitude`, `longitude`)."""
        return {}

    def get_linked_automation_groups(self, states: list[dict[str, Any]]) -> list[list[str]]:
        """Return entity-ID groups linked by automations/blueprints (optional)."""
        return []

    def get_ai_task_priors(
        self,
        entities: list[tuple[str, str, str]],
        ai_task_entity: str,
    ) -> dict[str, dict[str, Any]]:
        """Optional hook to query an HA `ai_task.*` entity for device wattage priors."""
        return {}

    def run_ai_energy_audit(self, prompt: str, ai_task_entity: str) -> str:
        """Optional hook to ask HA's `ai_task.*` entity for energy-saving recommendations."""
        return ""

    def sync_sensors(self, model: dict[str, Any], dry_run: bool = False) -> dict[str, list[str]]:
        """Push or refresh derived power sensors in Home Assistant (optional)."""
        return {"created": [], "updated": []}

    def remove_sensors(self, model: dict[str, Any] | None = None, dry_run: bool = False) -> dict[str, list[str]]:
        """Delete derived Template helper sensors previously synced to Home Assistant (optional)."""
        return {"removed": [], "skipped": []}


class ModelStore(ABC):
    """Abstract persistence layer for fitted wattology models."""

    @abstractmethod
    def load(self) -> dict[str, Any] | None:
        """Load the previously saved model dict, or `None` if none exists yet."""

    @abstractmethod
    def save(self, model: dict[str, Any]) -> None:
        """Persist `model` durably."""


# ---------------------------------------------------------------------------
# Concrete Adapters (CLI / REST / JSON / In-Memory)
# ---------------------------------------------------------------------------

class RestHAInterface(HAInterface):
    """CLI/REST implementation of `HAInterface` backed by `HomeAssistantClient`."""

    def __init__(self, client: HomeAssistantClient, chunk_size: int = 20):
        self.client = client
        self.chunk_size = chunk_size

    def get_states(self) -> list[dict[str, Any]]:
        return self.client.get_states()

    def get_config(self) -> dict[str, Any]:
        return self.client.get_config()

    def get_area_map(self) -> dict[str, str]:
        return self.client.get_area_map()

    def get_device_map(self) -> dict[str, str]:
        return self.client.get_device_map()

    def get_history(
        self,
        entity_ids: list[str],
        start: dt.datetime,
        end: dt.datetime,
        progress_cb: Callable[[int, int, bool], None] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        return fetch_history_chunked(
            self.client,
            entity_ids,
            start,
            end,
            chunk_size=self.chunk_size,
            progress_cb=progress_cb,
        )

    def get_linked_automation_groups(self, states: list[dict[str, Any]]) -> list[list[str]]:
        return fetch_linked_automation_groups(self.client, states)

    def get_ai_task_priors(
        self,
        entities: list[tuple[str, str, str]],
        ai_task_entity: str,
    ) -> dict[str, dict[str, Any]]:
        return fetch_ai_task_priors(self.client, entities, ai_task_entity)

    def run_ai_energy_audit(self, prompt: str, ai_task_entity: str) -> str:
        return fetch_ai_task_energy_audit(self.client, prompt, ai_task_entity)

    def sync_sensors(self, model: dict[str, Any], dry_run: bool = False) -> dict[str, list[str]]:
        return sync_room_sensors_to_ha(self.client, model, dry_run=dry_run)

    def remove_sensors(self, model: dict[str, Any] | None = None, dry_run: bool = False) -> dict[str, list[str]]:
        return remove_room_sensors_from_ha(self.client, model=model, dry_run=dry_run)


class JsonFileModelStore(ModelStore):
    """Persist fitted models as pretty-printed UTF-8 JSON on local disk."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, model: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


class MemoryModelStore(ModelStore):
    """In-memory `ModelStore` for unit tests and ephemeral dry-runs."""

    def __init__(self, initial: dict[str, Any] | None = None):
        self._model: dict[str, Any] | None = initial

    def load(self) -> dict[str, Any] | None:
        return self._model

    def save(self, model: dict[str, Any]) -> None:
        self._model = model


# ---------------------------------------------------------------------------
# Unified Orchestrator (Shared by CLI and Future HA Coordinator)
# ---------------------------------------------------------------------------

@dataclass
class FitConfig:
    """Backend-agnostic configuration for `PowerEstimator.fit()`."""

    total_sensor: str = "auto"
    phase_sensors: str = "auto"
    circuit_sensors: dict[str, list[str]] | None = None
    metered_sensors: str = "auto"
    hours: float = 60.0
    guard_seconds: float = 4.0
    blackout_seconds: float = 600.0
    no_auto_blackout: bool = False
    mode: str = "group"
    regression: str = "delta"
    min_metered_std: float = 5.0
    min_multiphase_watts: float = 500.0
    colinearity: float = 0.95
    ridge: float = 0.01
    half_life_hours: float = 0.0
    dimmer_upper_sigma: float = 1.0
    dimmer_gamma: float = 1.0
    test_fraction: float = 0.2
    areas: str = ""
    domains: str = "light,switch,humidifier,fan,climate,media_player"
    use_ai_task: bool = False
    ai_task_entity: str = ""
    device_overrides: dict[str, float] | None = None
    dark_loads: list[dict[str, Any]] | None = None
    fresh_start: bool = False


class PowerEstimator:
    """Backend-agnostic orchestrator for fitting, live room inference, and sensor sync."""

    def __init__(
        self,
        ha: HAInterface,
        store: ModelStore,
        log_cb: Callable[[str], None] | None = None,
    ):
        self.ha = ha
        self.store = store
        self._log = log_cb or (lambda _msg: None)

    def fit(
        self,
        config: FitConfig | None = None,
        *,
        now: dt.datetime | None = None,
        progress_cb: Callable[[int, int, bool], None] | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end discovery, history fetch, NNLS fitting, and persist the model."""
        cfg = config or FitConfig()
        if cfg.dimmer_upper_sigma < 0.0:
            raise ValueError("dimmer_upper_sigma must be >= 0.")
        if cfg.dimmer_gamma <= 0.0:
            raise ValueError("dimmer_gamma must be > 0.")

        domains = tuple(x.strip() for x in cfg.domains.split(",") if x.strip())
        areas_filter = {x.strip().lower() for x in cfg.areas.split(",") if x.strip()} or None

        self._log("Fetching entity list, area map, and linked automations...")
        states = self.ha.get_states()
        area_map = self.ha.get_area_map()
        linked_groups = self.ha.get_linked_automation_groups(states)
        ha_groups = extract_leaf_light_groups(states)
        dimmable_ids = discover_dimmable_entities(states)
        if linked_groups or ha_groups:
            self._log(
                f"Found {len(linked_groups)} automation-linked group(s) "
                f"and {len(ha_groups)} HA leaf light group(s)."
            )
        states_by_id = {s.get("entity_id", ""): s for s in states}
        device_map = self.ha.get_device_map()
        entity_category_map = self.ha.get_entity_category_map()
        platform_map = self.ha.get_platform_map()

        prev_model: dict[str, Any] | None = None
        if not cfg.fresh_start:
            try:
                loaded_prev = self.store.load()
                if isinstance(loaded_prev, dict):
                    prev_model = loaded_prev
            except Exception:
                prev_model = None

        effective_hours = float(cfg.hours)
        if prev_model is None and effective_hours > LOW_RAM_INITIAL_FIT_MAX_HOURS:
            total_ram_gb = _detect_total_ram_gb()
            if total_ram_gb is not None and total_ram_gb <= LOW_RAM_THRESHOLD_GB:
                self._log(
                    f"Low-RAM host detected ({total_ram_gb:.1f} GB); capping initial fit window "
                    f"to {LOW_RAM_INITIAL_FIT_MAX_HOURS:.0f}h (from {effective_hours:.0f}h) "
                    "to avoid OOM before first model save."
                )
                effective_hours = LOW_RAM_INITIAL_FIT_MAX_HOURS

        end = now or dt.datetime.now(dt.timezone.utc)
        start = end - dt.timedelta(hours=effective_hours)
        prefetched_history: dict[str, Any] = {}
        prefetched_full_window = False

        tot_arg = cfg.total_sensor.strip()
        ph_arg = cfg.phase_sensors.strip()
        manual_circuits = dict(cfg.circuit_sensors) if isinstance(cfg.circuit_sensors, dict) else None
        has_manual_circuits = bool(manual_circuits)
        energy_hints = self.ha.get_energy_hints() or {}
        solar_battery_excl = {
            str(e)
            for e in (
                *(energy_hints.get("solar_power") or ()),
                *(energy_hints.get("battery_power") or ()),
            )
            if e
        }

        if has_manual_circuits:
            # Explicit manual per-circuit or hybrid configuration (with per-circuit parent phases)
            manual_phases = (
                []
                if ph_arg.lower() in ("auto", "none", "")
                else [x.strip() for x in ph_arg.split(",") if x.strip()]
            )
            meter_topology = compile_manual_topology(tot_arg, manual_phases, manual_circuits or {})
            total_sensor = meter_topology["total_sensor"]
            phase_sensors = meter_topology["phase_sensors"]
        elif tot_arg.lower() == "auto" or ph_arg.lower() == "auto":
            candidate_power_ids = discover_metered_power_sensors(
                states, "", [], platform_map=platform_map
            )
            topo_start = max(start, end - dt.timedelta(hours=TOPOLOGY_PREFETCH_HOURS))
            prefetched_full_window = topo_start <= start
            if candidate_power_ids:
                probe_dev_ids = (
                    select_topology_probe_devices(states, entity_category_map)
                    if len(candidate_power_ids) >= 2
                    else []
                )
                fetch_topo_ids = list(dict.fromkeys(candidate_power_ids + probe_dev_ids))
                topo_hours = (end - topo_start).total_seconds() / 3600.0
                self._log(
                    f"Fetching {topo_hours:.0f}h of history for {len(candidate_power_ids)} candidate "
                    "power sensor(s) to verify meter topology..."
                )
                prefetched_history = self.ha.get_history(fetch_topo_ids, topo_start, end)
            topo = discover_power_meter_topology(
                states,
                history_by_entity=prefetched_history,
                device_map=device_map,
                platform_map=platform_map,
                exclude_generation=solar_battery_excl or None,
            )
            total_sensor = topo["total_sensor"] if tot_arg.lower() == "auto" else tot_arg
            if ph_arg.lower() == "auto":
                phase_sensors = topo["phase_sensors"]
            elif ph_arg.lower() in ("none", ""):
                phase_sensors = []
            else:
                phase_sensors = [x.strip() for x in ph_arg.split(",") if x.strip()]
            meter_topology: dict[str, Any] = {
                "topology": (
                    topo["topology"]
                    if ph_arg.lower() == "auto"
                    else ("single" if not phase_sensors else f"{len(phase_sensors)}-channel")
                ),
                "total_sensor": total_sensor,
                "phase_sensors": phase_sensors,
                "description": (
                    topo["description"]
                    if (tot_arg.lower() == "auto" and ph_arg.lower() == "auto")
                    else "Explicit override"
                ),
            }
            if "verification" in topo and tot_arg.lower() == "auto" and ph_arg.lower() == "auto":
                meter_topology["verification"] = topo["verification"]
            if ph_arg.lower() == "auto":
                orig_tot = str(topo.get("total_sensor") or "")
                for extra_k in ("parent_phase_sensors", "virtual_phase_residuals", "monitored_circuits"):
                    if extra_k in topo:
                        val = topo[extra_k]
                        if extra_k == "virtual_phase_residuals" and isinstance(val, dict) and tot_arg.lower() != "auto":
                            rewritten: dict[str, Any] = {}
                            for vk, rec in val.items():
                                if isinstance(rec, dict):
                                    rec_copy = dict(rec)
                                    if str(rec_copy.get("parent") or "") == orig_tot:
                                        rec_copy["parent"] = total_sensor
                                    rewritten[vk] = rec_copy
                            val = rewritten
                        meter_topology[extra_k] = val
        else:
            total_sensor = tot_arg
            phase_sensors = (
                []
                if ph_arg.lower() in ("none", "")
                else [x.strip() for x in ph_arg.split(",") if x.strip()]
            )
            n_ch = len(phase_sensors)
            t_label = "single" if n_ch == 0 else ("2-phase" if n_ch == 2 else ("3-phase" if n_ch == 3 else "per-circuit"))
            meter_topology = {
                "topology": t_label,
                "total_sensor": total_sensor,
                "phase_sensors": phase_sensors,
                "description": f"Configured {t_label} ({n_ch or 1} channel{'s' if (n_ch or 1) != 1 else ''})",
            }

        dep_vars = phase_sensors if phase_sensors else [total_sensor]
        self._log(f"Detected meter topology: {meter_topology['topology']} — {meter_topology['description']}")
        self._log(f"  Total/alignment sensor: {total_sensor}")
        self._log(f"  Dependent variables ({len(dep_vars)}): {', '.join(dep_vars)}")

        parent_phase_sensors = list(meter_topology.get("parent_phase_sensors") or [])
        virtual_phase_residuals = dict(meter_topology.get("virtual_phase_residuals") or {})
        monitored_circuits = list(meter_topology.get("monitored_circuits") or [])

        ms_arg = cfg.metered_sensors.strip()
        if ms_arg.lower() == "auto":
            metered_sensors = discover_metered_power_sensors(
                states,
                total_sensor,
                phase_sensors + parent_phase_sensors,
                exclude_sensors=solar_battery_excl or None,
                device_map=device_map,
                platform_map=platform_map,
            )
        elif ms_arg.lower() in ("none", ""):
            metered_sensors = []
        else:
            metered_sensors = [x.strip() for x in ms_arg.split(",") if x.strip() and x.strip() in states_by_id]
        device_ids = discover_entity_ids(
            states,
            domains=domains,
            areas_filter=areas_filter,
            area_map=area_map,
            entity_category_map=entity_category_map,
        )
        self._log(
            f"Tracking {len(device_ids)} controllable devices and {len(metered_sensors)} discovered metered "
            f"power sensors across {effective_hours:.1f}h of history."
        )
        if metered_sensors:
            self._log(f"Metered power sensors: {', '.join(metered_sensors)}")

        recipe_parents = [
            str(r.get("parent") or "")
            for r in virtual_phase_residuals.values()
            if isinstance(r, dict) and r.get("parent") and not str(r.get("parent")).startswith("virtual:")
        ]
        dark_trigger_ids = [
            str(tid)
            for dl in (cfg.dark_loads or [])
            if isinstance(dl, dict)
            for tid in (dl.get("start_triggers") or [])
            if "." in str(tid)
        ]
        all_ids = list(dict.fromkeys([total_sensor] + phase_sensors + parent_phase_sensors + recipe_parents + metered_sensors + device_ids + dark_trigger_ids))
        all_id_set = set(all_ids)
        if prefetched_full_window:
            # Reuse only the sensors we actually need; drop unused candidate power sensors.
            history_by_entity = {
                eid: rows for eid, rows in prefetched_history.items() if eid in all_id_set
            }
        else:
            # Topology prefetch used a shorter window (48h); discard it before fetching the full window.
            history_by_entity = {}
        prefetched_history.clear()

        remaining_ids = [
            eid for eid in all_ids
            if eid not in history_by_entity and not eid.startswith("virtual:")
        ]
        if remaining_ids:
            history_by_entity.update(
                self.ha.get_history(remaining_ids, start, end, progress_cb=progress_cb)
            )

        if total_sensor.startswith("virtual:") and total_sensor not in history_by_entity:
            v_channels = resolve_virtual_total_channels(
                phase_sensors, parent_phase_sensors, virtual_phase_residuals
            )
            history_by_entity[total_sensor] = synthesize_virtual_total_series(
                history_by_entity, v_channels
            )

        momentary_triggers: list[dict[str, Any]] = []
        blackout_windows: list[tuple[float, float]] = []
        if not cfg.no_auto_blackout:
            trigger_candidates = list(dict.fromkeys(device_ids + dark_trigger_ids))
            momentary_triggers, blackout_windows = detect_momentary_power_triggers(
                history_by_entity, trigger_candidates, total_sensor,
                blackout_seconds=cfg.blackout_seconds,
            )
            if momentary_triggers:
                self._log("Auto-detected momentary high-power triggers (blacked out during training):")
                for mt in momentary_triggers:
                    self._log(
                        f"  - {mt['entity_id']}: {mt['pulses']} pulse(s), "
                        f"median jump +{mt['median_power_jump_w']:.0f} W "
                        f"(blackout {mt['blackout_seconds']:.0f}s)"
                    )

        if ms_arg.lower() == "auto" and metered_sensors:
            metered_sensors, dropped_ms = filter_metered_consumers_from_history(
                metered_sensors, history_by_entity, states_by_id, total_sensor
            )
            for d_eid, d_reason in dropped_ms:
                self._log(f"Excluding metered sensor {d_eid}: {d_reason}")

        model_warnings: list[str] = []

        # #5: Guard against a newly created phase/circuit sensor truncating the whole
        # training window. If keeping a channel would drop >70% of total_sensor's
        # events, drop that channel; if it trims >=25%, keep it and warn.
        if not total_sensor.startswith("virtual:") and (phase_sensors or parent_phase_sensors):
            tot_pts_chk = _extract_watts_series(history_by_entity.get(total_sensor, []))
            if len(tot_pts_chk) >= 20:
                tot_n = len(tot_pts_chk)
                dropped_short: set[str] = set()
                check_channels = list(dict.fromkeys(
                    [p for p in phase_sensors if not p.startswith("virtual:")]
                    + [p for p in parent_phase_sensors if not p.startswith("virtual:")]
                ))
                for ps in check_channels:
                    ps_pts = _extract_watts_series(history_by_entity.get(ps, []))
                    if not ps_pts:
                        loss_frac = 1.0
                    else:
                        ps_t0 = ps_pts[0][0]
                        kept_n = sum(1 for t_ev, _ in tot_pts_chk if t_ev >= ps_t0)
                        loss_frac = 1.0 - (kept_n / tot_n)
                    if loss_frac > 0.70:
                        dropped_short.add(ps)
                        msg = (
                            f"Skipped {ps} because its history starts late and would drop "
                            f"{loss_frac * 100:.0f}% of training events."
                        )
                        model_warnings.append(msg)
                        self._log(f"Warning: {msg}")
                    elif loss_frac >= 0.25:
                        msg = (
                            f"{ps} has shorter history than {total_sensor} "
                            f"(trimmed {loss_frac * 100:.0f}% of training events)."
                        )
                        model_warnings.append(msg)
                        self._log(f"Warning: {msg}")

                if dropped_short:
                    phase_sensors = [p for p in phase_sensors if p not in dropped_short]
                    monitored_circuits = [c for c in monitored_circuits if c not in dropped_short]
                    parent_phase_sensors = [p for p in parent_phase_sensors if p not in dropped_short]
                    cleaned_vpr: dict[str, Any] = {}
                    restored_parents: dict[str, str] = {}
                    for v_key, recipe in virtual_phase_residuals.items():
                        parent = str(recipe.get("parent") or "")
                        if parent in dropped_short:
                            continue
                        sub = {
                            k: w for k, w in (recipe.get("subtract") or {}).items()
                            if k not in dropped_short
                        }
                        if sub:
                            cleaned_vpr[v_key] = {"parent": parent, "subtract": sub}
                        elif parent and parent != total_sensor:
                            # All sub-circuits on this phase were pruned -> restore raw parent phase
                            restored_parents[v_key] = parent
                    virtual_phase_residuals = cleaned_vpr
                    rebuilt_phases: list[str] = []
                    for p in phase_sensors:
                        if not p.startswith("virtual:"):
                            rebuilt_phases.append(p)
                        elif p in virtual_phase_residuals:
                            rebuilt_phases.append(p)
                        elif p in restored_parents:
                            rebuilt_phases.append(restored_parents[p])
                    phase_sensors = list(dict.fromkeys(rebuilt_phases))
                    real_left = [p for p in phase_sensors if not p.startswith("virtual:")]
                    meter_topology = dict(meter_topology)
                    if not real_left:
                        phase_sensors = []
                        virtual_phase_residuals = {}
                        parent_phase_sensors = []
                        monitored_circuits = []
                        meter_topology["topology"] = "single"
                        meter_topology["phase_sensors"] = []
                        meter_topology.pop("parent_phase_sensors", None)
                        meter_topology.pop("monitored_circuits", None)
                        meter_topology.pop("virtual_phase_residuals", None)
                    else:
                        meter_topology["phase_sensors"] = list(phase_sensors)
                        if parent_phase_sensors:
                            meter_topology["parent_phase_sensors"] = list(parent_phase_sensors)
                        else:
                            meter_topology.pop("parent_phase_sensors", None)
                        if monitored_circuits:
                            meter_topology["monitored_circuits"] = list(monitored_circuits)
                        else:
                            meter_topology.pop("monitored_circuits", None)
                        if virtual_phase_residuals:
                            meter_topology["virtual_phase_residuals"] = dict(virtual_phase_residuals)
                        else:
                            meter_topology.pop("virtual_phase_residuals", None)

        self._log("Aligning meter events and excluding transients...")
        ts, X, y_phases, y_total, dstats, metered_power = build_event_dataset(
            history_by_entity, device_ids, total_sensor, phase_sensors,
            guard_seconds=cfg.guard_seconds,
            metered_sensors=metered_sensors,
            blackout_windows=blackout_windows,
            virtual_phase_residuals=virtual_phase_residuals,
        )
        # Release raw/compacted history before building feature & regression matrices.
        history_by_entity.clear()
        history_span = summarize_history_span(ts, effective_hours)

        # Check Home Assistant recorder retention & entity_filter exclusions
        for msg in check_recorder_config_warnings(
            self.ha.get_recorder_info(), total_sensor, phase_sensors, device_ids
        ):
            model_warnings.append(msg)
            self._log(f"Warning: {msg}")

        # #6: Warn when total_sensor goes negative (net grid export with PV/battery)
        # or when configured phase/circuit sensors do not add up to total_sensor.
        meter_topo_warned = False
        for msg in check_net_solar_meter_warnings(total_sensor, y_total):
            model_warnings.append(msg)
            meter_topo_warned = True
            self._log(f"Warning: {msg}")
        for msg in check_phase_sum_warnings(total_sensor, phase_sensors, y_total, y_phases):
            model_warnings.append(msg)
            meter_topo_warned = True
            self._log(f"Warning: {msg}")
        self._log(f"Dataset stats: {json.dumps(dstats)}")
        span_warn = format_history_span_warning(history_span)
        if span_warn:
            self._log(span_warn)
        actual_hours = float(history_span.get("actual_hours") or 0.0)
        if effective_hours >= 48.0 and actual_hours < 48.0:
            if actual_hours < 24.0:
                short_msg = (
                    f"Only {actual_hours:.1f} h of meter history is available so far. "
                    "Accuracy will improve automatically over the next few days as more on/off events accumulate."
                )
            else:
                short_msg = (
                    f"Only {actual_hours:.0f} h ({actual_hours / 24.0:.1f} days) of meter history is available so far. "
                    "Allow a few more days of history for rarely used devices to settle."
                )
            model_warnings.append(short_msg)

        X_feat, groups, unobserved = build_features(
            X, device_ids, area_map, mode=cfg.mode, colinearity_threshold=cfg.colinearity,
            timestamps=ts, cluster_on="delta" if cfg.regression == "delta" else "level",
            linked_groups=linked_groups,
            ha_groups=ha_groups,
            dimmable_ids=dimmable_ids,
            dimmer_gamma=cfg.dimmer_gamma,
        )
        rec_dim = sum(bool(g.brightness_members) and not g.unrecorded_brightness for g in groups)
        unrec_dim = sum(g.unrecorded_brightness for g in groups)
        self._log(
            f"Active features: {len(groups)} (colinear groups: {sum(g.is_colinear_group for g in groups)}, "
            f"dimmable: {rec_dim + unrec_dim} [{rec_dim} recorded, {unrec_dim} unrecorded], "
            f"unobserved constant devices: {len(unobserved)})"
        )

        ai_priors: dict[str, dict[str, Any]] = {}
        if cfg.use_ai_task:
            ai_entity = cfg.ai_task_entity or discover_ai_task_entity(states)
            if ai_entity:
                self._log(f"Requesting power priors from HA ai_task entity: {ai_entity}...")
                ents = [
                    (
                        eid,
                        str(((states_by_id.get(eid) or {}).get("attributes") or {}).get("friendly_name") or eid),
                        area_map.get(eid, "Unassigned"),
                    )
                    for eid in device_ids
                ]
                ai_priors = self.ha.get_ai_task_priors(ents, ai_entity)
                self._log(
                    f"Received {len(ai_priors)} ai_task priors (falling back to local heuristic for others)."
                )
            else:
                self._log("No available ai_task.* entity found; using local heuristic priors.")
        priors_map = build_priors_map(device_ids, states_by_id, area_map, ai_priors=ai_priors)
        attach_group_priors(groups, priors_map)

        # If the user clamped specific devices/groups to fixed wattages, subtract
        # their known power series as virtual metered inputs before fitting the
        # remaining free loads so their known draw sharpens the rest of the model.
        overrides_map = {
            str(k): float(v)
            for k, v in (cfg.device_overrides or {}).items()
            if v is not None and float(v) >= 0.0
        }
        clamped_entries: list[tuple[Any, float, str]] = []
        free_indices: list[int] = []
        free_groups: list[Any] = []
        fit_metered_power = dict(metered_power)

        if overrides_map and len(groups) > 0:
            for gi, g in enumerate(groups):
                members = list(g.members or [])
                ov_val: float | None = None
                if g.name in overrides_map:
                    ov_val = overrides_map[g.name]
                elif len(members) == 1 and members[0] in overrides_map:
                    ov_val = overrides_map[members[0]]
                if ov_val is not None:
                    ckey = f"__clamped__:{gi}"
                    clamped_entries.append((g, ov_val, ckey))
                    if ov_val > 0.0:
                        fit_metered_power[ckey] = ov_val * X_feat[:, gi]
                else:
                    free_indices.append(gi)
                    free_groups.append(g)
        else:
            free_indices = list(range(len(groups)))
            free_groups = list(groups)

        X_fit = X_feat[:, free_indices] if free_indices else X_feat[:, :0]

        fit = fit_nnls_model(
            X_fit, free_groups, y_phases, y_total, phase_sensors,
            ridge=cfg.ridge, test_fraction=cfg.test_fraction,
            metered_power=fit_metered_power,
            min_metered_std=cfg.min_metered_std,
            regression=cfg.regression,
            timestamps=ts,
            min_multiphase_watts=cfg.min_multiphase_watts,
            half_life_hours=cfg.half_life_hours,
            dimmer_upper_sigma=cfg.dimmer_upper_sigma,
            dark_loads=cfg.dark_loads,
            virtual_phase_residuals=virtual_phase_residuals,
        )

        # Restore clamped groups with their pinned wattage & routed phase split,
        # and remove temporary virtual __clamped__:* entries from fit metadata.
        if clamped_entries:
            mpw = fit.get("metered_phase_splits") or {}
            train_mpw = fit.get("train_metered_phase_splits") or {}
            skipped_low = fit.get("skipped_low_var_metered")
            for g, ov_val, ckey in clamped_entries:
                mw = mpw.pop(ckey, {})
                train_mpw.pop(ckey, None)
                if isinstance(skipped_low, list) and ckey in skipped_low:
                    skipped_low.remove(ckey)
                g.watts_total = round(ov_val, 2)
                if phase_sensors and ov_val > 0.0:
                    w_sum = sum(max(0.0, float(mw.get(ps, 0.0))) for ps in phase_sensors)
                    if w_sum > 1e-6:
                        g.watts_by_phase = {
                            ps: round(ov_val * max(0.0, float(mw.get(ps, 0.0))) / w_sum, 2)
                            for ps in phase_sensors
                        }
                    else:
                        g.watts_by_phase = {
                            ps: round(ov_val / len(phase_sensors), 2) for ps in phase_sensors
                        }
                    g.dominant_phases = [
                        ps for ps, wv in sorted(g.watts_by_phase.items(), key=lambda kv: -kv[1]) if wv >= 1.0
                    ]
                else:
                    g.watts_by_phase = {ps: 0.0 for ps in phase_sensors}
                    g.dominant_phases = []
            groups = free_groups + [g for g, _, _ in clamped_entries]

        # Incremental Kalman warm-start: blend newly observed loads with prior model
        # by inverse variance and carry forward 0-transition devices still in HA.
        if not cfg.fresh_start and isinstance(prev_model, dict):
            clamped_key_set = set(overrides_map.keys())
            groups, unobserved = apply_incremental_warm_start(
                groups,
                unobserved,
                prev_model,
                states_by_id,
                phase_sensors,
                clamped_keys=clamped_key_set,
            )

        uncertain_devices = extract_uncertain_devices(groups, states_by_id)

        # Low held-out R² guidance (skip when a more specific phase-sum or net-solar warning already explains it)
        tot_test = (
            (fit.get("total_metrics_sum_of_phases") or {}).get("test")
            or (fit.get("total_metrics_direct") or {}).get("test")
            or {}
        )
        test_n = int(fit.get("test_samples") or 0)
        test_r2 = tot_test.get("r2")
        test_mae = tot_test.get("mae_w")
        if (
            not meter_topo_warned
            and test_n >= 20
            and test_r2 is not None
            and float(test_r2) < 0.30
        ):
            r2_val = float(test_r2)
            mae_val = float(test_mae or 0.0)
            if actual_hours < 168.0:
                low_r2_msg = (
                    f"Low model fit (R² = {r2_val:.2f}, ±{mae_val:.0f} W). "
                    "Verify your meter selection in Configure, wait for more history to accumulate, "
                    "or add large unmonitored loads (e.g., HVAC, EV charger, oven) under Unmetered Appliances."
                )
            else:
                low_r2_msg = (
                    f"Low model fit (R² = {r2_val:.2f}, ±{mae_val:.0f} W). "
                    "Verify your meter selection in Configure or add large unmonitored loads "
                    "(e.g., HVAC, EV charger, oven, water heater) under Unmetered Appliances."
                )
            model_warnings.append(low_r2_msg)
            self._log(f"Warning: {low_r2_msg}")

        model_warnings = list(dict.fromkeys(model_warnings))

        metered_consumers = build_metered_consumers_summary(
            metered_sensors, metered_power, states_by_id, area_map, fit,
        )

        model = {
            "updated_at": end.isoformat(),
            "total_sensor": total_sensor,
            "phase_sensors": phase_sensors,
            "parent_phase_sensors": parent_phase_sensors,
            "monitored_circuits": monitored_circuits,
            "circuit_areas": {c: area_map.get(c, "Unassigned") for c in monitored_circuits},
            "virtual_phase_residuals": virtual_phase_residuals,
            "meter_topology": meter_topology,
            "metered_sensors": metered_sensors,
            "hours": cfg.hours,
            "history_span": history_span,
            "guard_seconds": cfg.guard_seconds,
            "mode": cfg.mode,
            "regression": fit["regression"],
            "colinearity_threshold": cfg.colinearity,
            "ridge": cfg.ridge,
            "dimmer_upper_sigma": cfg.dimmer_upper_sigma,
            "dimmer_gamma": cfg.dimmer_gamma,
            "dataset_stats": dstats,
            "fit": fit,
            "baseline_total": fit["baseline_total"],
            "baseline_by_phase": fit["baseline_by_phase"],
            "metered_consumers": metered_consumers,
            "momentary_triggers": momentary_triggers,
            "member_areas": {eid: area_map.get(eid, "Unassigned") for eid in device_ids},
            "features": [asdict(g) for g in sorted(groups, key=lambda x: -x.watts_total)],
            "unobserved_devices": unobserved,
            "uncertain_devices": uncertain_devices,
            "warnings": model_warnings,
        }
        self.store.save(model)
        return model

    def _require_model(self, model: dict[str, Any] | None) -> dict[str, Any]:
        if model is not None:
            return model
        loaded = self.store.load()
        if loaded is None:
            raise FileNotFoundError("No saved wattology model found in store.")
        return loaded

    def estimate_current_rooms(
        self,
        model: dict[str, Any] | None = None,
        states: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Compute live room-by-room power estimates from the saved model and current HA states."""
        m = self._require_model(model)
        st_list = states if states is not None else self.ha.get_states()
        states_by_id = {s.get("entity_id", ""): s for s in st_list}
        return estimate_current_room_power(m, states_by_id)

    def sync_sensors(
        self,
        model: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict[str, list[str]]:
        """Sync/refresh derived power sensors in Home Assistant using the saved model."""
        m = self._require_model(model)
        return self.ha.sync_sensors(m, dry_run=dry_run)

    def remove_sensors(
        self,
        model: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict[str, list[str]]:
        """Delete derived Template helper sensors from Home Assistant."""
        m = model if model is not None else self.store.load()
        return self.ha.remove_sensors(model=m, dry_run=dry_run)

    def suggest_toggles(self, model: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Rank active-learning toggles from the saved model."""
        m = self._require_model(model)
        return suggest_active_learning_toggles(m)

    def run_audit(
        self,
        model: dict[str, Any] | None = None,
        *,
        hours: float | None = None,
        kwh_rate: float | None = None,
        rate_source: str | None = None,
        energy_prefs: dict[str, Any] | None = None,
        use_ai: bool = False,
        ai_task_entity: str = "",
        now: dt.datetime | None = None,
        progress_cb: Callable[[int, int, bool], None] | None = None,
    ) -> dict[str, Any]:
        """Run a deterministic energy audit (plus optional HA `ai_task` coaching) on the saved model."""
        m = self._require_model(model)
        ha_config = self.ha.get_config()
        end = now or dt.datetime.now(dt.timezone.utc)
        lookback_h = float(hours if hours is not None else (m.get("hours") or 168.0))
        start = end - dt.timedelta(hours=lookback_h)

        # Collect only the entities needed for the audit (total meter + active feature members + metered consumers)
        ent_ids: list[str] = []
        tot_s = str(m.get("total_sensor") or "")
        if tot_s and not tot_s.startswith("virtual:"):
            ent_ids.append(tot_s)
        elif tot_s.startswith("virtual:"):
            ent_ids.extend(
                resolve_virtual_total_channels(
                    m.get("phase_sensors"),
                    m.get("parent_phase_sensors"),
                    m.get("virtual_phase_residuals"),
                )
            )
        for mc in m.get("metered_consumers") or []:
            eid = str(mc.get("entity_id") or "")
            if eid:
                ent_ids.append(eid)
        for feat in m.get("features") or []:
            if float(feat.get("watts_total") or 0.0) >= 1.0:
                members = list(feat.get("members") or [])
                if members:
                    ent_ids.append(members[0])
        ent_ids = list(dict.fromkeys(ent_ids))
        hist = self.ha.get_history(ent_ids, start, end, progress_cb=progress_cb) if ent_ids else {}

        states = self.ha.get_states()
        states_by_id = {str(s.get("entity_id") or ""): s for s in states}
        audit = build_energy_audit(
            m,
            hist,
            ha_config=ha_config,
            states_by_id=states_by_id,
            energy_prefs=energy_prefs,
            kwh_rate=kwh_rate,
            rate_source=rate_source,
            now=end,
        )
        if use_ai:
            ai_ent = ai_task_entity or discover_ai_task_entity(states)
            if ai_ent:
                self._log(f"Requesting AI energy-saving recommendations from {ai_ent}...")
                prompt = build_ai_audit_prompt(audit)
                advice = self.ha.run_ai_energy_audit(prompt, ai_ent)
                audit["ai_task_entity"] = ai_ent
                audit["ai_advice"] = advice
            else:
                self._log("No available ai_task.* entity found; skipping AI energy coach.")
        return audit

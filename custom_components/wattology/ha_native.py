"""Home Assistant native `HAInterface` and `.storage` adapters.

Captures thread-safe snapshots of `hass.states`, `entity_registry`,
`device_registry`, `area_registry`, and `hass.config` on the event loop so
`PowerEstimator.fit()` can run safely inside `hass.async_add_executor_job()`
using `recorder.history.get_significant_states()` with zero HTTP/token overhead.
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import Any, Callable

from .const import STORAGE_KEY_PREFIX, STORAGE_VERSION
from .core.backends import HAInterface, ModelStore

_LOGGER = logging.getLogger(__name__)


def state_obj_to_dict(st: Any) -> dict[str, Any]:
    """Convert a Home Assistant `State` object (or dict) into a plain dict."""
    if isinstance(st, dict):
        return st
    last_changed = getattr(st, "last_changed", None)
    if isinstance(last_changed, dt.datetime):
        lc_str = last_changed.isoformat()
    else:
        lc_str = str(last_changed or "")
    attrs = getattr(st, "attributes", None)
    return {
        "entity_id": str(getattr(st, "entity_id", "")),
        "state": str(getattr(st, "state", "")),
        "last_changed": lc_str,
        "attributes": dict(attrs) if attrs is not None else {},
    }


def snapshot_ha_context(hass: Any) -> dict[str, Any]:
    """Capture a thread-safe snapshot of states, area_map, device_map, and config on the event loop."""
    states = [state_obj_to_dict(s) for s in hass.states.async_all()]

    area_map: dict[str, str] = {}
    device_map: dict[str, str] = {}
    try:
        from homeassistant.helpers import area_registry as ar
        from homeassistant.helpers import device_registry as dr
        from homeassistant.helpers import entity_registry as er

        ent_reg = er.async_get(hass)
        dev_reg = dr.async_get(hass)
        area_reg = ar.async_get(hass)

        for entry in ent_reg.entities.values():
            eid = entry.entity_id
            if entry.device_id:
                device_map[eid] = str(entry.device_id)
            area_id = entry.area_id
            if not area_id and entry.device_id:
                dev = dev_reg.async_get(entry.device_id)
                if dev and dev.area_id:
                    area_id = dev.area_id
            if area_id:
                area = area_reg.async_get_area(area_id)
                if area and area.name:
                    area_map[eid] = str(area.name)
    except Exception as exc:
        _LOGGER.debug("Registry snapshot fallback (non-fatal): %s", exc)

    cfg = getattr(hass, "config", None)
    ha_config: dict[str, Any] = {}
    if cfg is not None:
        units = getattr(cfg, "units", None)
        temp_unit = getattr(units, "temperature_unit", "") if units is not None else ""
        ha_config = {
            "time_zone": getattr(cfg, "time_zone", "UTC"),
            "country": getattr(cfg, "country", ""),
            "currency": getattr(cfg, "currency", ""),
            "latitude": getattr(cfg, "latitude", None),
            "longitude": getattr(cfg, "longitude", None),
            "unit_system": {"temperature": str(temp_unit)} if temp_unit else {},
        }

    return {
        "states": states,
        "area_map": area_map,
        "device_map": device_map,
        "ha_config": ha_config,
    }


class NativeHAInterface(HAInterface):
    """Executor-safe `HAInterface` backed by HA's in-memory snapshot + recorder DB."""

    def __init__(
        self,
        hass: Any,
        snapshot: dict[str, Any],
        history_fn: Callable[..., dict[str, list[Any]]] | None = None,
    ):
        self.hass = hass
        self._snapshot = snapshot
        self._history_fn = history_fn

    def get_states(self) -> list[dict[str, Any]]:
        return list(self._snapshot.get("states") or [])

    def get_area_map(self) -> dict[str, str]:
        return dict(self._snapshot.get("area_map") or {})

    def get_device_map(self) -> dict[str, str]:
        return dict(self._snapshot.get("device_map") or {})

    def get_config(self) -> dict[str, Any]:
        return dict(self._snapshot.get("ha_config") or {})

    def get_history(
        self,
        entity_ids: list[str],
        start: dt.datetime,
        end: dt.datetime,
        progress_cb: Callable[[int, int, bool], None] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        if not entity_ids:
            return {}
        if self._history_fn is not None:
            raw = self._history_fn(self.hass, start, end, entity_ids)
        else:
            from homeassistant.components.recorder import history as rec_history

            raw = rec_history.get_significant_states(
                self.hass,
                start,
                end,
                entity_ids=entity_ids,
                include_start_time_state=True,
                significant_changes_only=False,
                minimal_response=False,
                no_attributes=False,
            )
        out: dict[str, list[dict[str, Any]]] = {}
        for eid, rows in (raw or {}).items():
            out[str(eid)] = [state_obj_to_dict(r) for r in rows]
        return out


class BufferedModelStore(ModelStore):
    """Sync `ModelStore` bridge used inside executor threads before async `.storage` save."""

    def __init__(self, initial: dict[str, Any] | None = None):
        self.model: dict[str, Any] | None = initial
        self.dirty: bool = False

    def load(self) -> dict[str, Any] | None:
        return self.model

    def save(self, model: dict[str, Any]) -> None:
        self.model = model
        self.dirty = True


def create_ha_store(hass: Any, entry_id: str) -> Any:
    """Create a Home Assistant `.storage` Store for this config entry."""
    from homeassistant.helpers.storage import Store

    return Store(hass, STORAGE_VERSION, f"{STORAGE_KEY_PREFIX}.{entry_id}")


def find_companion_energy_sensor(
    states: list[dict[str, Any]],
    total_power_sensor: str,
    device_map: dict[str, str],
) -> str | None:
    """Find a cumulative kWh energy sensor paired with `total_power_sensor` (same device_id or stem)."""
    if not total_power_sensor:
        return None
    target_dev = device_map.get(total_power_sensor, "")
    stem = total_power_sensor
    for suf in ("_power", "_watts", "_watt"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break

    same_dev_cands: list[str] = []
    stem_cands: list[str] = []
    for st in states:
        eid = str(st.get("entity_id") or "")
        if not eid.startswith("sensor."):
            continue
        attrs = st.get("attributes") or {}
        dc = str(attrs.get("device_class") or "").lower()
        uom = str(attrs.get("unit_of_measurement") or "").strip()
        if dc != "energy" and uom not in ("kWh", "Wh", "MWh"):
            continue
        # Skip per-phase/per-channel energy sensors when looking for the whole-house total
        low = eid.lower()
        if any(
            low.endswith(s) or f"{s}_" in low
            for s in ("_a", "_b", "_c", "_l1", "_l2", "_l3")
        ):
            continue
        if target_dev and device_map.get(eid, "") == target_dev:
            same_dev_cands.append(eid)
        elif eid == f"{stem}_energy" or eid.startswith(f"{stem}_energy"):
            stem_cands.append(eid)

    if same_dev_cands:
        same_dev_cands.sort(key=len)
        return same_dev_cands[0]
    if stem_cands:
        stem_cands.sort(key=len)
        return stem_cands[0]
    return None


def fetch_monthly_long_term_stats(
    hass: Any,
    statistic_ids: list[str],
    start: dt.datetime | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Query Home Assistant's recorder Long-Term Statistics by month (run inside executor)."""
    ids = [s for s in statistic_ids if s and not s.startswith("virtual:")]
    if not ids:
        return {}
    start_dt = start or dt.datetime(2018, 1, 1, tzinfo=dt.timezone.utc)
    from homeassistant.components.recorder import statistics as rec_stats

    res = rec_stats.statistics_during_period(
        hass,
        start_dt,
        None,
        statistic_ids=set(ids),
        period="month",
        units=None,
        types={"mean", "min", "max", "change"},
    )
    return {str(k): list(v) for k, v in (res or {}).items()}

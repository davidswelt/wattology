"""Home Assistant native `HAInterface` and `.storage` adapters.

Captures thread-safe snapshots of `hass.states`, `entity_registry`,
`device_registry`, `area_registry`, and `hass.config` on the event loop so
`PowerEstimator.fit()` can run safely inside `hass.async_add_executor_job()`
using `recorder.history.get_significant_states()` with zero HTTP/token overhead.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
from typing import Any, Callable

import numpy as np

from .const import STORAGE_KEY_PREFIX, STORAGE_VERSION
from .core.backends import HAInterface, ModelStore
from .core.model import CompactSeries, _POWER_UNIT_TO_W, _parse_ts
from .energy_dashboard import extract_energy_dashboard_hints, get_energy_prefs_sync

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
    clean_attrs: dict[str, Any] = {}
    if attrs is not None:
        for k, v in dict(attrs).items():
            if isinstance(v, (set, frozenset)):
                clean_attrs[k] = sorted((str(x) for x in v))
            elif isinstance(v, tuple):
                clean_attrs[k] = list(v)
            else:
                clean_attrs[k] = v
    return {
        "entity_id": str(getattr(st, "entity_id", "")),
        "state": str(getattr(st, "state", "")),
        "last_changed": lc_str,
        "attributes": clean_attrs,
    }


_RECORDER_CHECK_DOMAINS = frozenset({
    "light",
    "switch",
    "fan",
    "climate",
    "media_player",
    "humidifier",
    "water_heater",
    "vacuum",
})


def get_recorder_info_sync(
    hass: Any,
    states: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read in-memory Home Assistant recorder retention (`keep_days`) and `entity_filter` exclusions.

    Purely inspects in-memory attributes on the Recorder instance (no DB query, safe on event loop).
    Returns `{}` when the recorder component is unavailable (e.g., headless tests).
    """
    if hass is None:
        return {}
    rec = None
    try:
        from homeassistant.components.recorder import get_instance

        rec = get_instance(hass)
    except Exception:
        rec = None
    if rec is None:
        hdata = getattr(hass, "data", None)
        if isinstance(hdata, dict):
            rec = hdata.get("recorder_instance")
    if rec is None:
        return {}

    info: dict[str, Any] = {"available": True}
    raw_days = getattr(rec, "keep_days", None)
    if raw_days is not None:
        try:
            info["keep_days"] = int(raw_days)
        except (TypeError, ValueError):
            pass

    entity_filter = getattr(rec, "entity_filter", None)
    if callable(entity_filter):
        st_list = states
        if st_list is None and getattr(hass, "states", None) is not None:
            st_list = [state_obj_to_dict(s) for s in hass.states.async_all()]
        excluded: list[str] = []
        for st in st_list or ():
            eid = str(st.get("entity_id") or "")
            if "." not in eid:
                continue
            dom = eid.split(".", 1)[0]
            relevant = dom in _RECORDER_CHECK_DOMAINS
            if not relevant and dom == "sensor":
                attrs = st.get("attributes") or {}
                dc = str(attrs.get("device_class") or "").lower()
                unit = str(attrs.get("unit_of_measurement") or "").strip()
                relevant = dc == "power" or unit in _POWER_UNIT_TO_W
            if not relevant:
                continue
            try:
                if not entity_filter(eid):
                    excluded.append(eid)
            except Exception:
                continue
        info["excluded_entities"] = sorted(set(excluded))
    return info


def snapshot_ha_context(hass: Any) -> dict[str, Any]:
    """Capture a thread-safe snapshot of states, area_map, device_map, and config on the event loop."""
    states = [state_obj_to_dict(s) for s in hass.states.async_all()]

    area_map: dict[str, str] = {}
    device_map: dict[str, str] = {}
    entity_category_map: dict[str, str] = {}
    platform_map: dict[str, str] = {}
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
            plat = getattr(entry, "platform", None)
            if plat:
                plat_str = str(plat).strip().lower()
                if plat_str:
                    platform_map[eid] = plat_str
            ent_cat = getattr(entry, "entity_category", None)
            if ent_cat is not None:
                cat_str = str(getattr(ent_cat, "value", ent_cat)).strip().lower()
                if cat_str:
                    entity_category_map[eid] = cat_str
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
        "entity_category_map": entity_category_map,
        "platform_map": platform_map,
        "energy_hints": extract_energy_dashboard_hints(get_energy_prefs_sync(hass)),
        "recorder_info": get_recorder_info_sync(hass, states),
        "ha_config": ha_config,
    }


def _extract_row_ts(row: Any) -> float | None:
    """Extract Unix timestamp (float seconds) from a HA State object or dict."""
    if isinstance(row, dict):
        lu = row.get("last_updated") or row.get("last_changed")
        if isinstance(lu, (int, float)):
            return float(lu)
        return _parse_ts(str(lu or "")) if lu else None
    lu = getattr(row, "last_updated", None) or getattr(row, "last_changed", None)
    if isinstance(lu, dt.datetime):
        return lu.timestamp()
    if isinstance(lu, (int, float)):
        return float(lu)
    return _parse_ts(str(lu or "")) if lu else None


def _compact_sensor_rows(
    rows: list[Any],
    default_unit: str = "W",
    deadband_abs_w: float = 2.0,
    deadband_rel: float = 0.001,
    deadband_max_w: float = 3.0,
    heartbeat_seconds: float = 300.0,
) -> CompactSeries:
    """Convert raw power-sensor history rows directly into a thinned `(ts, watts)` CompactSeries.

    Drops sub-deadband quantization chatter (e.g. a wallbox oscillating 1 W <-> 2 W
    every few seconds) while capping the deadband at `deadband_max_w` (3 W) so small
    LED lights remain visible even under 4-10 kW HVAC/EV loads.
    """
    default_scale = _POWER_UNIT_TO_W.get(default_unit, 1.0)
    ts_out: list[float] = []
    val_out: list[float] = []
    last_ts: float | None = None
    last_val: float | None = None
    final_valid: tuple[float, float] | None = None

    for row in rows:
        raw_st = row.get("state") if isinstance(row, dict) else getattr(row, "state", None)
        if raw_st in (None, "", "unknown", "unavailable"):
            continue
        try:
            v = float(raw_st)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v):
            continue
        t = _extract_row_ts(row)
        if t is None:
            continue
        # Apply unit scale (read row unit only if present on dict/object)
        row_unit = ""
        if isinstance(row, dict):
            attrs = row.get("attributes")
            if isinstance(attrs, dict):
                row_unit = str(attrs.get("unit_of_measurement") or "").strip()
        else:
            attrs = getattr(row, "attributes", None)
            if attrs:
                row_unit = str(attrs.get("unit_of_measurement") or "").strip()
        scale = _POWER_UNIT_TO_W.get(row_unit, default_scale) if row_unit else default_scale
        w = v * scale
        final_valid = (t, w)

        if last_ts is None or last_val is None:
            ts_out.append(t)
            val_out.append(w)
            last_ts = t
            last_val = w
            continue

        thresh = min(deadband_max_w, max(deadband_abs_w, deadband_rel * abs(last_val)))
        if abs(w - last_val) >= thresh or (t - last_ts) >= heartbeat_seconds:
            ts_out.append(t)
            val_out.append(w)
            last_ts = t
            last_val = w

    if final_valid is not None and (not ts_out or ts_out[-1] != final_valid[0]):
        ts_out.append(final_valid[0])
        val_out.append(final_valid[1])

    if not ts_out:
        return CompactSeries(np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), unit="W")
    ts_arr = np.asarray(ts_out, dtype=np.float64)
    val_arr = np.asarray(val_out, dtype=np.float64)
    if len(ts_arr) > 1 and np.any(np.diff(ts_arr) < 0):
        order = np.argsort(ts_arr, kind="mergesort")
        ts_arr = ts_arr[order]
        val_arr = val_arr[order]
    return CompactSeries(ts_arr, val_arr, unit="W")


def _trim_control_row(
    row: Any,
    keep_brightness: bool,
    keep_hvac_action: bool = False,
) -> dict[str, Any]:
    """Convert a controllable-entity State/dict into a minimal dict.

    Retains `brightness` for `light.*` and `hvac_action` for `climate.*`.
    Prioritizes `last_updated` over `last_changed` so mid-session attribute changes
    (dimming a light or a thermostat cycling `idle` <-> `heating` while staying in
    `heat` mode) retain their actual event timestamp.
    """
    if isinstance(row, dict):
        ts_val = row.get("last_updated") or row.get("last_changed") or ""
        out: dict[str, Any] = {
            "state": str(row.get("state") or ""),
            "last_changed": str(ts_val),
        }
        attrs = row.get("attributes")
        if isinstance(attrs, dict):
            kept: dict[str, Any] = {}
            if keep_brightness and attrs.get("brightness") is not None:
                kept["brightness"] = attrs["brightness"]
            if keep_hvac_action and attrs.get("hvac_action") is not None:
                kept["hvac_action"] = str(attrs["hvac_action"])
            if kept:
                out["attributes"] = kept
        return out
    ts_obj = getattr(row, "last_updated", None) or getattr(row, "last_changed", None)
    ts_str = ts_obj.isoformat() if isinstance(ts_obj, dt.datetime) else str(ts_obj or "")
    out = {
        "state": str(getattr(row, "state", "")),
        "last_changed": ts_str,
    }
    attrs = getattr(row, "attributes", None)
    if attrs is not None:
        kept = {}
        if keep_brightness and attrs.get("brightness") is not None:
            kept["brightness"] = attrs["brightness"]
        if keep_hvac_action and attrs.get("hvac_action") is not None:
            kept["hvac_action"] = str(attrs["hvac_action"])
        if kept:
            out["attributes"] = kept
    return out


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
        self._unit_by_eid: dict[str, str] = {
            str(s.get("entity_id") or ""): str((s.get("attributes") or {}).get("unit_of_measurement") or "W").strip()
            for s in (snapshot.get("states") or [])
            if s.get("entity_id")
        }

    def get_states(self) -> list[dict[str, Any]]:
        return list(self._snapshot.get("states") or [])

    def get_area_map(self) -> dict[str, str]:
        return dict(self._snapshot.get("area_map") or {})

    def get_device_map(self) -> dict[str, str]:
        return dict(self._snapshot.get("device_map") or {})

    def get_entity_category_map(self) -> dict[str, str]:
        return dict(self._snapshot.get("entity_category_map") or {})

    def get_platform_map(self) -> dict[str, str]:
        return dict(self._snapshot.get("platform_map") or {})

    def get_energy_hints(self) -> dict[str, list[str]]:
        return dict(self._snapshot.get("energy_hints") or {})

    def get_recorder_info(self) -> dict[str, Any]:
        return dict(self._snapshot.get("recorder_info") or {})

    def get_config(self) -> dict[str, Any]:
        return dict(self._snapshot.get("ha_config") or {})

    def get_history(
        self,
        entity_ids: list[str],
        start: dt.datetime,
        end: dt.datetime,
        progress_cb: Callable[[int, int, bool], None] | None = None,
    ) -> dict[str, Any]:
        """Fetch recorder history with low peak RAM.

        Queries one entity at a time (releasing transient HA State objects between
        entities), passes `no_attributes=True, minimal_response=True` for all
        non-light entities, trims light attributes down to `brightness` only, and
        converts `sensor.*` power series straight into deadband-thinned float64
        `CompactSeries` arrays (~16 bytes/row).
        """
        if not entity_ids:
            return {}

        out: dict[str, Any] = {}
        total_n = len(entity_ids)

        if self._history_fn is not None:
            raw = self._history_fn(self.hass, start, end, entity_ids) or {}
            for eid, rows in raw.items():
                seid = str(eid)
                if seid.startswith("sensor."):
                    out[seid] = _compact_sensor_rows(rows, default_unit=self._unit_by_eid.get(seid, "W"))
                else:
                    out[seid] = [
                        _trim_control_row(
                            r,
                            keep_brightness=seid.startswith("light."),
                            keep_hvac_action=seid.startswith("climate."),
                        )
                        for r in rows
                    ]
            return out

        from homeassistant.components.recorder import history as rec_history

        for idx, eid in enumerate(entity_ids, 1):
            is_light = eid.startswith("light.")
            is_climate = eid.startswith("climate.")
            need_attrs = is_light or is_climate
            raw_one = rec_history.get_significant_states(
                self.hass,
                start,
                end,
                entity_ids=[eid],
                include_start_time_state=True,
                significant_changes_only=False,
                minimal_response=not need_attrs,
                no_attributes=not need_attrs,
            )
            rows = (raw_one or {}).get(eid) or []
            if eid.startswith("sensor."):
                out[eid] = _compact_sensor_rows(rows, default_unit=self._unit_by_eid.get(eid, "W"))
            else:
                out[eid] = [
                    _trim_control_row(
                        r,
                        keep_brightness=is_light,
                        keep_hvac_action=is_climate,
                    )
                    for r in rows
                ]
            # Drop transient State list immediately before querying the next entity
            del raw_one, rows
            if progress_cb is not None:
                progress_cb(idx, total_n, False)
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
        units={"power": "W", "energy": "kWh"},
        types={"mean", "min", "max", "change"},
    )
    return {str(k): list(v) for k, v in (res or {}).items()}

"""Core NNLS power disaggregation model: alignment, fitting, inference, and priors.

Pure Python stdlib + NumPy with zero Home Assistant network dependencies,
designed to drop cleanly into a Home Assistant DataUpdateCoordinator.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

GENERATED_POWER_SENSOR_SUFFIXES = (
    "_estimated_power",
    "estimated_total_power",
    "house_baseline_power",
    "unaccounted_power",
)

_POWER_UNIT_TO_W = {
    "W": 1.0,
    "w": 1.0,
    "kW": 1000.0,
    "kw": 1000.0,
    "mW": 0.001,
    "mw": 0.001,
}

DEFAULT_EXCLUDE_SUBSTRINGS = (
    "_autoplay",
    "_crossfade",
    "_remote_access",
    "_child_lock",
    "_disable_led",
    "_over_current_breaker",
    "_over_voltage_breaker",
    "_under_voltage_breaker",
    "_temperature_breaker",
    "_power_breaker",
    "_metering_only_mode",
    "_on_only_when_dark",
    "_baby_cry_detection",
    "_motion_detection",
    "_person_detection",
    "_tamper_detection",
    "_distance_tracking",
    "_enable_siren",
    "_led_trigger_indicator",
    "_freeze",
    "_nightlight",
    "_reverse",
    "_sync_receive",
    "_sync_send",
    "_audio_reactive",
    "_panel_sound",
    "_schedule",
    "_precision_mode",
    "_sleep_mode",
    "_slow_feeding",
    "_smart_feeding",
    "_water_level_indicator",
    "_ambient_light",
    "_display_light",
    "_scene_switch",
    "_cloud_",
    "contactor",
    "wall_display_backlight",
    "_uncalibrated",
    "ir_blaster",
    "a_c_remote",
    "security_cam",
    "camera_",
    "smart_plug_zigbee_router",
    "metering_smart_plug",
)

_MEDIA_PLAYER_ACTIVE_STATES = ("on", "playing", "paused", "buffering")

_NON_DIMMABLE_COLOR_MODES = frozenset({"onoff", "unknown", ""})

# Synthetic residual channel name for partial-panel per-circuit monitors
# (y_unmonitored = max(0, y_total - sum(monitored_circuits))).
VIRTUAL_UNMONITORED_CHANNEL = "virtual:unmonitored"

def _channel_short_label(entity_id: str) -> str:
    """Return a concise label for a phase or circuit power sensor.

    Preserves `"A"`, `"B"`, `"C"` for 3-phase clamp meters, while turning
    circuit-level sensors like `sensor.panel_kitchen_outlets_power` into
    `"panel_kitchen_outlets"` instead of `"POWER"`, and `"virtual:unmonitored"`
    into `"unmonitored"`.
    """
    if entity_id.startswith("virtual:"):
        return entity_id.split(":", 1)[1]
    raw = entity_id.split(".", 1)[-1]
    tail = raw.split("_")[-1].lower()
    if len(tail) <= 2 and (tail.isalpha() or tail in ("l1", "l2", "l3")):
        return tail.upper()
    for suffix in ("_power", "_watts", "_watt"):
        if raw.lower().endswith(suffix):
            raw = raw[: -len(suffix)]
            break
    return raw

def slugify_area(area: str) -> str:
    raw = str(area or "").strip()
    if not raw:
        return "unassigned"
    slug = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    if slug and (raw.isascii() or not slug.isdigit()):
        return slug
    # Preserve uniqueness for non-ASCII room names (e.g. "客厅", "卧室", "Кухня",
    # "客厅 1") so distinct areas never collide as "unassigned" or "1" in HA unique_ids.
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
    return f"area_{slug}_{digest}" if slug else f"area_{digest}"

def _safe_float(val: Any) -> float | None:
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None

def _safe_float_watts(row: dict[str, Any], default_unit: str = "W") -> float | None:
    v = _safe_float(row.get("state"))
    if v is None:
        return None
    attrs = row.get("attributes") or {}
    unit = str(attrs.get("unit_of_measurement") or default_unit).strip()
    factor = _POWER_UNIT_TO_W.get(unit, 1.0)
    return v * factor

def _extract_watts_arrays(
    rows: list[dict[str, Any]] | CompactSeries,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract sorted `(ts, watts)` float64 NumPy arrays without expanding CompactSeries."""
    if isinstance(rows, CompactSeries):
        if len(rows.ts) == 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        ts_arr = rows.ts
        vals_arr = rows.vals
        finite = np.isfinite(ts_arr) & np.isfinite(vals_arr)
        if not bool(np.all(finite)):
            ts_arr = ts_arr[finite]
            vals_arr = vals_arr[finite]
            if len(ts_arr) == 0:
                return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        if len(ts_arr) > 1 and bool(np.any(ts_arr[1:] < ts_arr[:-1])):
            order = np.argsort(ts_arr, kind="mergesort")
            ts_arr = ts_arr[order]
            vals_arr = vals_arr[order]
        scale = _POWER_UNIT_TO_W.get(str(rows.unit or "W").strip(), 1.0)
        if scale != 1.0:
            vals_arr = vals_arr * scale
        return ts_arr, vals_arr

    if not rows:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    default_unit = "W"
    for r in rows:
        u = (r.get("attributes") or {}).get("unit_of_measurement")
        if u:
            default_unit = str(u).strip()
            break
    ts_list: list[float] = []
    val_list: list[float] = []
    for r in rows:
        ts_str = r.get("last_updated") or r.get("last_changed")
        if not ts_str:
            continue
        val = _safe_float_watts(r, default_unit=default_unit)
        if val is None:
            continue
        t_val = _parse_ts(ts_str)
        if t_val is None:
            continue
        ts_list.append(t_val)
        val_list.append(float(val))
    if not ts_list:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    ts_arr = np.asarray(ts_list, dtype=np.float64)
    vals_arr = np.asarray(val_list, dtype=np.float64)
    if len(ts_arr) > 1 and bool(np.any(ts_arr[1:] < ts_arr[:-1])):
        order = np.argsort(ts_arr, kind="mergesort")
        ts_arr = ts_arr[order]
        vals_arr = vals_arr[order]
    return ts_arr, vals_arr


def _extract_watts_series(rows: list[dict[str, Any]] | CompactSeries) -> list[tuple[float, float]]:
    """Extract (timestamp, watts) preserving unit_of_measurement across minimal_response rows."""
    ts_arr, vals_arr = _extract_watts_arrays(rows)
    if len(ts_arr) == 0:
        return []
    return list(zip(ts_arr.tolist(), vals_arr.tolist()))

def _parse_ts(ts: str) -> float | None:
    try:
        parsed = dt.datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.timestamp()
    except (TypeError, ValueError):
        return None

_CLIMATE_ACTIVE_ACTIONS = frozenset({"heating", "cooling", "drying", "preheating", "defrosting", "fan"})
_CLIMATE_INACTIVE_STATES = frozenset({"off", "idle"})


def _state_to_feature(entity_id: str, row: dict[str, Any]) -> float | None:
    st = str(row.get("state", "")).lower()
    if st in ("unavailable", "unknown", ""):
        return None
    if entity_id.startswith("media_player."):
        return 1.0 if st in _MEDIA_PLAYER_ACTIVE_STATES else 0.0
    if entity_id.startswith("climate."):
        attrs = row.get("attributes") or {}
        hvac_action = str(attrs.get("hvac_action") or "").strip().lower()
        if hvac_action:
            return 1.0 if hvac_action in _CLIMATE_ACTIVE_ACTIONS else 0.0
        return 0.0 if st in _CLIMATE_INACTIVE_STATES else 1.0
    if st != "on":
        return 0.0
    attrs = row.get("attributes") or {}
    br = attrs.get("brightness")
    if entity_id.startswith("light.") and br is not None:
        try:
            return max(0.0, min(1.0, float(br) / 255.0))
        except (TypeError, ValueError):
            pass
    return 1.0

class CompactSeries:
    """Memory-compact `(ts, vals)` float64 NumPy series for high-frequency power sensors.

    Stores 16 bytes/row (~100x smaller than Python state dicts) while remaining
    transparently readable by `_extract_series()` and `RecordingHAInterface`.
    """

    __slots__ = ("ts", "vals", "unit")

    def __init__(self, ts: np.ndarray, vals: np.ndarray, unit: str = "W") -> None:
        self.ts = np.asarray(ts, dtype=np.float64)
        self.vals = np.asarray(vals, dtype=np.float64)
        self.unit = unit

    def __len__(self) -> int:
        return int(len(self.ts))

    def __bool__(self) -> bool:
        return len(self.ts) > 0


def resolve_virtual_total_channels(
    phase_sensors: list[str] | None,
    parent_phase_sensors: list[str] | None = None,
    virtual_phase_residuals: dict[str, Any] | None = None,
) -> list[str]:
    """Return the independent top-level physical channels that sum to whole-house power."""
    parents = [
        str(p) for p in (parent_phase_sensors or [])
        if p and not str(p).startswith("virtual:")
    ]
    if parents:
        return list(dict.fromkeys(parents))

    real_ph = [
        str(p) for p in (phase_sensors or [])
        if p and not str(p).startswith("virtual:")
    ]
    v_recipes = virtual_phase_residuals or {}
    recipe_parents: list[str] = []
    subtracted_children: set[str] = set()
    for recipe in v_recipes.values():
        if not isinstance(recipe, dict):
            continue
        p = str(recipe.get("parent") or "")
        if p and not p.startswith("virtual:"):
            recipe_parents.append(p)
        for c in (recipe.get("subtract") or {}).keys():
            subtracted_children.add(str(c))
    if recipe_parents:
        top_channels = recipe_parents + [p for p in real_ph if p not in subtracted_children]
        return list(dict.fromkeys(top_channels))
    return list(dict.fromkeys(real_ph))


def synthesize_virtual_total_series(
    history_by_entity: dict[str, Any],
    channel_ids: list[str],
    skew_tolerance_s: float = 0.5,
) -> CompactSeries:
    """Synthesize a whole-house `(ts, watts)` CompactSeries by ZOH-summing physical channels."""
    real_ids = [c for c in dict.fromkeys(channel_ids) if c and not str(c).startswith("virtual:")]
    if not real_ids:
        return CompactSeries(np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), unit="W")
    ch_arrs = {c: _extract_watts_arrays(history_by_entity.get(c, [])) for c in real_ids}
    if any(len(ch_arrs[c][0]) == 0 for c in real_ids):
        return CompactSeries(np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), unit="W")
    anchor_c = max(real_ids, key=lambda c: len(ch_arrs[c][0]))
    anchor_ts = ch_arrs[anchor_c][0]
    valid = np.ones(len(anchor_ts), dtype=bool)
    tot_vals = np.zeros(len(anchor_ts), dtype=np.float64)
    for c in real_ids:
        c_ts, c_vals = ch_arrs[c]
        idx = np.searchsorted(c_ts, anchor_ts + skew_tolerance_s, side="right") - 1
        has_v = idx >= 0
        valid &= has_v
        tot_vals[has_v] += c_vals[idx[has_v]]
    return CompactSeries(anchor_ts[valid], tot_vals[valid], unit="W")


def _extract_series(rows: list[dict[str, Any]] | CompactSeries, parser: Any) -> list[tuple[float, float]]:
    if isinstance(rows, CompactSeries):
        if len(rows.ts) == 0:
            return []
        return list(zip(rows.ts.tolist(), rows.vals.tolist()))
    pts: list[tuple[float, float]] = []
    for r in rows:
        ts_str = r.get("last_updated") or r.get("last_changed")
        if not ts_str:
            continue
        val = parser(r)
        if val is None:
            continue
        t_val = _parse_ts(ts_str)
        if t_val is None:
            continue
        pts.append((t_val, float(val)))
    pts.sort(key=lambda x: x[0])
    return pts

def detect_momentary_power_triggers(
    history_by_entity: dict[str, list[dict[str, Any]]],
    candidate_ids: list[str],
    total_sensor: str,
    max_pulse_s: float = 15.0,
    min_power_jump_w: float = 100.0,
    look_after_s: float = 30.0,
    blackout_seconds: float = 600.0,
) -> tuple[list[dict[str, Any]], list[tuple[float, float]]]:
    """Auto-detect momentary/pulse entities that trigger hidden high-power loads.

    Example: a Zigbee button/relay that turns on a coffee machine, kettle, or
    espresso heater and immediately resets to `off` — HA never records the real
    appliance staying `on`, so its power spike leaks onto nearby lights.

    An entity qualifies when:
      1. Its observed `on` durations are predominantly short (median <= max_pulse_s),
         OR it is a `button.*` entity with recorded press timestamps.
      2. After those pulses, whole-house total power jumps by a median of at least
         `min_power_jump_w` within `look_after_s`.

    Returns `(detected_triggers, merged_blackout_windows)`.
    """
    t_arr, p_arr = _extract_watts_arrays(history_by_entity.get(total_sensor, []))
    if len(t_arr) < 5:
        return [], []

    detected: list[dict[str, Any]] = []
    raw_windows: list[tuple[float, float]] = []

    for eid in candidate_ids:
        rows = history_by_entity.get(eid) or []
        if not rows:
            continue
        events: list[tuple[float, str]] = []
        for r in rows:
            ts_str = r.get("last_updated") or r.get("last_changed")
            if not ts_str:
                continue
            t_ev = _parse_ts(ts_str)
            if t_ev is None:
                continue
            events.append((t_ev, str(r.get("state", "")).lower()))
        events.sort(key=lambda x: x[0])

        pulse_times: list[float] = []
        if eid.startswith(("button.", "input_button.", "event.")):
            for ts, st in events:
                if st not in ("unavailable", "unknown", ""):
                    pulse_times.append(ts)
        else:
            on_durations: list[float] = []
            on_start: float | None = None
            for ts, st in events:
                if st == "on" and on_start is None:
                    on_start = ts
                elif st == "off" and on_start is not None:
                    on_durations.append(ts - on_start)
                    pulse_times.append(on_start)
                    on_start = None
            if not on_durations:
                continue
            # Only treat as momentary if median ON pulse is short
            if float(np.median(on_durations)) > max_pulse_s:
                continue

        if not pulse_times:
            continue

        jumps: list[float] = []
        for pt in pulse_times:
            pre_lo = int(np.searchsorted(t_arr, pt - 30.0, side="left"))
            pre_hi = int(np.searchsorted(t_arr, pt, side="left"))
            post_lo = pre_hi
            post_hi = int(np.searchsorted(t_arr, pt + look_after_s, side="right"))
            if pre_hi <= pre_lo or post_hi <= post_lo:
                continue
            pre_med = float(np.median(p_arr[pre_lo:pre_hi]))
            # Use 90th percentile post-pulse to catch heating elements that kick in after a brief delay
            post_hi_val = float(np.percentile(p_arr[post_lo:post_hi], 90))
            jumps.append(post_hi_val - pre_med)

        if not jumps:
            continue
        med_jump = float(np.median(jumps))
        if med_jump >= min_power_jump_w:
            detected.append({
                "entity_id": eid,
                "pulses": len(pulse_times),
                "evaluated_pulses": len(jumps),
                "median_power_jump_w": round(med_jump, 1),
                "blackout_seconds": blackout_seconds,
            })
            for pt in pulse_times:
                raw_windows.append((pt, pt + blackout_seconds))

    # Merge overlapping blackout windows
    raw_windows.sort()
    merged: list[tuple[float, float]] = []
    for s, e in raw_windows:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
    return detected, merged

def get_available_memory_bytes() -> int | None:
    """Return available RAM in bytes (Linux `/proc/meminfo` + cgroup v2 limit, or macOS sysconf)."""
    candidates: list[int] = []
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            avail_kb: int | None = None
            free_kb: int | None = None
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                    break
                if line.startswith("MemFree:"):
                    free_kb = int(line.split()[1])
            kb = avail_kb if avail_kb is not None else free_kb
            if kb is not None and kb > 0:
                candidates.append(kb * 1024)
    except Exception:
        pass

    try:
        cg_max = Path("/sys/fs/cgroup/memory.max")
        cg_cur = Path("/sys/fs/cgroup/memory.current")
        if cg_max.exists() and cg_cur.exists():
            raw_max = cg_max.read_text(encoding="utf-8").strip()
            if raw_max.isdigit():
                headroom = max(0, int(raw_max) - int(cg_cur.read_text(encoding="utf-8").strip()))
                if headroom > 0:
                    candidates.append(headroom)
    except Exception:
        pass

    if candidates:
        return min(candidates)

    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            return int(pages * page_sz * 0.25)
    except Exception:
        pass
    return None


def compute_max_dataset_rows(
    n_devices: int,
    n_channels: int,
    *,
    avail_bytes: int | None = None,
    ram_fraction: float = 0.15,
    min_budget_mb: float = 32.0,
    max_budget_mb: float = 256.0,
    min_rows: int = 5000,
) -> tuple[int, float]:
    """Compute a safe upper bound on aligned dataset rows from available RAM.

    Budgets at most `ram_fraction` (default 15%) of available RAM, clamped to
    `[32 MB, 256 MB]`, accounting for `float64` matrix + temporary copy overhead
    (~24 bytes per `(device + channel + 4)` column per row).
    Returns `(max_rows, budget_mb)`.
    """
    avail = avail_bytes if avail_bytes is not None else get_available_memory_bytes()
    if avail is None or avail <= 0:
        avail = 512 * 1024 * 1024
    min_b = int(min_budget_mb * 1024 * 1024)
    max_b = int(max_budget_mb * 1024 * 1024)
    budget = max(min_b, min(max_b, int(avail * ram_fraction)))
    cols = max(1, int(n_devices) + int(n_channels) + 4)
    bytes_per_row = cols * 24
    max_rows = max(min_rows, budget // bytes_per_row)
    return int(max_rows), round(budget / (1024 * 1024), 1)


def estimate_sensor_period_s(ts_arr: np.ndarray) -> float:
    """Estimate a power sensor's reporting period (seconds) from sorted timestamps.

    Uses the 25th percentile of positive intervals `<= 300 s` so deadband-thinned
    1-second meters retain their fast active cadence while 15 s / 60 s polling
    meters (e.g. P1/DSMR, Emporia Vue 1MIN) report their true cadence.
    """
    if len(ts_arr) < 4:
        return 0.0
    dts = np.diff(ts_arr)
    dts = dts[(dts > 0.0) & (dts <= 300.0)]
    if len(dts) < 3:
        return 0.0
    return float(np.percentile(dts, 25))


def build_event_dataset(
    history_by_entity: dict[str, list[dict[str, Any]]],
    device_ids: list[str],
    total_sensor: str,
    phase_sensors: list[str],
    guard_seconds: float = 10.0,
    phase_align_tolerance: float = 2.0,
    metered_sensors: list[str] | None = None,
    blackout_windows: list[tuple[float, float]] | None = None,
    virtual_phase_residuals: dict[str, dict[str, Any]] | None = None,
    max_rows: int | None = None,
    adaptive_timing: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """Build (timestamps, X, y_phases, y_total, stats, metered_power) aligned on meter events.

    Every reading of `total_sensor` is one candidate row. We attach each device's
    last known state strictly before `t`, and DROP any row within `guard_seconds`
    after any device state change (to avoid relay/driver/meter transients).
    Continuous `metered_sensors` (W) are aligned via zero-order hold on the same rows.

    Any `virtual:*` entries in `phase_sensors` are synthesized cleanly on the fly:
    - If `virtual_phase_residuals` supplies a recipe `{"parent": eid, "subtract": {c: w}}`,
      `y_virtual(t) = max(0, y_parent(t) - sum(w * y_c(t)))` (handles both per-phase
      hybrid residuals and single whole-house partial-panel residuals uniformly).
    - Otherwise, legacy `virtual:unmonitored` defaults to `max(0, y_total - sum(real_phases))`.
    """
    metered_sensors = list(metered_sensors or ())
    v_recipes = dict(virtual_phase_residuals or {})
    virtual_phase_sensors = [ps for ps in phase_sensors if ps.startswith("virtual:")]
    real_phase_sensors = [ps for ps in phase_sensors if not ps.startswith("virtual:")]
    # Also track any parent-phase sensors referenced by virtual residual recipes
    extra_parent_sensors = sorted(
        {
            str(r.get("parent") or "")
            for r in v_recipes.values()
            if r.get("parent") and str(r.get("parent")) != total_sensor and str(r.get("parent")) not in real_phase_sensors
        }
    )
    all_real_channel_ids = list(dict.fromkeys(real_phase_sensors + extra_parent_sensors))
    phase_arrs = {
        ps: _extract_watts_arrays(history_by_entity.get(ps, []))
        for ps in all_real_channel_ids
    }
    if total_sensor.startswith("virtual:") and all_real_channel_ids:
        sum_channels = resolve_virtual_total_channels(
            phase_sensors, virtual_phase_residuals=v_recipes
        )
        synth_cs = synthesize_virtual_total_series(history_by_entity, sum_channels)
        total_ts, total_vals = _extract_watts_arrays(synth_cs)
    else:
        total_ts, total_vals = _extract_watts_arrays(history_by_entity.get(total_sensor, []))
    metered_arrs = {
        ms: _extract_watts_arrays(history_by_entity.get(ms, []))
        for ms in metered_sensors
    }
    dev_arrs: list[tuple[np.ndarray, np.ndarray]] = []
    change_chunks: list[np.ndarray] = []
    for eid in device_ids:
        pts = _extract_series(
            history_by_entity.get(eid, []),
            lambda r, _e=eid: _state_to_feature(_e, r),
        )
        if pts:
            d_ts = np.fromiter((p[0] for p in pts), dtype=np.float64, count=len(pts))
            d_vals = np.fromiter((p[1] for p in pts), dtype=np.float64, count=len(pts))
            if len(d_ts) > 1:
                chg = d_ts[1:][np.abs(np.diff(d_vals)) > 1e-3]
                if len(chg) > 0:
                    change_chunks.append(chg)
        else:
            d_ts = np.zeros(0, dtype=np.float64)
            d_vals = np.zeros(0, dtype=np.float64)
        dev_arrs.append((d_ts, d_vals))

    if len(total_ts) == 0:
        raise ValueError(f"No history samples found for meter sensor {total_sensor}")

    n_d = len(device_ids)
    # Measure true meter reporting cadence BEFORE downsampling so guard and
    # phase-skew windows automatically adapt to 1s, 15s, and 60s meters rather
    # than scaling up with downsample_stride on long histories.
    meter_period_s = estimate_sensor_period_s(total_ts)
    eff_guard_s = float(guard_seconds)
    phase_skew_s = 0.5
    if adaptive_timing and meter_period_s > 0.0:
        if eff_guard_s > 0.0:
            eff_guard_s = max(eff_guard_s, min(120.0, 0.85 * meter_period_s))
        phase_skew_s = min(5.0, max(0.5, 0.10 * meter_period_s))

    # Memory safeguard: stride-downsample ultra-high-frequency meter series so
    # the aligned (N × D) matrix stays within available RAM while preserving the
    # full time span (critical for 1-2s meters on 2 GB Raspberry Pi / HA Green).
    raw_meter_events = int(len(total_ts))
    eff_max_rows, budget_mb = (
        (max(1, int(max_rows)), 0.0)
        if max_rows is not None
        else compute_max_dataset_rows(n_d, len(phase_sensors) + len(metered_sensors))
    )
    downsample_stride = 1
    if len(total_ts) > eff_max_rows:
        downsample_stride = int(math.ceil(len(total_ts) / eff_max_rows))
        total_ts = total_ts[::downsample_stride]
        total_vals = total_vals[::downsample_stride]

    m_rows = len(total_ts)
    # 1. Blackout mask (auto-detected momentary high-power triggers)
    in_blackout = np.zeros(m_rows, dtype=bool)
    for s, e in (blackout_windows or ()):
        lo = int(np.searchsorted(total_ts, s, side="left"))
        hi = int(np.searchsorted(total_ts, e, side="right"))
        if hi > lo:
            in_blackout[lo:hi] = True
    dropped_blackout = int(np.sum(in_blackout))

    # 2. Transient guard mask right after any device state transition
    if change_chunks and eff_guard_s > 0.0:
        all_changes = np.sort(np.concatenate(change_chunks))
        c_idx = np.searchsorted(all_changes, total_ts, side="right") - 1
        has_chg = c_idx >= 0
        last_change = np.full(m_rows, -1e18, dtype=np.float64)
        last_change[has_chg] = all_changes[c_idx[has_chg]]
        transient_mask = (~in_blackout) & ((total_ts - last_change) < eff_guard_s)
    else:
        transient_mask = np.zeros(m_rows, dtype=bool)
    dropped_transient = int(np.sum(transient_mask))

    # 3. Phase / circuit / parent channel ZOH alignment (adaptive skew tolerance)
    has_phase = np.ones(m_rows, dtype=bool)
    ph_idx_map: dict[str, np.ndarray] = {}
    for ps in all_real_channel_ids:
        p_ts, _ = phase_arrs[ps]
        if len(p_ts) == 0:
            has_phase[:] = False
            ph_idx_map[ps] = np.full(m_rows, -1, dtype=np.int64)
        else:
            p_idx = np.searchsorted(p_ts, total_ts + phase_skew_s, side="right") - 1
            ph_idx_map[ps] = p_idx
            has_phase &= p_idx >= 0

    missing_phase_mask = (~in_blackout) & (~transient_mask) & (~has_phase)
    dropped_unaligned_phase = int(np.sum(missing_phase_mask))

    keep_mask = (~in_blackout) & (~transient_mask) & has_phase
    kept_t = total_ts[keep_mask]
    kept_tot = total_vals[keep_mask]
    kept_n = len(kept_t)

    # 4. Materialize aligned arrays directly into preallocated float64 matrices
    X_mat = np.zeros((kept_n, n_d), dtype=np.float64)
    if kept_n > 0:
        for j, (d_ts, d_vals) in enumerate(dev_arrs):
            if len(d_ts) > 0:
                idx = np.searchsorted(d_ts, kept_t, side="right") - 1
                valid = idx >= 0
                if np.any(valid):
                    X_mat[valid, j] = d_vals[idx[valid]]

    real_ph_aligned: dict[str, np.ndarray] = {}
    for ps in all_real_channel_ids:
        _, p_vals = phase_arrs[ps]
        if kept_n > 0:
            real_ph_aligned[ps] = p_vals[ph_idx_map[ps][keep_mask]]
        else:
            real_ph_aligned[ps] = np.zeros(0, dtype=np.float64)

    kept_ph: dict[str, np.ndarray] = {}
    for ps in real_phase_sensors:
        kept_ph[ps] = real_ph_aligned[ps]
    for v_ch in virtual_phase_sensors:
        recipe = v_recipes.get(v_ch)
        if recipe:
            p_eid = str(recipe.get("parent") or "")
            p_arr_v = kept_tot if (not p_eid or p_eid == total_sensor) else real_ph_aligned.get(p_eid, np.zeros(kept_n, dtype=np.float64))
            sub_arr = np.zeros(kept_n, dtype=np.float64)
            for c_eid, wt in (recipe.get("subtract") or {}).items():
                c_arr = real_ph_aligned.get(str(c_eid))
                if c_arr is not None:
                    sub_arr += float(wt) * c_arr
            kept_ph[v_ch] = np.maximum(0.0, p_arr_v - sub_arr)
        else:
            real_sum_arr = np.zeros(kept_n, dtype=np.float64)
            for ps in real_phase_sensors:
                real_sum_arr += real_ph_aligned[ps]
            kept_ph[v_ch] = np.maximum(0.0, kept_tot - real_sum_arr)

    kept_m: dict[str, np.ndarray] = {}
    for ms in metered_sensors:
        m_ts, m_vals = metered_arrs[ms]
        out_m = np.zeros(kept_n, dtype=np.float64)
        if kept_n > 0 and len(m_ts) > 0:
            idx = np.searchsorted(m_ts, kept_t, side="right") - 1
            valid = idx >= 0
            if np.any(valid):
                out_m[valid] = m_vals[idx[valid]]
        kept_m[ms] = out_m

    stats: dict[str, Any] = {
        "raw_meter_events": raw_meter_events,
        "kept_rows": kept_n,
        "dropped_transient": dropped_transient,
        "dropped_blackout": dropped_blackout,
        "dropped_missing_phase": dropped_unaligned_phase,
        "downsample_stride": downsample_stride,
        "memory_budget_mb": budget_mb,
        "meter_period_s": round(meter_period_s, 1),
        "effective_guard_s": round(eff_guard_s, 1),
        "phase_skew_s": round(phase_skew_s, 2),
    }
    return kept_t, X_mat, kept_ph, kept_tot, stats, kept_m

def summarize_history_span(
    timestamps: np.ndarray,
    requested_hours: float,
    warn_ratio: float = 0.8,
) -> dict[str, Any]:
    """Summarize actual observed recorder time span vs requested `--hours`.

    Flags `truncated=True` when the recorder returned meaningfully less history
    than requested (default `< 80%`), so callers can warn the user rather than
    silently fitting on a much shorter window.
    """
    if len(timestamps) == 0:
        return {
            "requested_hours": round(float(requested_hours), 2),
            "actual_hours": 0.0,
            "start_utc": None,
            "end_utc": None,
            "truncated": bool(requested_hours > 0),
        }
    t_min = float(np.min(timestamps))
    t_max = float(np.max(timestamps))
    actual_hours = max(0.0, (t_max - t_min) / 3600.0)
    return {
        "requested_hours": round(float(requested_hours), 2),
        "actual_hours": round(actual_hours, 2),
        "start_utc": dt.datetime.fromtimestamp(t_min, tz=dt.timezone.utc).isoformat(),
        "end_utc": dt.datetime.fromtimestamp(t_max, tz=dt.timezone.utc).isoformat(),
        "truncated": bool(requested_hours > 0 and actual_hours < warn_ratio * requested_hours),
    }

def format_history_span_warning(span: dict[str, Any]) -> str | None:
    """Return a human-readable warning string if `span` is truncated, else None."""
    if not span.get("truncated"):
        return None
    earliest = f"; earliest sample {span['start_utc']}" if span.get("start_utc") else ""
    return (
        f"WARNING: Recorder history only spans {span['actual_hours']:.1f}h "
        f"(requested {span['requested_hours']:.1f}h{earliest}). "
        "Wait for more history to accumulate or check recorder.purge_keep_days."
    )

@dataclass
class FeatureGroup:
    name: str
    members: list[str]
    area: str
    is_colinear_group: bool = False
    watts_total: float = 0.0
    watts_by_phase: dict[str, float] = field(default_factory=dict)
    dominant_phases: list[str] = field(default_factory=list)
    mean_activation: float = 0.0
    std_activation: float = 0.0
    transition_count: int = 0
    prior_w: float | None = None
    prior_low_w: float | None = None
    prior_high_w: float | None = None
    prior_source: str = ""
    brightness_members: list[str] = field(default_factory=list)
    unrecorded_brightness: bool = False
    watts_avg_observed: float | None = None
    watts_se: float | None = None
    watts_var: float | None = None
    carried_forward: bool = False
    model_type: str = "binary"  # "dimmer", "thermostatic", or "binary"
    thermostatic: bool = False
    peak_watts: float | None = None
    duty_cycle: float | None = None

GROUP_NAME_MAX_CHARS = 30
AI_GROUP_NAMES_PROMPT_VERSION = 2


def group_members_signature(members: list[str]) -> str:
    """Return a stable cache key for a group's member entity IDs."""
    return "|".join(sorted(str(m).strip() for m in members if str(m).strip()))


def build_group_naming_prompt(
    groups_to_name: list[dict[str, Any]],
    *,
    max_chars: int = GROUP_NAME_MAX_CHARS,
    existing_names: list[str] | None = None,
) -> str:
    """Build ONE compact prompt asking an LLM for short, concrete collective group labels."""
    cap = max(12, int(max_chars))
    lines = [
        f"Propose ONE short, concrete collective label (maximum {cap} characters each) for each "
        "smart-home device group below.",
        "Rules:",
        f"- Maximum {cap} characters per label.",
        "- Summarize the whole set using concrete words from the member names.",
        '- If the group has 3+ distinct themes, cover the main themes or end with "& more" '
        '(e.g. "Pendants, Sconces & more", "Track, Strip & Art Lights").',
        '- Avoid too generic categories like "Kitchen Lights" or "Main Lights" or "Group of 6 lights". '
        'If you cannot think of a more specific description, it is okay to use generics like '
        '"Ambient Lighting", "Task Lighting", or "Feature Lighting".',
        "- NEVER include the room/area name (shown in an adjacent column) or a device count "
        "(appended automatically).",
        "- Every label must be distinct; no quotes or numbering.",
        '- Return ONLY a valid JSON object mapping each group ID (e.g. "G1") to its label.',
    ]
    clean_existing = [str(n).strip() for n in (existing_names or []) if str(n).strip()]
    if clean_existing:
        lines.append(
            "Already-used group names (keep new names distinct from these): "
            + ", ".join(clean_existing)
        )
    lines.append("")
    lines.append("Groups:")
    for grp in groups_to_name:
        gid = str(grp.get("id") or "").strip()
        area = str(grp.get("area") or "Unassigned").strip()
        kind = str(grp.get("kind") or "devices").strip()
        m_names = [str(n).strip() for n in (grp.get("member_names") or []) if str(n).strip()]
        lines.append(f"- {gid} (room: {area}, {len(m_names)} {kind}): {', '.join(m_names)}")
    return "\n".join(lines)


def _truncate_group_name(text: str, max_chars: int) -> str:
    """Clean, strip redundant trailing counts, and enforce `max_chars` at a word boundary."""
    s = re.sub(r"\s+", " ", str(text or "")).strip().strip("\"'`")
    s = re.sub(r"\s*\(\d+(?:\s+(?:lights?|devices?))?\)\s*$", "", s, flags=re.IGNORECASE).strip()
    if len(s) <= max_chars:
        return s
    cut = s[: max_chars + 1].rsplit(" ", 1)[0].rstrip(" ,&-/:;")
    if len(cut) >= max(8, max_chars // 2):
        return cut
    return s[: max(1, max_chars - 1)].rstrip() + "…"


def parse_group_naming_response(
    raw_response: Any,
    id_to_sig: dict[str, str],
    *,
    max_chars: int = GROUP_NAME_MAX_CHARS,
    existing_names: set[str] | None = None,
) -> dict[str, str]:
    """Parse an LLM JSON mapping `{group_id: short_name}` into `{members_sig: clean_name}`."""
    if not id_to_sig:
        return {}
    parsed: dict[str, Any] | None = None
    if isinstance(raw_response, dict):
        inner = raw_response.get("data") if "data" in raw_response else raw_response.get("text")
        if isinstance(inner, dict):
            parsed = inner
        elif isinstance(inner, str):
            raw_response = inner
        elif any(k in raw_response for k in id_to_sig):
            parsed = raw_response
    if parsed is None:
        raw_txt = str(raw_response or "").strip()
        if not raw_txt:
            return {}
        # Strip optional markdown code fences
        fence_m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_txt, flags=re.DOTALL | re.IGNORECASE)
        candidates = [fence_m.group(1)] if fence_m else []
        candidates.append(raw_txt)
        brace_start = raw_txt.find("{")
        brace_end = raw_txt.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            candidates.append(raw_txt[brace_start : brace_end + 1])
        for cand in candidates:
            try:
                obj = json.loads(cand)
                if isinstance(obj, dict):
                    parsed = obj
                    break
            except Exception:
                continue
    if not isinstance(parsed, dict):
        return {}

    cap = max(12, int(max_chars))
    used_lower: set[str] = {str(x).strip().lower() for x in (existing_names or set()) if str(x).strip()}
    out: dict[str, str] = {}
    for gid, sig in id_to_sig.items():
        val = parsed.get(gid)
        if not isinstance(val, str):
            continue
        clean = _truncate_group_name(val, cap)
        low = clean.lower()
        if not clean or low == gid.lower() or re.match(r"^group of \d+\b", low):
            continue
        if low in used_lower:
            continue
        used_lower.add(low)
        out[sig] = clean
    return out


def format_feature_display_name(
    members: list[str],
    area: str,
    friendly_name_fn: Any,
    ai_group_names: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Return `(display_name, group_details)` for a single device or colinear group.

    - Uses a cached AI-generated short name (when available) for >=4-member groups,
      otherwise falls back to `"Group of N lights/devices"`.
    - Omits `group_details` whenever every unique member name is already shown
      verbatim in `display_name` (e.g. 2- or 3-device groups listed in full).
    """
    uniq = list(dict.fromkeys(str(friendly_name_fn(m)) for m in members))
    if len(uniq) >= 4:
        sig = group_members_signature(members)
        ai_label = str((ai_group_names or {}).get(sig) or "").strip()
        if ai_label:
            label = f"{ai_label} ({len(uniq)})"
        else:
            kind = "lights" if all(str(m).startswith("light.") for m in members) else "devices"
            label = f"Group of {len(uniq)} {kind}"
    elif len(uniq) == 1:
        label = uniq[0]
    elif len(uniq) == 2:
        label = f"{uniq[0]} & {uniq[1]}"
    elif uniq:
        label = f"{', '.join(uniq[:-1])}, & {uniq[-1]}"
    else:
        label = area or "Group"

    if len(uniq) > 1 and not all(u in label for u in uniq):
        details = ", ".join(uniq)
    else:
        details = ""
    return label, details


def estimate_current_room_power(
    model: dict[str, Any],
    states_by_id: dict[str, dict[str, Any]],
    dimmer_gamma: float | None = None,
    device_overrides: dict[str, float] | None = None,
    dark_loads: list[dict[str, Any]] | None = None,
    prev_active_dark_ids: set[str] | None = None,
    dark_entity_ids: dict[str, str] | None = None,
    excluded_dark_ids: set[str] | None = None,
    triggered_dark_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Calculate each room's current estimated power consumption (W) from live HA states.

    Mirrors the Jinja template logic in `generate_room_yaml()`:
    - Adds current readings from known `metered_consumers`.
    - Adds each learned feature group's `watts_total` scaled by live dimmer
      brightness `(brightness / 255) ** gamma` (falling back to binary
      companion switches when dimmers are off).
    - Adds `baseline_w` to compute `estimated_total_w` and `unaccounted_w`
      against the live whole-house meter (`model["total_sensor"]`).
    """
    gamma = float(model.get("dimmer_gamma", 1.0) if dimmer_gamma is None else dimmer_gamma)
    if gamma <= 0.0 or not math.isfinite(gamma):
        gamma = 1.0

    def _live_level(eid: str, use_brightness: bool = True) -> float:
        st = states_by_id.get(eid)
        if not st:
            return 0.0
        state_val = str(st.get("state", "")).lower()
        if eid.startswith("media_player."):
            return 1.0 if state_val in _MEDIA_PLAYER_ACTIVE_STATES else 0.0
        if eid.startswith("climate."):
            if state_val in ("unavailable", "unknown", ""):
                return 0.0
            hvac_action = str((st.get("attributes") or {}).get("hvac_action") or "").strip().lower()
            if hvac_action:
                return 1.0 if hvac_action in _CLIMATE_ACTIVE_ACTIONS else 0.0
            return 0.0 if state_val in _CLIMATE_INACTIVE_STATES else 1.0
        if state_val != "on":
            return 0.0
        if use_brightness and eid.startswith("light."):
            br = (st.get("attributes") or {}).get("brightness")
            if br is not None:
                try:
                    frac = max(0.0, min(1.0, float(br) / 255.0))
                    return frac ** gamma if abs(gamma - 1.0) > 1e-6 else frac
                except (TypeError, ValueError):
                    pass
        return 1.0

    def _friendly_name(eid: str) -> str:
        st = states_by_id.get(eid)
        if st:
            fn = str((st.get("attributes") or {}).get("friendly_name") or "").strip()
            if fn:
                for suf in (" Power", " Watts", " Watt"):
                    if fn.endswith(suf) and len(fn) > len(suf):
                        fn = fn[: -len(suf)]
                        break
                return fn
        obj = eid.split(".", 1)[-1]
        return obj.replace("_", " ").strip().title()

    ai_group_names = model.get("_ai_group_names") if isinstance(model.get("_ai_group_names"), dict) else None

    # Live smart-load accounting per monitored circuit (for unified live circuit residuals R_k)
    # and per main AC phase (for conservation-safe dark-load matching & hypothesis detection).
    monitored_circuits = list(model.get("monitored_circuits") or [])
    monitored_set = set(monitored_circuits)
    circuit_smart_sum: dict[str, float] = {c: 0.0 for c in monitored_circuits}
    circuit_areas: dict[str, str] = dict(model.get("circuit_areas") or {})
    metered_splits_map: dict[str, Any] = dict((model.get("fit") or {}).get("metered_phase_splits") or {})
    v_res_map: dict[str, Any] = dict(model.get("virtual_phase_residuals") or {})
    parent_phases = [str(p) for p in (model.get("parent_phase_sensors") or []) if p and not str(p).startswith("virtual:")]
    raw_model_phases = [str(p) for p in (model.get("phase_sensors") or []) if p and not str(p).startswith("virtual:")]
    main_phase_ids = parent_phases if parent_phases else [p for p in raw_model_phases if p not in monitored_set]
    # Map each main AC phase -> its corresponding model residual channel (itself or virtual:unmonitored_*)
    phase_to_vch: dict[str, str] = {}
    for v_key, recipe in v_res_map.items():
        if isinstance(recipe, dict):
            par = str(recipe.get("parent") or "")
            if par in main_phase_ids:
                phase_to_vch[par] = str(v_key)
    phase_known_sum: dict[str, float] = {p: 0.0 for p in main_phase_ids}

    rooms: dict[str, float] = {}
    active_consumers: list[dict[str, Any]] = []
    for mc in model.get("metered_consumers", []):
        area = mc.get("area") or "Unassigned"
        ms = mc.get("entity_id", "")
        cur_w = _safe_float_watts(states_by_id.get(ms, {}))
        val_w = cur_w if cur_w is not None else 0.0
        rooms[area] = rooms.get(area, 0.0) + val_w
        if val_w > 0.0:
            splits = mc.get("phase_splits") or metered_splits_map.get(ms) or {}
            if isinstance(splits, dict):
                if monitored_set:
                    for c_eid in monitored_circuits:
                        frac = float(splits.get(c_eid) or 0.0)
                        if frac > 0.0:
                            circuit_smart_sum[c_eid] += val_w * frac
                for p_eid in main_phase_ids:
                    ch_key = phase_to_vch.get(p_eid, p_eid)
                    frac = float(splits.get(ch_key) or splits.get(p_eid) or 0.0)
                    if frac > 0.0:
                        phase_known_sum[p_eid] += val_w * frac
        if val_w >= 1.0:
            active_consumers.append({
                "name": _friendly_name(ms),
                "area": area,
                "area_slug": slugify_area(area),
                "watts": round(val_w, 1),
                "kind": "metered",
                "entity_id": ms,
                "group_details": "",
            })

    # Optional manual per-device / per-group wattage overrides
    raw_ov = device_overrides if device_overrides is not None else (model.get("device_overrides") or {})
    overrides: dict[str, float] = {}
    for k, v in raw_ov.items():
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv) and fv >= 0.0:
            overrides[str(k)] = fv
    applied_override_keys: set[str] = set()
    all_feature_members: set[str] = set()

    for grp in model.get("features", []):
        grp_name = str(grp.get("name") or "")
        members = grp.get("members") or []
        if not members:
            continue
        all_feature_members.update(str(m) for m in members)
        # Check for manual wattage override (by group name or single-member entity_id)
        inferred_w = float(grp.get("watts_total") or 0.0)
        if grp_name in overrides:
            w = overrides[grp_name]
            applied_override_keys.add(grp_name)
        elif len(members) == 1 and str(members[0]) in overrides:
            w = overrides[str(members[0])]
            applied_override_keys.add(str(members[0]))
        else:
            w = inferred_w
        if w <= 0.5:
            continue
        area = grp.get("area") or "Unassigned"
        has_b_key = "brightness_members" in grp
        b_members = [e for e in (grp.get("brightness_members") or []) if e in members]
        if len(members) == 1:
            eid = members[0]
            is_dim = (eid in b_members) if has_b_key else eid.startswith("light.")
            level = _live_level(eid, use_brightness=is_dim)
        elif b_members:
            b_set = set(b_members)
            other_members = [e for e in members if e not in b_set]
            dim_avg = sum(_live_level(e, use_brightness=True) for e in b_members) / len(b_members)
            if dim_avg > 0.0 or not other_members:
                level = dim_avg
            else:
                level = max(_live_level(e, use_brightness=False) for e in other_members)
        else:
            level = max(_live_level(e, use_brightness=not has_b_key) for e in members)
        cur_load = w * level
        rooms[area] = rooms.get(area, 0.0) + cur_load
        if level > 0.0:
            w_by_p = grp.get("watts_by_phase") or {}
            scale_ov = (w / inferred_w) if inferred_w > 0.5 else 1.0
            if monitored_set:
                for c_eid in monitored_circuits:
                    wc = float(w_by_p.get(c_eid) or 0.0) * scale_ov
                    if wc > 0.0:
                        circuit_smart_sum[c_eid] += wc * level
            for p_eid in main_phase_ids:
                ch_key = phase_to_vch.get(p_eid, p_eid)
                wp = float(w_by_p.get(ch_key) or w_by_p.get(p_eid) or 0.0) * scale_ov
                if wp > 0.0:
                    phase_known_sum[p_eid] += wp * level
        if cur_load >= 1.0:
            disp_name, group_details = format_feature_display_name(
                list(members), area, _friendly_name, ai_group_names
            )
            active_consumers.append({
                "name": disp_name,
                "area": area,
                "area_slug": slugify_area(area),
                "watts": round(cur_load, 1),
                "kind": "estimated",
                "entity_id": members[0] if len(members) == 1 else "",
                "group_details": group_details,
            })

    # Apply any manual overrides for devices that were unobserved/absent from model["features"]
    member_areas: dict[str, str] = dict(model.get("member_areas") or {})
    for ov_key, ov_w in overrides.items():
        if ov_key in applied_override_keys or ov_key in all_feature_members or ov_w <= 0.5 or "." not in ov_key:
            continue
        level = _live_level(ov_key, use_brightness=ov_key.startswith("light."))
        cur_load = ov_w * level
        if cur_load >= 1.0:
            area = member_areas.get(ov_key) or "Unassigned"
            rooms[area] = rooms.get(area, 0.0) + cur_load
            active_consumers.append({
                "name": _friendly_name(ov_key),
                "area": area,
                "area_slug": slugify_area(area),
                "watts": round(cur_load, 1),
                "kind": "override",
                "entity_id": ov_key,
                "group_details": "",
            })

    # Unified live circuit residual: R_k(t) = max(0, C_k(t) - sum(smart loads on C_k)).
    # Unifies dedicated appliance clamps, pure smart circuits, and mixed smart+dumb circuits
    # with zero double-counting.
    for c_eid in monitored_circuits:
        c_live = _safe_float_watts(states_by_id.get(c_eid, {}))
        if c_live is None:
            continue
        rem_w = max(0.0, float(c_live) - circuit_smart_sum.get(c_eid, 0.0))
        if rem_w >= 1.0:
            c_area = circuit_areas.get(c_eid) or "Unassigned"
            rooms[c_area] = rooms.get(c_area, 0.0) + rem_w
            c_label = _friendly_name(c_eid)
            if circuit_smart_sum.get(c_eid, 0.0) >= 1.0:
                c_label = f"{c_label} (other)"
            active_consumers.append({
                "name": c_label,
                "area": c_area,
                "area_slug": slugify_area(c_area),
                "watts": round(rem_w, 1),
                "kind": "circuit_residual",
                "entity_id": c_eid,
                "group_details": "",
            })

    active_consumers.sort(key=lambda c: -float(c["watts"]))
    rooms_rounded = {area: round(val, 1) for area, val in sorted(rooms.items(), key=lambda kv: -kv[1])}
    b_by_phase = model.get("baseline_by_phase") or {}
    if monitored_set and b_by_phase:
        # Standby draw on monitored circuits is already captured in live R_k(t),
        # so House Baseline only sums the unmonitored residual channels.
        baseline_w = round(
            sum(float(v) for ps, v in b_by_phase.items() if ps not in monitored_set),
            1,
        )
    elif b_by_phase:
        baseline_w = round(sum(float(v) for v in b_by_phase.values()), 1)
    else:
        baseline_w = round(float(model.get("baseline_total") or 0.0), 1)
    estimated_total_w = round(baseline_w + sum(rooms_rounded.values()), 1)
    total_sensor = model.get("total_sensor", "")
    if total_sensor and not str(total_sensor).startswith("virtual:"):
        actual_total_w = _safe_float_watts(states_by_id.get(total_sensor, {}))
    elif total_sensor and str(total_sensor).startswith("virtual:"):
        sum_channels = resolve_virtual_total_channels(
            model.get("phase_sensors"),
            model.get("parent_phase_sensors"),
            model.get("virtual_phase_residuals"),
        )
        if sum_channels:
            ph_vals = [_safe_float_watts(states_by_id.get(ps, {})) for ps in sum_channels]
            actual_total_w = sum(ph_vals) if all(v is not None for v in ph_vals) else None
        else:
            actual_total_w = None
    else:
        actual_total_w = None
    unaccounted_pre_dark = round(actual_total_w - estimated_total_w, 1) if actual_total_w is not None else None

    # Compute per-phase residuals R_p(t) = actual_p - known_p - baseline_p (for dark-load matching)
    residual_by_phase: dict[str, float] = {}
    for p_eid in main_phase_ids:
        p_live = _safe_float_watts(states_by_id.get(p_eid, {}))
        if p_live is None:
            continue
        ch_key = phase_to_vch.get(p_eid, p_eid)
        eff_p_live = float(p_live)
        if ch_key in v_res_map and isinstance(v_res_map[ch_key], dict):
            for sub_id, coeff in (v_res_map[ch_key].get("subtract") or {}).items():
                sub_val = _safe_float_watts(states_by_id.get(str(sub_id), {}))
                if sub_val is not None:
                    eff_p_live -= float(coeff) * float(sub_val)
            eff_p_live = max(0.0, eff_p_live)
        b_p = float(b_by_phase.get(ch_key, b_by_phase.get(p_eid, 0.0)) or 0.0)
        residual_by_phase[p_eid] = round(eff_p_live - phase_known_sum.get(p_eid, 0.0) - b_p, 1)

    # Match user-configured unmonitored ("dark") appliances strictly on post-HA residuals
    active_dark_loads: dict[str, float] = {}
    post_dark_resid_by_phase = dict(residual_by_phase)
    post_dark_resid_total = unaccounted_pre_dark
    if dark_loads:
        from .dark_loads import best_signature_for_watts, match_dark_loads_live

        active_dark_loads = match_dark_loads_live(
            dark_loads,
            residual_by_phase,
            unaccounted_pre_dark,
            prev_active_ids=prev_active_dark_ids,
            excluded_ids=excluded_dark_ids,
            triggered_ids=triggered_dark_ids,
        )
        if active_dark_loads:
            dl_by_id = {str(d.get("id") or ""): d for d in dark_loads if isinstance(d, dict)}
            dark_eids = dark_entity_ids or {}
            total_dark_w = 0.0
            for dl_id, w_live in active_dark_loads.items():
                dl = dl_by_id.get(dl_id)
                if not dl or w_live < 1.0:
                    continue
                area = str(dl.get("area") or "Unassigned")
                rooms[area] = rooms.get(area, 0.0) + w_live
                total_dark_w += w_live
                active_consumers.append({
                    "name": str(dl.get("name") or dl_id),
                    "area": area,
                    "area_slug": slugify_area(area),
                    "watts": round(w_live, 1),
                    "kind": "dark_load",
                    "dark_load_id": dl_id,
                    "entity_id": str(dark_eids.get(dl_id) or ""),
                    "group_details": "",
                })
                bp = best_signature_for_watts(dl, w_live).get("watts_by_phase") or {}
                bp_sum = sum(float(v) for v in bp.values()) if bp else 0.0
                if bp and bp_sum > 1e-6:
                    for ps, w_p in bp.items():
                        if ps in post_dark_resid_by_phase:
                            share = float(w_p) / bp_sum
                            post_dark_resid_by_phase[ps] = round(
                                max(0.0, post_dark_resid_by_phase[ps] - w_live * share), 1
                            )
                elif post_dark_resid_by_phase:
                    pos_sum = sum(max(0.0, v) for v in post_dark_resid_by_phase.values())
                    if pos_sum > 1e-6:
                        for ps, rv in list(post_dark_resid_by_phase.items()):
                            if rv > 0.0:
                                post_dark_resid_by_phase[ps] = round(
                                    max(0.0, rv - w_live * (rv / pos_sum)), 1
                                )
            active_consumers.sort(key=lambda c: -float(c["watts"]))
            rooms_rounded = {area: round(val, 1) for area, val in sorted(rooms.items(), key=lambda kv: -kv[1])}
            estimated_total_w = round(baseline_w + sum(rooms_rounded.values()), 1)
            if actual_total_w is not None:
                post_dark_resid_total = round(actual_total_w - estimated_total_w, 1)

    unaccounted_w = post_dark_resid_total
    channel_residuals: dict[str, float] = dict(post_dark_resid_by_phase)
    for c_eid in monitored_circuits:
        if c_eid in channel_residuals:
            continue
        c_live = _safe_float_watts(states_by_id.get(c_eid, {}))
        if c_live is None:
            continue
        b_c = float(b_by_phase.get(c_eid, 0.0) or 0.0)
        channel_residuals[c_eid] = round(float(c_live) - circuit_smart_sum.get(c_eid, 0.0) - b_c, 1)
    return {
        "rooms": rooms_rounded,
        "baseline_w": baseline_w,
        "estimated_total_w": estimated_total_w,
        "actual_total_w": round(actual_total_w, 1) if actual_total_w is not None else None,
        "unaccounted_w": unaccounted_w,
        "active_consumers": active_consumers,
        "active_dark_loads": active_dark_loads,
        "residual_by_phase": residual_by_phase,
        "post_dark_residual_by_phase": post_dark_resid_by_phase,
        "channel_residuals": channel_residuals,
        "post_dark_residual_total": post_dark_resid_total,
    }

def _is_varying_dimmer(col: np.ndarray, min_on_std: float = 0.03) -> bool:
    """Return True when a column has genuinely varying interior brightness levels.

    Distinguishes actively dimmed lights (e.g. dimmed between 15%, 50%, 100%)
    from binary switches (0/1) and permanently fixed-dim fixtures (e.g. always
    stuck at 0.20 whenever on, where extrapolating 1/0.20 = 5x would distort
    paired binary loads).
    """
    on_vals = col[col > 0.05]
    if len(on_vals) < 2:
        return False
    return bool(np.any(on_vals < 0.95) and float(np.std(on_vals)) >= min_on_std)

def _has_recorded_binary_on(col: np.ndarray) -> bool:
    """Return True when recorded ON observations are strictly binary (~1.0), not fixed-dim."""
    on_vals = col[col > 0.05]
    return len(on_vals) == 0 or bool(np.all(on_vals >= 0.95))


def build_features(
    X: np.ndarray,
    device_ids: list[str],
    area_map: dict[str, str],
    mode: str = "group",
    colinearity_threshold: float = 0.95,
    min_std: float = 1e-3,
    timestamps: np.ndarray | None = None,
    cluster_on: str = "level",
    linked_groups: list[list[str]] | None = None,
    ha_groups: list[list[str]] | None = None,
    ha_group_min_corr: float = 0.80,
    dimmable_ids: set[str] | None = None,
    dimmer_gamma: float = 1.0,
) -> tuple[np.ndarray, list[FeatureGroup], list[str]]:
    """Drop constant devices and optionally merge colinear devices into groups.

    When `cluster_on="delta"` and `timestamps` is provided, colinearity is
    measured on the **transition matrix** `dX` (state changes across switch events)
    rather than raw level rows `X`. This allows a single clean active-learning
    toggle to split an accidentally colinear light even across tens of thousands
    of level rows.

    When `dimmable_ids` (from live HA `supported_color_modes`) is supplied and
    recorder history contains only binary `0/1` values for a dimmable light or
    group (HA >= 2024.8 omits `brightness` from the recorder DB), the group's
    `brightness_members` is still populated and `unrecorded_brightness=True` is
    set so the fitter can estimate 100%-brightness wattage from upper-tail
    observations and apply live brightness scaling at inference time.

    Returns (X_feat, feature_groups, unobserved_devices).
    """
    dimmable_set = dimmable_ids or set()
    n_samples, n_dev = X.shape
    stds = np.std(X, axis=0) if n_samples > 0 else np.zeros(n_dev)
    active_idx: list[int] = []
    unobserved: list[str] = []
    for j, eid in enumerate(device_ids):
        if stds[j] < min_std:
            unobserved.append(eid)
        else:
            active_idx.append(j)

    if not active_idx:
        return np.zeros((n_samples, 0), dtype=float), [], unobserved

    X_act = X[:, active_idx]
    act_ids = [device_ids[j] for j in active_idx]

    if mode != "group" or len(act_ids) == 1:
        groups = []
        out_cols: list[np.ndarray] = []
        gamma = float(dimmer_gamma) if dimmer_gamma > 0.0 else 1.0
        for k, eid in enumerate(act_ids):
            raw_col = X_act[:, k]
            has_rec_br = _is_varying_dimmer(raw_col)
            is_unrec_dim = (not has_rec_br) and (eid in dimmable_set) and _has_recorded_binary_on(raw_col)
            col = np.power(np.clip(raw_col, 0.0, 1.0), gamma) if (has_rec_br and gamma != 1.0) else raw_col
            out_cols.append(col)
            groups.append(
                FeatureGroup(
                    name=eid,
                    members=[eid],
                    area=area_map.get(eid, "Unassigned"),
                    is_colinear_group=False,
                    mean_activation=round(float(np.mean(col)), 4),
                    std_activation=round(float(np.std(col)), 4),
                    brightness_members=[eid] if (has_rec_br or is_unrec_dim) else [],
                    unrecorded_brightness=is_unrec_dim,
                    model_type="dimmer" if (has_rec_br or is_unrec_dim) else "binary",
                )
            )
        return np.column_stack(out_cols), groups, unobserved

    # Choose matrix for colinearity clustering: transition dX (when requested) or level X
    corr_source = X_act
    if cluster_on == "delta" and timestamps is not None and len(timestamps) == n_samples and n_samples >= 3:
        dX_all, _, _, _ = build_transition_dataset(
            timestamps, X_act, {}, np.zeros(n_samples, dtype=float), {}, []
        )
        if dX_all.shape[0] >= 2:
            corr_source = dX_all

    # Compute correlation matrix & cluster strongly correlated devices (connected components)
    src_stds = np.std(corr_source, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(corr_source, rowvar=False)
    if corr.ndim == 0:
        corr = np.array([[1.0]])
    corr = np.nan_to_num(corr, nan=0.0)
    m = len(act_ids)
    parent = list(range(m))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(m):
        if src_stds[i] < min_std:
            continue
        for j in range(i + 1, m):
            if src_stds[j] < min_std:
                continue
            if corr[i, j] >= colinearity_threshold:
                union(i, j)

    # Also merge entities explicitly linked by enabled HA automations (e.g.
    # link_multiple_devices blueprints where a wall switch has no direct load).
    idx_by_eid = {eid: idx for idx, eid in enumerate(act_ids)}
    if linked_groups:
        for grp_eids in linked_groups:
            present = [idx_by_eid[e] for e in grp_eids if e in idx_by_eid]
            for k in range(1, len(present)):
                union(present[0], present[k])

    # Merge members of HA leaf Light Groups (e.g. light.planets) when their level
    # correlation is high (>= 0.80), so a 1-3s Zigbee/Wi-Fi lag doesn't split a
    # single bulb out of its group.
    if ha_groups:
        with np.errstate(invalid="ignore", divide="ignore"):
            lvl_corr = np.corrcoef(X_act, rowvar=False)
        if lvl_corr.ndim == 0:
            lvl_corr = np.array([[1.0]])
        lvl_corr = np.nan_to_num(lvl_corr, nan=0.0)
        for grp_eids in ha_groups:
            present = [idx_by_eid[e] for e in grp_eids if e in idx_by_eid]
            for k in range(1, len(present)):
                if lvl_corr[present[0], present[k]] >= ha_group_min_corr:
                    union(present[0], present[k])

    clusters: dict[int, list[int]] = {}
    for i in range(m):
        clusters.setdefault(find(i), []).append(i)

    cols: list[np.ndarray] = []
    groups: list[FeatureGroup] = []
    gamma = float(dimmer_gamma) if dimmer_gamma > 0.0 else 1.0
    for member_idxs in clusters.values():
        member_eids = sorted(act_ids[i] for i in member_idxs)
        varying_dim_idxs = [i for i in member_idxs if _is_varying_dimmer(X_act[:, i])]
        if varying_dim_idxs:
            # Preserve continuous dimmer brightness across actively dimmed members instead of
            # letting companion on/off switches (1.0) clamp the group via np.max. Apply
            # dimmer_gamma during training so fitted weights match live `b ** gamma` inference.
            dim_mat = X_act[:, varying_dim_idxs]
            if gamma != 1.0:
                dim_mat = np.power(np.clip(dim_mat, 0.0, 1.0), gamma)
            dim_mean = np.mean(dim_mat, axis=1)
            dim_set = set(varying_dim_idxs)
            other_idxs = [i for i in member_idxs if i not in dim_set]
            if other_idxs:
                col = np.where(dim_mean > 1e-6, dim_mean, np.max(X_act[:, other_idxs], axis=1))
            else:
                col = dim_mean
            brightness_members = sorted(act_ids[i] for i in varying_dim_idxs)
            unrecorded_brightness = False
        else:
            # No varying dimmers recorded in history: use max so mixing an on/off relay (1.0)
            # with a permanently fixed-dim channel (e.g. always 0.20) doesn't shrink to 0.60.
            # Only mark unrecorded_brightness=True when recorded ON values are actually binary
            # (>= 0.95), never when history already captured a fixed interior dim level.
            col = np.max(X_act[:, member_idxs], axis=1)
            live_dim_eids = sorted(
                e for e in member_eids
                if e in dimmable_set and _has_recorded_binary_on(X_act[:, idx_by_eid[e]])
            )
            brightness_members = live_dim_eids
            unrecorded_brightness = bool(live_dim_eids)
        cols.append(col)
        areas = [area_map.get(e, "Unassigned") for e in member_eids]
        # Majority area (fallback to first)
        best_area = max(set(areas), key=areas.count)
        name = member_eids[0] if len(member_eids) == 1 else f"group:{'+'.join(e.split('.', 1)[-1] for e in member_eids)}"
        groups.append(
            FeatureGroup(
                name=name,
                members=member_eids,
                area=best_area,
                is_colinear_group=len(member_eids) > 1,
                mean_activation=round(float(np.mean(col)), 4),
                std_activation=round(float(np.std(col)), 4),
                brightness_members=brightness_members,
                unrecorded_brightness=unrecorded_brightness,
                model_type="dimmer" if brightness_members else "binary",
            )
        )

    X_feat = np.column_stack(cols)
    return X_feat, groups, unobserved

def compute_recency_weights(timestamps: np.ndarray | None, half_life_hours: float) -> np.ndarray | None:
    """Compute exponential recency weights: w_i = 2^(-(t_max - t_i) / half_life).

    Returns None (uniform weights) when `timestamps` is None, empty, or
    `half_life_hours <= 0`.
    """
    if timestamps is None or len(timestamps) == 0 or half_life_hours <= 0:
        return None
    t_max = float(np.max(timestamps))
    age_hours = np.maximum(0.0, (t_max - timestamps) / 3600.0)
    return np.power(0.5, age_hours / half_life_hours)

def solve_nnls(
    X: np.ndarray,
    y: np.ndarray,
    ridge: float = 0.01,
    max_iter: int = 500,
    upper_bounds: np.ndarray | None = None,
    has_intercept: bool = True,
    robust: bool = False,
    huber_delta: float = 25.0,
    irls_iters: int = 6,
    tukey_c: float = 4.685,
    sample_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Solve min_{0 <= w <= upper} ||Xw - y||^2 + ridge * ||w||^2 via coordinate descent.

    When `has_intercept=True`, column 0 is treated as the unpenalized intercept.
    When `robust=True`, runs two-stage Iteratively Reweighted Least Squares (IRLS):
      1. **Huber warmup** (first 2 iterations, convex): stabilizes weights and
         residual scale `max(huber_delta, 1.4826 * MAD)` without getting trapped
         in local minima.
      2. **Redescending Tukey biweight** (remaining iterations, `c = 4.685`,
         ~95% Gaussian efficiency): assigns **exact zero weight** to gross
         `> 4.685 * scale` outliers so unmonitored short-term high-power loads
         (microwave, kettle, dishwasher/washer heater coinciding with a light
         switch) exert zero pull on the device estimates. Falls back to Huber
         on any step where Tukey would leave `<= n_feat` active rows.
    """
    n_samples, n_feat = X.shape
    if n_feat == 0:
        return np.zeros(0, dtype=float)

    def _fit_weighted(sample_w: np.ndarray | None) -> np.ndarray:
        if sample_w is not None:
            sqrt_w = np.sqrt(sample_w)
            Xw = X * sqrt_w[:, None]
            yw = y * sqrt_w
        else:
            Xw = X
            yw = y
        A = Xw.T @ Xw
        if ridge > 0:
            reg_diag = np.full(n_feat, ridge, dtype=float)
            if has_intercept:
                reg_diag[0] = 0.0
            A = A + np.diag(reg_diag)
        b = Xw.T @ yw
        w = np.zeros(n_feat, dtype=float)
        if has_intercept and n_samples > 0:
            w[0] = max(0.0, float(np.percentile(y, 10)))
        diag = np.diag(A)

        for _ in range(max_iter):
            w_old = w.copy()
            for j in range(n_feat):
                if diag[j] <= 1e-12:
                    continue
                r_j = b[j] - float(A[j] @ w - diag[j] * w[j])
                val = max(0.0, r_j / diag[j])
                if upper_bounds is not None and math.isfinite(float(upper_bounds[j])):
                    val = min(val, float(upper_bounds[j]))
                w[j] = val
            if np.max(np.abs(w - w_old)) < 1e-4:
                break
        return w

    base_w = sample_weights
    w = _fit_weighted(base_w)
    if robust and n_samples > n_feat:
        huber_warmup = min(2, irls_iters)
        for it in range(irls_iters):
            resid = np.abs(y - (X @ w))
            # Adaptive scale floor so clean datasets keep weight=1.0
            mad = float(np.median(resid))
            scale = max(huber_delta, 1.4826 * mad, 1e-6)
            huber_w = np.where(resid <= scale, 1.0, scale / np.maximum(resid, 1e-9))
            if it >= huber_warmup and tukey_c > 0.0:
                u = resid / (tukey_c * scale)
                tukey_w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
                # Guard against collapsing effective sample size globally OR per feature column
                # (e.g. a variable-power AC varying +/-200 W around its mean while small lights
                # dominate the global MAD scale).
                if int(np.sum(tukey_w > 0.05)) > n_feat:
                    rob_w = tukey_w.copy()
                    col_start = 1 if has_intercept else 0
                    for j in range(col_start, n_feat):
                        nz_j = np.abs(X[:, j]) > 1e-6
                        if np.any(nz_j) and not np.any((rob_w > 0.05) & nz_j):
                            rob_w[nz_j] = np.maximum(rob_w[nz_j], huber_w[nz_j])
                else:
                    rob_w = huber_w
            else:
                rob_w = huber_w
            sw = (base_w * rob_w) if base_w is not None else rob_w
            w_new = _fit_weighted(sw)
            if it >= huber_warmup and np.max(np.abs(w_new - w)) < 1e-3:
                w = w_new
                break
            w = w_new
    return w

def _apply_embargo(
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    timestamps: np.ndarray | None,
    embargo_seconds: float,
) -> np.ndarray:
    """Drop training rows within `embargo_seconds` of the held-out block's edges."""
    n = len(train_mask)
    if timestamps is None or len(timestamps) != n or embargo_seconds <= 0.0 or not np.any(test_mask):
        return train_mask
    te_idx = np.where(test_mask)[0]
    t_lo = float(timestamps[te_idx[0]]) - embargo_seconds
    t_hi = float(timestamps[te_idx[-1]]) + embargo_seconds
    embargoed = train_mask & (timestamps >= t_lo) & (timestamps <= t_hi)
    candidate_train = train_mask & ~embargoed
    return candidate_train if np.any(candidate_train) else train_mask

def make_block_split(
    n: int,
    test_fraction: float = 0.2,
    timestamps: np.ndarray | None = None,
    embargo_seconds: float = 0.0,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a contiguous held-out block split.

    Validates `0.0 <= test_fraction < 1.0`. When `seed is None` (default), holds
    out a fixed contiguous block centered near the ~60-80% region (e.g. indices
    `60..79` for `n=100, test_fraction=0.2`). When `seed` is provided, selects
    the contiguous block's start position reproducibly from `default_rng(seed)`
    so repeated benchmark runs can evaluate different time windows without
    row-level temporal leakage. When `embargo_seconds > 0` and `timestamps` is
    provided, drops training samples within `embargo_seconds` of the test block
    boundaries.
    """
    if not (0.0 <= test_fraction < 1.0):
        raise ValueError(f"test_fraction must be in [0.0, 1.0), got {test_fraction}")
    if test_fraction == 0.0 or n < 10:
        return np.ones(n, dtype=bool), np.zeros(n, dtype=bool)

    n_test = max(1, min(n - 1, int(round(n * test_fraction))))
    if seed is None:
        start = max(1, min(n - n_test - 1, int(round(n * 0.8)) - n_test))
    else:
        rng = np.random.default_rng(seed)
        start = int(rng.integers(0, n - n_test + 1))
    end = start + n_test

    test_mask = np.zeros(n, dtype=bool)
    test_mask[start:end] = True
    train_mask = _apply_embargo(~test_mask, test_mask, timestamps, embargo_seconds)
    return train_mask, test_mask

def make_kfold_block_splits(
    n: int,
    n_folds: int = 5,
    timestamps: np.ndarray | None = None,
    embargo_seconds: float = 0.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition `0..n-1` into `n_folds` contiguous non-overlapping test blocks.

    Every row appears in exactly one fold's `test_mask`. Optional
    `embargo_seconds` drops training rows adjacent to each fold's test block
    boundaries to prevent temporal autocorrelation leakage.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if n < n_folds * 2:
        raise ValueError(f"Need at least {n_folds * 2} samples for {n_folds}-fold CV, got {n}")
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for idx_chunk in np.array_split(np.arange(n), n_folds):
        test_mask = np.zeros(n, dtype=bool)
        test_mask[idx_chunk] = True
        train_mask = _apply_embargo(~test_mask, test_mask, timestamps, embargo_seconds)
        splits.append((train_mask, test_mask))
    return splits

def build_transition_dataset(
    t: np.ndarray,
    X: np.ndarray,
    y_phases: dict[str, np.ndarray],
    y_total: np.ndarray,
    metered_power: dict[str, np.ndarray],
    phase_sensors: list[str],
    group_window_s: float = 15.0,
    look_window_s: float = 45.0,
    min_dx: float = 0.1,
    return_timestamps: bool = False,
    return_endpoints: bool = False,
    return_noise: bool = False,
    max_transitions: int = 20000,
) -> Any:
    """Build first-difference (ΔX, ΔP) rows around actual device transitions.

    Comparing the stable window right after each transition to the stable window
    right before it cancels slow background drift / time-of-day baseline schedules
    so daytime lights (e.g. grow lights) can't absorb always-on baseline load.

    When `return_endpoints=True`, appends `(X_pre, X_post)` state arrays so
    nonlinear models can train Siamese differences `f(X_post) - f(X_pre) ≈ ΔP`.
    When `return_noise=True`, appends `(noise_var_by_phase, noise_var_total)`
    giving robust pre+post plateau variance (`s_pre² + s_post²`) for each
    transition so `fit_nnls_model` can downweight noisy transitions via
    inverse-variance weighting.
    """
    n = len(t)
    d = X.shape[1] if X.ndim == 2 else 0

    def _empty_result() -> tuple[Any, ...]:
        base: list[Any] = [
            np.zeros((0, d), dtype=float),
            {ps: np.zeros(0, dtype=float) for ps in phase_sensors},
            np.zeros(0, dtype=float),
            {ms: np.zeros(0, dtype=float) for ms in metered_power},
        ]
        if return_timestamps:
            base.append(np.zeros(0, dtype=float))
        if return_endpoints:
            base.append(np.zeros((0, d), dtype=float))
            base.append(np.zeros((0, d), dtype=float))
        if return_noise:
            base.append({ps: np.zeros(0, dtype=float) for ps in phase_sensors})
            base.append(np.zeros(0, dtype=float))
        return tuple(base)

    if n < 3 or d == 0:
        return _empty_result()

    # Auto-adapt plateau look window to the meter's true reporting cadence
    # (e.g. 1s clamp vs 15s P1 meter vs 60s Emporia Vue 1MIN). Keep
    # `group_window_s` fixed (15s) so distinct consecutive ticks on slow meters
    # (e.g. dt = 60s) are never collapsed together into one cluster.
    sensor_period_s = estimate_sensor_period_s(t)
    dt_steps = np.diff(t)
    pos_dt = dt_steps[dt_steps > 0]
    median_dt = float(np.median(pos_dt)) if len(pos_dt) > 0 else 0.0
    eff_look_window_s = max(look_window_s, min(240.0, 2.5 * max(sensor_period_s, median_dt)))

    # Identify row indices where any device changed meaningfully
    dX_raw = np.abs(np.diff(X, axis=0))
    change_idxs = np.where(np.max(dX_raw, axis=1) >= min_dx)[0] + 1

    # Merge nearby transitions into single event clusters
    clusters: list[tuple[int, int]] = []
    for idx in change_idxs:
        if not clusters or (t[idx] - t[clusters[-1][1]]) > group_window_s:
            clusters.append((int(idx), int(idx)))
        else:
            clusters[-1] = (clusters[-1][0], int(idx))

    def _plateau_spread(vals: np.ndarray) -> float | None:
        if len(vals) < 2:
            # Single-sample plateau: uncertainty is filled from the channel's observed
            # multi-sample spread below so noisy/slow meters never overweight 1-sample rows.
            return None
        med = float(np.median(vals))
        return 1.4826 * float(np.median(np.abs(vals - med)))

    rows_dX: list[np.ndarray] = []
    rows_x_pre: list[np.ndarray] = []
    rows_x_post: list[np.ndarray] = []
    rows_dtot: list[float] = []
    rows_t: list[float] = []
    rows_dph: dict[str, list[float]] = {ps: [] for ps in phase_sensors}
    rows_dm: dict[str, list[float]] = {ms: [] for ms in metered_power}
    rows_nph_raw: dict[str, list[tuple[float | None, float | None]]] = {ps: [] for ps in phase_sensors}
    rows_ntot_raw: list[tuple[float | None, float | None]] = []

    for c_idx, (i_start, i_end) in enumerate(clusters):
        prev_bound = clusters[c_idx - 1][1] if c_idx > 0 else 0
        next_bound = clusters[c_idx + 1][0] if c_idx + 1 < len(clusters) else n
        t_before_lo = t[i_start] - eff_look_window_s
        t_after_hi = t[i_end] + eff_look_window_s
        # Strictly clamp pre/post to stay inside the stationary plateau between
        # adjacent transitions so short ON/OFF toggles never average ON and OFF together!
        pre_idx = np.arange(prev_bound, i_start)
        pre = pre_idx[t[pre_idx] >= t_before_lo] if len(pre_idx) > 0 else pre_idx
        if len(pre) == 0 and len(pre_idx) > 0 and (t[i_start] - t[pre_idx[-1]]) <= 600.0:
            # Report-on-change meter was steady before the toggle: use the last ZOH sample
            pre = pre_idx[-1:]
        post_idx = np.arange(i_end, next_bound)
        post = post_idx[t[post_idx] <= t_after_hi] if len(post_idx) > 0 else post_idx
        if len(pre) == 0 or len(post) == 0:
            continue
        x_pre_i = X[pre[-1]]
        x_post_i = X[post[0]]
        dX_i = x_post_i - x_pre_i
        if np.max(np.abs(dX_i)) < min_dx:
            continue
        rows_dX.append(dX_i)
        rows_x_pre.append(x_pre_i)
        rows_x_post.append(x_post_i)
        rows_t.append(float(0.5 * (t[i_start] + t[i_end])))
        rows_dtot.append(float(np.median(y_total[post]) - np.median(y_total[pre])))
        if return_noise:
            rows_ntot_raw.append((_plateau_spread(y_total[pre]), _plateau_spread(y_total[post])))
        for ps in phase_sensors:
            if ps in y_phases and len(y_phases[ps]) == n:
                rows_dph[ps].append(float(np.median(y_phases[ps][post]) - np.median(y_phases[ps][pre])))
                if return_noise:
                    rows_nph_raw[ps].append((_plateau_spread(y_phases[ps][pre]), _plateau_spread(y_phases[ps][post])))
        for ms, arr in metered_power.items():
            if len(arr) == n:
                rows_dm[ms].append(float(np.median(arr[post]) - np.median(arr[pre])))

    if not rows_dX:
        return _empty_result()

    def _resolve_noise_vars(pairs: list[tuple[float | None, float | None]]) -> list[float]:
        if not pairs:
            return []
        obs = [s for pair in pairs for s in pair if s is not None]
        fallback = max(15.0, 1.5 * float(np.median(obs))) if obs else 15.0
        return [
            (s0 if s0 is not None else fallback) ** 2 + (s1 if s1 is not None else fallback) ** 2
            for s0, s1 in pairs
        ]

    rows_ntot = _resolve_noise_vars(rows_ntot_raw) if return_noise else []
    rows_nph = {
        ps: _resolve_noise_vars(v) if return_noise else []
        for ps, v in rows_nph_raw.items()
    }

    # Cap to the most recent `max_transitions` events (default 20,000) to bound fit time & memory
    if max_transitions > 0 and len(rows_dX) > max_transitions:
        sl = slice(-max_transitions, None)
        rows_dX = rows_dX[sl]
        rows_dtot = rows_dtot[sl]
        rows_t = rows_t[sl]
        rows_x_pre = rows_x_pre[sl]
        rows_x_post = rows_x_post[sl]
        rows_ntot = rows_ntot[sl]
        rows_dph = {ps: v[sl] for ps, v in rows_dph.items()}
        rows_dm = {ms: v[sl] for ms, v in rows_dm.items()}
        rows_nph = {ps: v[sl] for ps, v in rows_nph.items()}

    out: list[Any] = [
        np.vstack(rows_dX),
        {ps: np.asarray(v, dtype=float) for ps, v in rows_dph.items()},
        np.asarray(rows_dtot, dtype=float),
        {ms: np.asarray(v, dtype=float) for ms, v in rows_dm.items()},
    ]
    if return_timestamps:
        out.append(np.asarray(rows_t, dtype=float))
    if return_endpoints:
        out.append(np.vstack(rows_x_pre))
        out.append(np.vstack(rows_x_post))
    if return_noise:
        out.append({ps: np.asarray(v, dtype=float) for ps, v in rows_nph.items()})
        out.append(np.asarray(rows_ntot, dtype=float))
    return tuple(out)

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) == 0:
        return {"rmse_w": 0.0, "mae_w": 0.0, "r2": 0.0}
    resid = y_true - y_pred
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 0.0
    return {
        "rmse_w": round(rmse, 2),
        "mae_w": round(mae, 2),
        "r2": round(r2, 4),
    }

def _estimate_stationary_noise(X: np.ndarray, y: np.ndarray) -> float:
    """Estimate short-term meter noise sigma (W) from consecutive stationary rows.

    Uses `1.4826 * median(|diff(y)|) / sqrt(2)` across consecutive rows where no
    device changed state, giving a noise floor completely uncontaminated by
    dimmable-light brightness changes or slow baseline drift.
    """
    if len(y) < 6:
        return 0.0
    dy = np.abs(np.diff(y))
    if X.ndim == 2 and X.shape[1] > 0 and len(X) == len(y):
        same = np.all(np.abs(np.diff(X, axis=0)) < 0.05, axis=1)
        dy = dy[same]
    if len(dy) < 5:
        return 0.0
    return 1.4826 * float(np.median(dy)) / math.sqrt(2.0)

def estimate_upper_tail_100w(
    residuals: np.ndarray,
    w_init: float,
    bg_noise_sigma: float,
    upper_sigma: float = 1.0,
) -> tuple[float, dict[str, Any]]:
    """Estimate 100%-brightness wattage for an unrecorded-brightness dimmer.

    When HA omits `brightness` from recorder history, a dimmed light's observed
    power jumps span `[min_dim_w, full_bright_w]`, causing standard NNLS to learn
    its *average* dimmed draw instead of its 100%-brightness draw.

    This estimator recovers the 100%-brightness wattage without inflating on
    meter noise or unmetered appliance spikes:
      1. Drops gross negative noise and extreme positive spikes (e.g. a microwave
         or kettle starting during the same window) using Tukey's outer fence
         `Q3 + 3 * max(IQR, 2*noise, 0.25*scale)`.
      2. Applies a noise gate: only lifts above `w_init` when cleaned residual
         std meaningfully exceeds the phase background noise floor
         (`sd > max(1.5 * noise_floor, 4.0)`), so constant-brightness dimmable
         lights are not biased upward by random meter jitter.
      3. Ignores lower-brightness measurements below `upper_sigma` standard
         deviations from the upper plateau (`max(mean, p95 - upper_sigma * sd)`)
         and returns the median of the remaining full-brightness cluster (never
         below `w_init`).
    """
    r = np.asarray(residuals, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 3 or upper_sigma <= 0.0:
        return float(w_init), {"reason": "skipped", "n": int(len(r))}

    noise_floor = max(float(bg_noise_sigma), 2.0)
    r_filt = r[r >= -3.0 * max(noise_floor, 5.0)]
    if len(r_filt) < 3:
        return float(w_init), {"reason": "too_few_nonneg", "n": int(len(r_filt))}

    q25, med, q75 = np.percentile(r_filt, [25, 50, 75])
    iqr = float(q75 - q25)
    fence_scale = max(iqr, 2.0 * noise_floor, 0.25 * max(float(med), float(w_init), 10.0))
    upper_fence = float(q75) + 3.0 * fence_scale
    r_clean = r_filt[r_filt <= upper_fence]
    trimmed = int(len(r_filt) - len(r_clean))
    if len(r_clean) < 3:
        return float(w_init), {"reason": "too_few_clean", "n": int(len(r_clean)), "trimmed": trimmed}

    mu = float(np.mean(r_clean))
    sd = float(np.std(r_clean, ddof=1))
    if sd <= max(1.5 * noise_floor, 4.0):
        return float(w_init), {
            "reason": "within_noise",
            "n": int(len(r_clean)),
            "trimmed": trimmed,
            "mu": round(mu, 1),
            "sd": round(sd, 1),
            "noise_floor": round(noise_floor, 1),
        }

    top_ref = float(np.percentile(r_clean, 95))
    thresh = max(mu, top_ref - float(upper_sigma) * sd)
    hi = r_clean[r_clean >= thresh]
    est = float(np.median(hi)) if len(hi) > 0 else top_ref
    est = max(float(w_init), est)
    return est, {
        "reason": "adjusted",
        "n": int(len(r_clean)),
        "n_hi": int(len(hi)),
        "trimmed": trimmed,
        "mu": round(mu, 1),
        "sd": round(sd, 1),
        "thresh": round(thresh, 1),
    }

def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Return the weighted median of `values` with non-negative `weights`."""
    if len(values) == 0:
        return 0.0
    order = np.argsort(values)
    v = values[order]
    w = np.maximum(0.0, weights[order])
    total_w = float(np.sum(w))
    if total_w <= 1e-12:
        return float(np.median(v))
    cdf = np.cumsum(w) / total_w
    idx = int(np.searchsorted(cdf, 0.5))
    return float(v[min(idx, len(v) - 1)])


def _refine_thermostatic_loads(
    ts_m: np.ndarray,
    X_m: np.ndarray,
    dX_m: np.ndarray,
    yp_resid_map: dict[str, np.ndarray],
    dph_resid_map: dict[str, np.ndarray],
    ytot_res: np.ndarray,
    dtot_res: np.ndarray,
    p_weights: dict[str, np.ndarray],
    w_tot_m: np.ndarray,
    present_phases: list[str],
    groups: list[FeatureGroup],
    *,
    min_peak_watts: float = 150.0,
    min_transitions_each: int = 3,
    local_bg_window_s: float = 600.0,
    min_episode_s: float = 60.0,
    max_step_dt_s: float = 3600.0,
) -> dict[int, dict[str, Any]]:
    """Detect thermostatic / duty-cycled switches and refine their average wattage.

    Internally thermostated appliances controlled by a binary HA switch (e.g.
    coffee/espresso machines, towel warmers, irons, boilers) draw full heating-element
    power right on turn-ON (so delta regression learns `w_peak`, e.g. 1,400 W), then
    cycle ON/OFF internally while the switch stays ON (average e.g. 400 W).

    Stage 1 detects these devices via ON vs OFF transition asymmetry (`med_on >= 150 W`,
    `med_off < 0.45 * med_on`, and `>= 50%` of turn-OFFs occurring while idle).
    Stage 2 clamps all other learned devices, subtracts each ON episode's local pre/post
    background baseline (on the device's dominant AC phase when multi-phase), and
    computes the duration-weighted median excess power bounded to `[0, w_peak]`.

    Mutates `p_weights` and `w_tot_m` in place (including baseline intercepts) and
    returns `{feature_idx: {"peak_watts", "duty_cycle", "episodes", "episode_var"}}`.
    """
    n_m, n_feat = X_m.shape
    if n_feat == 0 or n_m < 10 or len(dX_m) < 2 * min_transitions_each:
        return {}

    has_all_phases = len(p_weights) == len(present_phases) and len(present_phases) > 0

    # Gather all non-light, non-dimmable binary candidates with >= min_transitions_each
    # ON and OFF transitions. Evaluate even when Stage 1 `w_tot_j` collapsed toward 0 W
    # (which happens if Tukey IRLS locked onto quiet 0 W idle turn-OFFs instead of
    # noisier +1,400 W boiler turn-ONs!).
    cand_order: list[tuple[float, int, np.ndarray, np.ndarray]] = []
    for j, grp in enumerate(groups):
        if grp.brightness_members or grp.unrecorded_brightness:
            continue
        if grp.members and all(str(m).startswith("light.") for m in grp.members):
            continue
        on_mask = dX_m[:, j] >= 0.85
        off_mask = dX_m[:, j] <= -0.85
        if int(np.sum(on_mask)) < min_transitions_each or int(np.sum(off_mask)) < min_transitions_each:
            continue
        w_tot_j = (
            sum(float(p_weights[ps][j + 1]) for ps in present_phases)
            if has_all_phases
            else float(w_tot_m[j + 1])
        )
        # Quick turn-ON magnitude estimate on total residual so collapsed-to-zero
        # thermostatic heaters are still included and sorted by true heating power.
        est_on_tot = 0.0
        if len(dtot_res) == len(dX_m):
            w_t_vec = w_tot_m[1:]
            d_other_t = (dX_m @ w_t_vec) - (dX_m[:, j] * float(w_t_vec[j]))
            est_on_tot = float(np.median((dtot_res[on_mask] - d_other_t[on_mask]) / np.maximum(dX_m[on_mask, j], 0.85)))
        score_w = max(w_tot_j, est_on_tot)
        if score_w >= min_peak_watts:
            cand_order.append((score_w, j, on_mask, off_mask))
    cand_order.sort(key=lambda kv: -kv[0])

    thermo_info: dict[int, dict[str, Any]] = {}
    any_updated = False

    for _score_w, j, on_mask, off_mask in cand_order:
        w_delta_tot = (
            sum(float(p_weights[ps][j + 1]) for ps in present_phases)
            if has_all_phases
            else float(w_tot_m[j + 1])
        )
        stage1_collapsed = w_delta_tot < min_peak_watts

        # Pick the cleanest residual channel: dominant phase if single-phase, else total.
        use_phase: str | None = None
        med_on_by_phase: dict[str, float] = {}
        pos_on_sum = 0.0
        if has_all_phases:
            if not stage1_collapsed:
                top_ps = max(present_phases, key=lambda ps: float(p_weights[ps][j + 1]))
                top_w = float(p_weights[top_ps][j + 1])
                if top_w >= 0.85 * w_delta_tot and top_ps in yp_resid_map and top_ps in dph_resid_map:
                    use_phase = top_ps
            else:
                # Stage 1 collapsed toward 0 W: locate phase(s) from turn-ON steps directly
                for ps in present_phases:
                    if ps not in dph_resid_map or len(dph_resid_map[ps]) != len(dX_m):
                        continue
                    w_ps_vec = p_weights[ps][1:]
                    d_oth_ps = (dX_m @ w_ps_vec) - (dX_m[:, j] * float(w_ps_vec[j]))
                    steps_ps = (dph_resid_map[ps][on_mask] - d_oth_ps[on_mask]) / np.maximum(dX_m[on_mask, j], 0.85)
                    med_on_by_phase[ps] = float(np.median(steps_ps))
                pos_on_sum = sum(max(0.0, v) for v in med_on_by_phase.values())
                if pos_on_sum < min_peak_watts:
                    continue
                top_ps = max(med_on_by_phase, key=lambda ps: med_on_by_phase[ps])
                if med_on_by_phase[top_ps] >= 0.70 * pos_on_sum and med_on_by_phase[top_ps] >= min_peak_watts and top_ps in yp_resid_map:
                    use_phase = top_ps

        if use_phase is not None:
            ch_y = yp_resid_map[use_phase]
            ch_d = dph_resid_map[use_phase]
            ch_w = p_weights[use_phase][1:]
            ch_w_j = float(ch_w[j])
        else:
            ch_y = ytot_res
            ch_d = dtot_res
            ch_w = w_tot_m[1:]
            ch_w_j = float(ch_w[j])

        if len(ch_d) != len(dX_m):
            continue

        # 1. Transition asymmetry check (ON step vs OFF drop on partial delta residuals)
        d_other = (dX_m @ ch_w) - (dX_m[:, j] * ch_w_j)
        d_part = ch_d - d_other
        steps_on = d_part[on_mask] / np.maximum(dX_m[on_mask, j], 0.85)
        drops_off = -d_part[off_mask] / np.maximum(-dX_m[off_mask, j], 0.85)
        med_on = float(np.median(steps_on))
        med_off = float(np.median(drops_off))
        if med_on < min_peak_watts:
            continue
        # Require consistent turn-ON heating steps (prevents random coincidences from
        # triggering recovery when Stage 1 collapsed toward 0 W)
        frac_strong_on = float(np.mean(steps_on >= max(0.50 * med_on, 0.50 * min_peak_watts)))
        if frac_strong_on < 0.65:
            continue
        frac_idle_off = float(np.mean(drops_off < 0.45 * med_on))
        has_off_asymmetry = med_off < 0.45 * med_on and frac_idle_off >= 0.50
        peak_ch = max(ch_w_j, med_on)

        # 2. Local-baseline time-weighted episode integration (clamping all other fitted loads)
        r_ch = ch_y - ((X_m @ ch_w) - (X_m[:, j] * ch_w_j))
        x_on = X_m[:, j] >= 0.85
        x_off = X_m[:, j] < 0.10
        off_vals = r_ch[x_off]
        b_global = max(0.0, float(np.median(off_vals))) if len(off_vals) > 0 else 0.0

        ep_watts: list[float] = []
        ep_durs: list[float] = []
        ep_idle_fracs: list[float] = []
        idx = 0
        while idx < n_m:
            if not x_on[idx]:
                idx += 1
                continue
            i0 = idx
            while idx < n_m and x_on[idx]:
                idx += 1
            i1 = idx - 1  # inclusive end of ON run

            t_on = float(ts_m[i0])
            t_off = float(ts_m[i1 + 1]) if (i1 + 1) < n_m else float(ts_m[i1])
            ep_span = t_off - t_on
            if ep_span < min_episode_s:
                continue

            # Pre-ON and post-OFF local steady background windows
            pre_mask = x_off[:i0] & (ts_m[:i0] >= (t_on - local_bg_window_s)) & (ts_m[:i0] < t_on)
            b_pre = float(np.median(r_ch[:i0][pre_mask])) if np.any(pre_mask) else None
            if (i1 + 1) < n_m:
                post_slice_off = x_off[i1 + 1 :]
                post_slice_t = ts_m[i1 + 1 :]
                post_mask = post_slice_off & (post_slice_t >= t_off) & (post_slice_t <= (t_off + local_bg_window_s))
                b_post = float(np.median(r_ch[i1 + 1 :][post_mask])) if np.any(post_mask) else None
            else:
                b_post = None

            ep_t = ts_m[i0 : i1 + 1]
            ep_r = r_ch[i0 : i1 + 1]
            if b_pre is not None and b_post is not None:
                frac = np.clip((ep_t - t_on) / max(ep_span, 1.0), 0.0, 1.0)
                b_loc = b_pre + (b_post - b_pre) * frac
            elif b_pre is not None:
                b_loc = np.full(len(ep_t), b_pre, dtype=float)
            elif b_post is not None:
                b_loc = np.full(len(ep_t), b_post, dtype=float)
            else:
                b_loc = np.full(len(ep_t), b_global, dtype=float)

            # ZOH interval durations inside the episode (capped against recorder outages)
            t_next = np.empty(len(ep_t), dtype=float)
            if len(ep_t) > 1:
                t_next[:-1] = ep_t[1:]
            t_next[-1] = t_off
            dts = np.clip(t_next - ep_t, 0.0, max_step_dt_s)
            total_dt = float(np.sum(dts))
            if total_dt < min_episode_s:
                continue

            # Cap per-sample excess to 1.15 * peak so unmonitored ovens/kettles can't blow up mean
            raw_excess = ep_r - b_loc
            idle_dt = float(np.sum(dts[raw_excess < 0.25 * peak_ch]))
            excess = np.clip(raw_excess, 0.0, 1.15 * peak_ch)
            w_ep = min(peak_ch, float(np.sum(excess * dts) / total_dt))
            ep_watts.append(w_ep)
            ep_durs.append(total_dt)
            ep_idle_fracs.append(idle_dt / total_dt)

        total_on_s = float(np.sum(ep_durs)) if ep_durs else 0.0
        if len(ep_watts) < 2 or total_on_s < 300.0:
            continue

        ew_arr = np.asarray(ep_watts, dtype=float)
        ed_arr = np.asarray(ep_durs, dtype=float)
        ei_arr = np.asarray(ep_idle_fracs, dtype=float)
        w_avg_ch = _weighted_median(ew_arr, ed_arr)
        idle_frac_on = _weighted_median(ei_arr, ed_arr)
        duty_vs_peak = w_avg_ch / peak_ch

        # Trigger via EITHER:
        # (A) clear ON/OFF transition asymmetry (idle at most turn-OFFs) with duty < 0.85, OR
        # (B) strong sustained intra-episode cycling (>=3 episodes, >=30 min total ON,
        #     >=35% of ON duration spent idle at <25% of peak, duty <= 0.75) — catches
        #     appliances like espresso machines even when turned off right after a brew cycle.
        has_sustained_cycling = (
            len(ep_watts) >= 3
            and total_on_s >= 1800.0
            and idle_frac_on >= 0.35
            and duty_vs_peak <= 0.75
        )
        if not ((has_off_asymmetry and duty_vs_peak < 0.85) or has_sustained_cycling):
            continue

        duty_vs_peak = max(0.03, min(0.85, duty_vs_peak))
        w_target_ch = peak_ch * duty_vs_peak

        # Update phase weights and total weight cleanly (safe even when Stage 1 collapsed to 0 W)
        if has_all_phases:
            if not stage1_collapsed and w_delta_tot > 1e-6:
                phase_share = (float(p_weights[use_phase][j + 1]) / w_delta_tot) if use_phase is not None else 1.0
                scale_to_tot = 1.0 / max(phase_share, 0.5)
                w_target_tot = w_target_ch * scale_to_tot
                for ps in present_phases:
                    share_ps = float(p_weights[ps][j + 1]) / w_delta_tot
                    p_weights[ps][j + 1] = w_target_tot * share_ps
            elif use_phase is not None:
                scale_to_tot = 1.0
                w_target_tot = w_target_ch
                for ps in present_phases:
                    p_weights[ps][j + 1] = w_target_tot if ps == use_phase else 0.0
            else:
                scale_to_tot = 1.0
                w_target_tot = w_target_ch
                active_on = {
                    ps: max(0.0, med_on_by_phase.get(ps, 0.0))
                    for ps in present_phases
                    if med_on_by_phase.get(ps, 0.0) >= 0.15 * max(pos_on_sum, 1.0)
                }
                act_sum = sum(active_on.values())
                for ps in present_phases:
                    if act_sum > 1e-6:
                        p_weights[ps][j + 1] = w_target_tot * (active_on.get(ps, 0.0) / act_sum)
                    else:
                        p_weights[ps][j + 1] = w_target_tot / len(present_phases)
            # Keep direct total weight strictly synchronized with sum of phase weights
            w_tot_m[j + 1] = sum(float(p_weights[ps][j + 1]) for ps in present_phases)
        else:
            scale_to_tot = 1.0
            w_tot_m[j + 1] = w_target_ch

        # Estimate empirical uncertainty across episodes (scaled back to total watts)
        peak_tot = max(w_delta_tot, peak_ch * scale_to_tot)
        ep_tot = ew_arr * scale_to_tot
        w_norm = ed_arr / max(float(np.sum(ed_arr)), 1e-9)
        ep_mean = float(np.sum(w_norm * ep_tot))
        ep_var = float(np.sum(w_norm * ((ep_tot - ep_mean) ** 2))) / max(1, len(ep_tot) - 1)
        thermo_info[j] = {
            "peak_watts": round(peak_tot, 1),
            "duty_cycle": round(duty_vs_peak, 3),
            "episodes": len(ep_tot),
            "episode_var": round(min(1e6, max(4.0, ep_var)), 2),
        }
        any_updated = True

    if any_updated:
        if has_all_phases:
            for ps in present_phases:
                if ps in yp_resid_map:
                    p_weights[ps][0] = max(
                        0.0, float(np.median(yp_resid_map[ps] - (X_m @ p_weights[ps][1:])))
                    )
        w_tot_m[0] = max(0.0, float(np.median(ytot_res - (X_m @ w_tot_m[1:]))))

    delayed_info = _refine_delayed_start_loads(
        ts_m,
        X_m,
        yp_resid_map,
        ytot_res,
        p_weights,
        w_tot_m,
        present_phases,
        groups,
        already_refined=set(thermo_info.keys()),
    )
    if delayed_info:
        thermo_info.update(delayed_info)

    return thermo_info


def _refine_delayed_start_loads(
    ts_m: np.ndarray,
    X_m: np.ndarray,
    yp_resid_map: dict[str, np.ndarray],
    ytot_res: np.ndarray,
    p_weights: dict[str, np.ndarray],
    w_tot_m: np.ndarray,
    present_phases: list[str],
    groups: list[FeatureGroup],
    already_refined: set[int] | None = None,
    min_episodes: int = 3,
    min_episode_s: float = 120.0,
    skip_s: float = 50.0,
    post_skip_s: float = 60.0,
    bg_window_s: float = 180.0,
    fallback_bg_window_s: float = 600.0,
    min_settled_watts: float = 40.0,
    min_z: float = 4.5,
    min_consistency: float = 0.70,
    max_step_dt_s: float = 3600.0,
) -> dict[int, dict[str, Any]]:
    """Recover non-light loads whose power lags or ramps after HA turns them ON.

    Compressors, inverter A/Cs, heat pumps, and dehumidifiers frequently wait
    15–90 s after HA switches them `on` before drawing load (or ramp slowly),
    so Stage 1 delta regression right around the toggle sees ~0 W.

    For each non-light binary feature not already refined as immediate-peak
    thermostatic, this pass evaluates each channel independently over the
    settled mid-run window `[t_on + skip_s, t_off]` against local pre-ON and
    post-shutdown (`t_off + post_skip_s`) baselines. A channel is accepted only
    when signed excess power is statistically clear (`med >= 40 W`, `z >= 4.5`,
    `consistency >= 70%` across `>= 3` episodes) AND substantially larger than
    Stage 1's delta estimate (`w_delta < 0.70 * w_settled`, gap `>= 40 W`),
    preserving instant-step switches untouched.
    """
    n_m, n_feat = X_m.shape
    if n_feat == 0 or n_m < 10:
        return {}

    has_all_phases = len(p_weights) == len(present_phases) and len(present_phases) > 0
    eval_channels: list[tuple[str | None, np.ndarray, np.ndarray]] = []
    if has_all_phases:
        for ps in present_phases:
            if ps in yp_resid_map and ps in p_weights:
                eval_channels.append((ps, yp_resid_map[ps], p_weights[ps][1:]))
    if not eval_channels:
        eval_channels = [(None, ytot_res, w_tot_m[1:])]

    skip_set = set(already_refined or ())
    delayed_info: dict[int, dict[str, Any]] = {}
    any_updated = False

    for j, grp in enumerate(groups):
        if j in skip_set:
            continue
        if grp.brightness_members or grp.unrecorded_brightness:
            continue
        if grp.members and all(str(m).startswith("light.") for m in grp.members):
            continue

        x_on = X_m[:, j] >= 0.85
        x_off = X_m[:, j] < 0.10

        # Extract contiguous ON episodes with their bounding next-ON timestamps
        raw_eps: list[tuple[int, int, float, float]] = []
        idx = 0
        while idx < n_m:
            if not x_on[idx]:
                idx += 1
                continue
            i0 = idx
            while idx < n_m and x_on[idx]:
                idx += 1
            i1 = idx - 1
            t_on = float(ts_m[i0])
            t_off = float(ts_m[i1 + 1]) if (i1 + 1) < n_m else float(ts_m[i1])
            if (t_off - t_on) >= min_episode_s:
                raw_eps.append((i0, i1, t_on, t_off))

        if len(raw_eps) < min_episodes:
            continue

        involved: list[tuple[str | None, float, float, float, int]] = []
        for ch_key, ch_y, ch_w in eval_channels:
            ch_w_j = float(ch_w[j])
            r_ch = ch_y - ((X_m @ ch_w) - (X_m[:, j] * ch_w_j))
            off_vals = r_ch[x_off]
            b_global = max(0.0, float(np.median(off_vals))) if len(off_vals) > 0 else 0.0

            ep_diffs: list[float] = []
            ep_peaks: list[float] = []
            ep_durs: list[float] = []
            for ep_idx, (i0, i1, t_on, t_off) in enumerate(raw_eps):
                ep_span = t_off - t_on
                eff_skip = min(skip_s, 0.30 * ep_span)
                t_settle = t_on + eff_skip

                # Pre-ON local baseline (prefer tight 180s window, fallback 600s)
                pre_t = ts_m[:i0]
                pre_off = x_off[:i0]
                pre_mask = pre_off & (pre_t >= (t_on - bg_window_s)) & (pre_t < (t_on - 1.0))
                if not np.any(pre_mask):
                    pre_mask = pre_off & (pre_t >= (t_on - fallback_bg_window_s)) & (pre_t < (t_on - 1.0))
                b_pre = float(np.median(r_ch[:i0][pre_mask])) if np.any(pre_mask) else None

                # Post-OFF baseline skipping shutdown lag (`t_off + post_skip_s`) and stopping before next ON
                b_post: float | None = None
                if (i1 + 1) < n_m:
                    next_on_t = raw_eps[ep_idx + 1][2] if (ep_idx + 1) < len(raw_eps) else float("inf")
                    post_lo = t_off + post_skip_s
                    post_hi = min(next_on_t - 1.0, post_lo + bg_window_s)
                    if post_hi > post_lo + 10.0:
                        post_t = ts_m[i1 + 1 :]
                        post_off = x_off[i1 + 1 :]
                        post_mask = post_off & (post_t >= post_lo) & (post_t <= post_hi)
                        if np.any(post_mask):
                            b_post = float(np.median(r_ch[i1 + 1 :][post_mask]))

                ep_t = ts_m[i0 : i1 + 1]
                ep_r = r_ch[i0 : i1 + 1]
                t_next = np.empty(len(ep_t), dtype=float)
                if len(ep_t) > 1:
                    t_next[:-1] = ep_t[1:]
                t_next[-1] = t_off
                dts_full = np.clip(t_next - ep_t, 0.0, max_step_dt_s)

                # Keep samples strictly in the settled post-startup region
                settled_mask = ep_t >= t_settle
                if not np.any(settled_mask):
                    continue
                st_t = ep_t[settled_mask]
                st_r = ep_r[settled_mask]
                st_dt = dts_full[settled_mask]
                settled_dur = float(np.sum(st_dt))
                if settled_dur < 30.0:
                    continue

                if b_pre is not None and b_post is not None:
                    frac = np.clip((st_t - t_on) / max(ep_span, 1.0), 0.0, 1.0)
                    b_loc = b_pre + (b_post - b_pre) * frac
                elif b_pre is not None:
                    b_loc = np.full(len(st_t), b_pre, dtype=float)
                elif b_post is not None:
                    b_loc = np.full(len(st_t), b_post, dtype=float)
                else:
                    b_loc = np.full(len(st_t), b_global, dtype=float)

                signed_excess = st_r - b_loc
                w_ep = float(np.sum(signed_excess * st_dt) / settled_dur)
                ep_diffs.append(w_ep)
                ep_peaks.append(float(np.percentile(signed_excess, 90)))
                ep_durs.append(settled_dur)

            if len(ep_diffs) < min_episodes or float(np.sum(ep_durs)) < 180.0:
                continue

            diff_arr = np.asarray(ep_diffs, dtype=float)
            dur_arr = np.asarray(ep_durs, dtype=float)
            med = float(np.median(diff_arr))
            if med < min_settled_watts:
                continue
            scatter = 1.4826 * float(np.median(np.abs(diff_arr - med)))
            se = 1.25 * max(scatter, 2.0) / math.sqrt(len(diff_arr))
            z_score = med / se
            consistency = float(np.mean(diff_arr >= 0.50 * med))
            if z_score < min_z or consistency < min_consistency:
                continue

            w_ch_est = max(0.0, _weighted_median(np.maximum(0.0, diff_arr), dur_arr))
            peak_ch = max(w_ch_est, float(np.median(ep_peaks)))
            w_norm = dur_arr / max(float(np.sum(dur_arr)), 1e-9)
            ep_mean = float(np.sum(w_norm * diff_arr))
            ep_var = float(np.sum(w_norm * ((diff_arr - ep_mean) ** 2))) / max(1, len(diff_arr) - 1)
            involved.append((ch_key, w_ch_est, peak_ch, ep_var, len(diff_arr)))

        if not involved:
            continue

        w_settled_tot = sum(item[1] for item in involved)
        w_delta_tot = (
            sum(float(p_weights[ps][j + 1]) for ps in present_phases)
            if has_all_phases
            else float(w_tot_m[j + 1])
        )
        # Only override Stage 1 when delta regression clearly missed a delayed/ramping load
        if w_delta_tot >= 0.70 * w_settled_tot or (w_settled_tot - w_delta_tot) < min_settled_watts:
            continue

        if has_all_phases:
            inv_map = {ch_key: w_est for ch_key, w_est, *_ in involved if ch_key is not None}
            for ps in present_phases:
                p_weights[ps][j + 1] = float(inv_map.get(ps, 0.0))
            w_tot_m[j + 1] = sum(float(p_weights[ps][j + 1]) for ps in present_phases)
        else:
            w_tot_m[j + 1] = w_settled_tot

        peak_tot = max(w_settled_tot, sum(item[2] for item in involved))
        ep_var_tot = sum(item[3] for item in involved)
        duty = min(1.0, max(0.05, w_settled_tot / max(peak_tot, 1.0)))
        delayed_info[j] = {
            "thermostatic": duty < 0.85,
            "delayed_start": True,
            "peak_watts": round(peak_tot, 1),
            "duty_cycle": round(duty, 3),
            "episodes": min(item[4] for item in involved),
            "episode_var": round(min(1e6, max(4.0, ep_var_tot)), 2),
        }
        any_updated = True

    if any_updated:
        if has_all_phases:
            for ps in present_phases:
                if ps in yp_resid_map:
                    p_weights[ps][0] = max(
                        0.0, float(np.median(yp_resid_map[ps] - (X_m @ p_weights[ps][1:])))
                    )
        w_tot_m[0] = max(0.0, float(np.median(ytot_res - (X_m @ w_tot_m[1:]))))

    return delayed_info


def fit_nnls_model(
    X_feat: np.ndarray,
    groups: list[FeatureGroup],
    y_phases: dict[str, np.ndarray],
    y_total: np.ndarray,
    phase_sensors: list[str],
    ridge: float = 0.01,
    test_fraction: float = 0.2,
    metered_power: dict[str, np.ndarray] | None = None,
    min_metered_std: float = 5.0,
    regression: str = "level",
    timestamps: np.ndarray | None = None,
    min_multiphase_watts: float = 500.0,
    half_life_hours: float = 0.0,
    embargo_seconds: float = 0.0,
    seed: int | None = None,
    split_masks: tuple[np.ndarray, np.ndarray] | None = None,
    skip_full_refit: bool = False,
    return_predictions: bool = False,
    dimmer_upper_sigma: float = 1.0,
    dark_loads: list[dict[str, Any]] | None = None,
    virtual_phase_residuals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit per-phase + total NNLS models with chronological block train/test split.

    Fitting Modes
    -------------
    - `regression="level"`: fits raw power levels `P_p(t) = b_p + sum w * x(t)`.
    - `regression="delta"`: fits step changes `ΔP_p = sum w * Δx` across actual
      device transitions (canceling slow background/time-of-day drift) using
      Huber-robust IRLS, then estimates baseline `b_p` as the median residual on
      the level series.

    Key Modeling & Robustness Mechanisms
    ------------------------------------
    1. **Delta-based, phase-sparse metered routing**:
       Continuous `metered_power` sensors are checked for variance strictly on
       the active training mask (`std > min_metered_std`, default 5 W). In
       `delta` mode, active meters are routed across phases via Huber-robust
       NNLS on first-differences at actual meter transitions (`|ΔM| >= 5 W`,
       falling back to level-mode NNLS when too few meter changes exist).
       Weights are conservation-capped (`sum_p w_{k,p} <= 1.05`) and snapped to
       a single phase when peak draw `< min_multiphase_watts` or one phase
       dominates (`>= 55%` and `>= 2x` runner-up), or capped to 2 paired
       breakers on per-circuit monitors (`> 3` channels). Quiet/flat meters
       receive an equal conservation split (`1 / n_phases`).
    2. **Plateau-noise inverse-variance weighting**:
       In `delta` mode, `build_transition_dataset(..., return_noise=True)`
       measures robust pre- and post-transition plateau spread (`s_pre² + s_post²`,
       with a 15 W uncertainty penalty for 1-sample plateaus). Each transition is
       weighted by `1 / (10² + s_pre² + s_post²)` (mean-normalized to 1.0 and
       multiplied with optional exponential recency weights `half_life_hours`)
       so quiet toggles dominate over toggles during noisy unmonitored loads.
    3. **Single-phase / 2-breaker sparsity + constrained refit**:
       After initial per-phase fitting, non-group devices under
       `min_multiphase_watts` (500 W) or overwhelmingly dominated by one phase
       are pruned to their strongest phase (and 240 V loads on per-circuit
       monitors are capped to their top 2 paired breakers). Each phase with
       pruned columns is then refit strictly on its surviving active support
       and its baseline `b_p` is recomputed—inside both the train-split fit
       (so held-out test metrics honestly evaluate the pruned model) and the
       100% full-data refit.
    4. **Unrecorded-brightness dimmer recovery**:
       For dimmable groups whose brightness was not recorded in HA history,
       `estimate_upper_tail_100w()` recovers estimated 100%-brightness wattage
       from the upper tail of partial residuals (preserving `watts_avg_observed`
       for reporting).

    Offline Benchmark (AMPds2 background + 3 metered + 10 ground-truth devices)
    ---------------------------------------------------------------------------
    Across 4,320 rows with real AMPds2 residential background noise/drift and
    5-fold blocked CV, combining (1)–(3) improved:
      - Device wattage recovery MAE: `3.34 W` -> `1.34 W` (max error `7.90 W` -> `3.63 W`)
      - Per-phase weight MAE: `1.36 W` -> `0.61 W`
      - Metered phase routing MAE: `0.1007` -> `0.0021` (e.g. 120 V dishwasher
        routed to `{a: 0.0, b: 1.004, c: 0.0}` vs `{a: 0.228, b: 0.622, c: 0.200}`)
    """
    n = len(y_total)
    n_feat = X_feat.shape[1]

    metered_power = metered_power or {}
    valid_metered = [ms for ms in sorted(metered_power.keys()) if len(metered_power[ms]) == n]
    M_all = np.column_stack([metered_power[ms] for ms in valid_metered]) if valid_metered else np.zeros((n, 0), dtype=float)
    metered_sum = np.sum(M_all, axis=1) if valid_metered else np.zeros(n, dtype=float)

    if split_masks is not None:
        train_mask, test_mask = split_masks
    else:
        train_mask, test_mask = make_block_split(
            n, test_fraction=test_fraction, timestamps=timestamps, embargo_seconds=embargo_seconds, seed=seed
        )
    split = int(np.sum(train_mask))

    present_phases = [ps for ps in phase_sensors if ps in y_phases and len(y_phases[ps]) == n]

    # Build level design matrices for device features (+ intercept)
    lvl_parts = [np.ones((n, 1), dtype=float)]
    if n_feat > 0:
        lvl_parts.append(X_feat)
    X_design_tot = np.hstack(lvl_parts)
    X_tr_tot, X_te_tot = X_design_tot[train_mask], X_design_tot[test_mask]
    y_tot_resid = y_total - metered_sum

    def _fit_on_mask(
        mask: np.ndarray,
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, dict[str, float]],
        list[str],
        np.ndarray,
        int,
        bool,
        np.ndarray,
        dict[str, Any],
    ]:
        X_m_tot = X_design_tot[mask]
        M_m = M_all[mask]
        rec_w = compute_recency_weights(
            timestamps[mask] if (timestamps is not None and len(timestamps) == n) else None,
            half_life_hours,
        )

        # Determine active vs quiet/flat metered sensors strictly on `mask` (no test leakage!)
        active_idx: list[int] = []
        quiet_idx: list[int] = []
        for mi in range(len(valid_metered)):
            if len(M_m) > 0 and float(np.std(M_m[:, mi])) > min_metered_std:
                active_idx.append(mi)
            else:
                quiet_idx.append(mi)
        active_ms = [valid_metered[i] for i in active_idx]
        quiet_ms = [valid_metered[i] for i in quiet_idx]

        # Quiet/flat meters get equal conservation split across present phases (sum = 1.0)
        n_ph = max(1, len(present_phases))
        quiet_share = (np.sum(M_all[:, quiet_idx], axis=1) / n_ph) if quiet_idx else np.zeros(n, dtype=float)

        # Estimate active metered phase routing on `mask`.
        # In delta mode, fit on windowed pre/post median step changes around meter
        # transitions (|ΔM| >= 5 W) with a ±25s skew guard when meter dt < 25s.
        # This tolerates asynchronous polling lag between smart plugs (e.g. fridge
        # plug reporting 15-20s after the 5s clamp meter) while still canceling slow
        # background drift. Falls back to level-mode NNLS if too few meter changes
        # exist or if a very slow-polling meter yields near-zero delta weight (<0.20).
        meter_weights: dict[str, dict[str, float]] = {
            ms: {ps: (1.0 / n_ph) for ps in present_phases} for ms in quiet_ms
        }
        if active_idx and present_phases:
            M_act_m = M_m[:, active_idx]
            raw_m_mat = np.zeros((len(active_idx), len(present_phases)), dtype=float)
            used_delta_meter = False
            if regression == "delta" and len(M_act_m) >= 5:
                dM_raw = np.diff(M_act_m, axis=0)
                m_chg_raw = np.where(np.max(np.abs(dM_raw), axis=1) >= 5.0)[0] + 1
                if timestamps is not None and len(m_chg_raw) >= 1:
                    t_m = timestamps[mask]
                    n_m = len(t_m)
                    dt_m_pos = np.diff(t_m)
                    dt_m_pos = dt_m_pos[dt_m_pos > 0]
                    med_dt_m = float(np.median(dt_m_pos)) if len(dt_m_pos) > 0 else 0.0
                    # Exclude ±25s around the meter jump on fast meters (e.g. 5s clamp) so
                    # async plug updates and compressor inrush settle on both sides.
                    skew_guard_s = 25.0 if med_dt_m < 25.0 else 0.0
                    look_m_s = max(90.0, 2.5 * med_dt_m)
                    grp_m_s = max(25.0, 1.1 * med_dt_m) if med_dt_m < 25.0 else 15.0

                    m_clusters: list[tuple[int, int]] = []
                    for idx_c in m_chg_raw:
                        if not m_clusters or (t_m[idx_c] - t_m[m_clusters[-1][1]]) > grp_m_s:
                            m_clusters.append((int(idx_c), int(idx_c)))
                        else:
                            m_clusters[-1] = (m_clusters[-1][0], int(idx_c))

                    rows_dM: list[np.ndarray] = []
                    rows_dX_m: list[np.ndarray] = []
                    rows_t_m: list[float] = []
                    rows_dYp: dict[str, list[float]] = {ps: [] for ps in present_phases}
                    yp_net_m = {ps: (y_phases[ps][mask] - quiet_share[mask]) for ps in present_phases}
                    X_m_feat = X_feat[mask] if n_feat > 0 else np.zeros((n_m, 0), dtype=float)

                    for ci, (i_s, i_e) in enumerate(m_clusters):
                        prev_b = m_clusters[ci - 1][1] if ci > 0 else 0
                        next_b = m_clusters[ci + 1][0] if ci + 1 < len(m_clusters) else n_m
                        pre_all = np.arange(prev_b, i_s)
                        post_all = np.arange(i_e, next_b)
                        if len(pre_all) == 0 or len(post_all) == 0:
                            continue
                        pre = pre_all[(t_m[pre_all] >= t_m[i_s] - look_m_s) & (t_m[pre_all] <= t_m[i_s] - skew_guard_s)]
                        if len(pre) == 0:
                            pre = pre_all[t_m[pre_all] >= t_m[i_s] - look_m_s]
                        post = post_all[(t_m[post_all] <= t_m[i_e] + look_m_s) & (t_m[post_all] >= t_m[i_e] + skew_guard_s)]
                        if len(post) == 0:
                            post = post_all[t_m[post_all] <= t_m[i_e] + look_m_s]
                        if len(pre) == 0 or len(post) == 0:
                            continue
                        dM_i = np.median(M_act_m[post], axis=0) - np.median(M_act_m[pre], axis=0)
                        if float(np.max(np.abs(dM_i))) < 5.0:
                            continue
                        rows_dM.append(dM_i)
                        if n_feat > 0:
                            rows_dX_m.append(np.median(X_m_feat[post], axis=0) - np.median(X_m_feat[pre], axis=0))
                        rows_t_m.append(float(0.5 * (t_m[i_s] + t_m[i_e])))
                        for ps in present_phases:
                            rows_dYp[ps].append(float(np.median(yp_net_m[ps][post]) - np.median(yp_net_m[ps][pre])))

                    if len(rows_dM) >= max(3, len(active_idx)):
                        dM_sub = np.vstack(rows_dM)
                        if n_feat > 0:
                            X_md = np.hstack([np.vstack(rows_dX_m), dM_sub])
                            m_col_off = n_feat
                        else:
                            X_md = dM_sub
                            m_col_off = 0
                        ub_md = np.full(X_md.shape[1], np.inf, dtype=float)
                        ub_md[m_col_off:] = 1.05
                        sw_md = compute_recency_weights(np.asarray(rows_t_m, dtype=float), half_life_hours)
                        for pi, ps in enumerate(present_phases):
                            w_tmp = solve_nnls(
                                X_md,
                                np.asarray(rows_dYp[ps], dtype=float),
                                ridge=ridge,
                                upper_bounds=ub_md,
                                has_intercept=False,
                                robust=True,
                                sample_weights=sw_md,
                            )
                            raw_m_mat[:, pi] = np.clip(w_tmp[m_col_off:], 0.0, 1.05)
                        used_delta_meter = True
                elif len(m_chg_raw) >= max(3, len(active_idx)):
                    m_chg = m_chg_raw - 1
                    dM_sub = dM_raw[m_chg]
                    if n_feat > 0:
                        dX_sub = np.diff(X_feat[mask], axis=0)[m_chg]
                        X_md = np.hstack([dX_sub, dM_sub])
                        m_col_off = n_feat
                    else:
                        X_md = dM_sub
                        m_col_off = 0
                    ub_md = np.full(X_md.shape[1], np.inf, dtype=float)
                    ub_md[m_col_off:] = 1.05
                    sw_md = rec_w[m_chg + 1] if rec_w is not None else None
                    for pi, ps in enumerate(present_phases):
                        dYp_sub = np.diff(y_phases[ps][mask] - quiet_share[mask])[m_chg]
                        w_tmp = solve_nnls(
                            X_md,
                            dYp_sub,
                            ridge=ridge,
                            upper_bounds=ub_md,
                            has_intercept=False,
                            robust=True,
                            sample_weights=sw_md,
                        )
                        raw_m_mat[:, pi] = np.clip(w_tmp[m_col_off:], 0.0, 1.05)
                    used_delta_meter = True

            # Fallback to level-mode NNLS if delta routing wasn't used, OR for any individual
            # slow-polling meter whose delta weights collapsed near zero (< 0.20).
            need_lvl_idx = (
                list(range(len(active_idx)))
                if not used_delta_meter
                else [k for k in range(len(active_idx)) if float(np.sum(raw_m_mat[k, :])) < 0.20]
            )
            if need_lvl_idx:
                X_lvl_m = np.hstack([X_m_tot, M_act_m])
                ub_lvl = np.full(X_lvl_m.shape[1], np.inf, dtype=float)
                ub_lvl[1 + n_feat :] = 1.05
                lvl_m_mat = np.zeros((len(active_idx), len(present_phases)), dtype=float)
                for pi, ps in enumerate(present_phases):
                    w_tmp = solve_nnls(
                        X_lvl_m,
                        y_phases[ps][mask] - quiet_share[mask],
                        ridge=ridge,
                        upper_bounds=ub_lvl,
                        has_intercept=True,
                        robust=(regression == "delta"),
                        sample_weights=rec_w,
                    )
                    lvl_m_mat[:, pi] = np.clip(w_tmp[1 + n_feat :], 0.0, 1.05)
                for k in need_lvl_idx:
                    if float(np.sum(lvl_m_mat[k, :])) > float(np.sum(raw_m_mat[k, :])):
                        raw_m_mat[k, :] = lvl_m_mat[k, :]

            # Enforce physical cross-phase energy conservation (sum_p w_{k,p} <= 1.05)
            # and single-phase / 2-breaker sparsity for metered plugs & appliances.
            for k, ms in enumerate(active_ms):
                row_sum = float(np.sum(raw_m_mat[k, :]))
                if row_sum > 1.05:
                    raw_m_mat[k, :] *= 1.05 / row_sum
                    row_sum = 1.05
                if len(present_phases) >= 2 and row_sum >= 0.30:
                    peak_w = float(np.max(M_act_m[:, k])) if len(M_act_m) > 0 else 0.0
                    order = np.argsort(-raw_m_mat[k, :])
                    top_pi = int(order[0])
                    top_val = float(raw_m_mat[k, top_pi])
                    sec_val = float(raw_m_mat[k, int(order[1])])
                    is_single_ph_m = (peak_w < min_multiphase_watts) or (
                        top_val >= 0.55 * row_sum and top_val >= 2.0 * sec_val
                    )
                    if is_single_ph_m:
                        snapped = min(1.05, row_sum)
                        raw_m_mat[k, :] = 0.0
                        raw_m_mat[k, top_pi] = snapped
                    elif len(present_phases) > 3:
                        # 240V metered load on per-circuit monitor: cap to top 2 breakers
                        keep_two = {int(order[0]), int(order[1])}
                        for pi_i in range(len(present_phases)):
                            if pi_i not in keep_two:
                                raw_m_mat[k, pi_i] = 0.0
                meter_weights[ms] = {ps: float(raw_m_mat[k, pi]) for pi, ps in enumerate(present_phases)}

        use_d = regression == "delta" and timestamps is not None and len(timestamps) == n and n_feat > 0
        dX_m = np.zeros((0, n_feat), dtype=float)
        d_rec_w: np.ndarray | None = None
        n_tr_rows = 0
        dph_m: dict[str, np.ndarray] = {}
        dtot_m = np.zeros(0, dtype=float)
        dm_m: dict[str, np.ndarray] = {}
        nph_m: dict[str, np.ndarray] = {}
        ntot_m = np.zeros(0, dtype=float)
        if use_d:
            assert timestamps is not None
            dX_m, dph_m, dtot_m, dm_m, dt_m, nph_m, ntot_m = build_transition_dataset(
                timestamps[mask], X_feat[mask],
                {ps: y_phases[ps][mask] for ps in present_phases},
                y_total[mask],
                {ms: metered_power[ms][mask] for ms in valid_metered},
                present_phases,
                return_timestamps=True,
                return_noise=True,
            )
            d_rec_w = compute_recency_weights(dt_m, half_life_hours)
            n_tr_rows = int(len(dtot_m))
            if n_tr_rows < max(3, n_feat // 2):
                use_d = False

        def _combine_transition_weights(noise_var: np.ndarray | None) -> np.ndarray | None:
            w_out = d_rec_w
            if noise_var is not None and len(noise_var) == n_tr_rows and n_tr_rows > 0:
                # Inverse-variance plateau weighting (10 W floor, mean-normalized to 1.0)
                iv = 1.0 / (100.0 + np.maximum(0.0, noise_var))
                mean_iv = float(np.mean(iv))
                if mean_iv > 1e-12:
                    iv = iv / mean_iv
                w_out = (w_out * iv) if w_out is not None else iv
            return w_out

        # Fit device weights (and intercept) on meter-subtracted residuals for each phase
        p_weights: dict[str, np.ndarray] = {}
        yp_resid_map: dict[str, np.ndarray] = {}
        dph_resid_map: dict[str, np.ndarray] = {}
        sw_by_phase: dict[str, np.ndarray | None] = {}
        for ps in present_phases:
            yp = y_phases[ps]
            m_contrib_full = (
                sum(metered_power[ms] * meter_weights[ms][ps] for ms in valid_metered)
                if valid_metered
                else np.zeros(n, dtype=float)
            )
            yp_resid_m = yp[mask] - m_contrib_full[mask]
            yp_resid_map[ps] = yp_resid_m
            if use_d:
                dm_contrib = (
                    sum(dm_m[ms] * meter_weights[ms][ps] for ms in valid_metered)
                    if valid_metered
                    else np.zeros(n_tr_rows, dtype=float)
                )
                dph_res_ps = dph_m[ps] - dm_contrib
                dph_resid_map[ps] = dph_res_ps
                sw_ps = _combine_transition_weights(nph_m.get(ps))
                sw_by_phase[ps] = sw_ps
                w_no_int = solve_nnls(
                    dX_m, dph_res_ps, ridge=ridge, has_intercept=False,
                    robust=True, sample_weights=sw_ps,
                )
                resid_m = yp_resid_m - (X_m_tot[:, 1:] @ w_no_int)
                b_p = max(0.0, float(np.median(resid_m)))
                w_p = np.concatenate([[b_p], w_no_int])
            else:
                w_p = solve_nnls(
                    X_m_tot, yp_resid_m, ridge=ridge,
                    has_intercept=True, sample_weights=rec_w,
                )
            p_weights[ps] = w_p

        # Single-phase / 2-breaker sparsity pruning + constrained refit per phase
        # so pruned spillover is properly re-solved across surviving devices & baseline
        # (and held-out test metrics honestly evaluate the pruned model).
        if len(p_weights) == len(present_phases) and len(present_phases) >= 2 and n_feat > 0:
            active_cols_by_phase: dict[str, list[int]] = {ps: [] for ps in present_phases}
            any_pruned = False
            for j, grp in enumerate(groups):
                w_j = {ps: float(p_weights[ps][j + 1]) for ps in present_phases}
                w_sum = sum(w_j.values())
                keep_ps = set(present_phases)
                if w_sum > 1.0 and not grp.is_colinear_group:
                    ordered = sorted(w_j.items(), key=lambda kv: -kv[1])
                    top_ps, top_w = ordered[0]
                    second_w = ordered[1][1]
                    is_single_ph = (w_sum < min_multiphase_watts) or (
                        top_w >= 0.55 * w_sum and top_w >= 2.0 * second_w
                    )
                    if is_single_ph:
                        keep_ps = {top_ps}
                        if second_w > 1e-6:
                            any_pruned = True
                    elif len(present_phases) > 3:
                        keep_ps = {ordered[0][0], ordered[1][0]}
                        if any(w_j[ps] > 1e-6 for ps in present_phases if ps not in keep_ps):
                            any_pruned = True
                for ps in keep_ps:
                    active_cols_by_phase[ps].append(j)

            if any_pruned:
                for ps in present_phases:
                    act_cols = active_cols_by_phase[ps]
                    if len(act_cols) == n_feat:
                        continue
                    w_no_int = np.zeros(n_feat, dtype=float)
                    if act_cols:
                        if use_d:
                            w_sub = solve_nnls(
                                dX_m[:, act_cols], dph_resid_map[ps],
                                ridge=ridge, has_intercept=False,
                                robust=True, sample_weights=sw_by_phase.get(ps),
                            )
                            w_no_int[act_cols] = w_sub
                            b_p = max(0.0, float(np.median(yp_resid_map[ps] - (X_m_tot[:, 1:] @ w_no_int))))
                            p_weights[ps] = np.concatenate([[b_p], w_no_int])
                        else:
                            X_sub = np.hstack([X_m_tot[:, :1], X_m_tot[:, [c + 1 for c in act_cols]]])
                            w_sub = solve_nnls(
                                X_sub, yp_resid_map[ps],
                                ridge=ridge, has_intercept=True, sample_weights=rec_w,
                            )
                            w_no_int[act_cols] = w_sub[1:]
                            p_weights[ps] = np.concatenate([[w_sub[0]], w_no_int])
                    else:
                        b_p = max(0.0, float(np.median(yp_resid_map[ps])))
                        p_weights[ps] = np.concatenate([[b_p], w_no_int])

        dtot_res = np.zeros(0, dtype=float)
        if use_d:
            dtot_res = dtot_m - (sum(dm_m[ms] for ms in valid_metered) if valid_metered else 0.0)
            sw_tot = _combine_transition_weights(ntot_m)
            w_tot_no_int = solve_nnls(
                dX_m, dtot_res, ridge=ridge, has_intercept=False,
                robust=True, sample_weights=sw_tot,
            )
            b_tot = max(0.0, float(np.median(y_tot_resid[mask] - (X_m_tot[:, 1:] @ w_tot_no_int))))
            w_tot_m = np.concatenate([[b_tot], w_tot_no_int])
        else:
            w_tot_m = solve_nnls(
                X_m_tot, y_tot_resid[mask], ridge=ridge,
                has_intercept=True, sample_weights=rec_w,
            )
        thermo_info: dict[int, dict[str, Any]] = {}
        if use_d and timestamps is not None and n_feat > 0:
            thermo_info = _refine_thermostatic_loads(
                timestamps[mask],
                X_feat[mask],
                dX_m,
                yp_resid_map,
                dph_resid_map,
                y_tot_resid[mask],
                dtot_res,
                p_weights,
                w_tot_m,
                present_phases,
                groups,
            )

        fit_ctx = {
            "mask": mask,
            "yp_resid": yp_resid_map,
            "dph_resid": dph_resid_map,
            "ytot_resid": y_tot_resid[mask],
            "dtot_resid": dtot_res,
            "thermo_info": thermo_info,
        }
        return p_weights, meter_weights, quiet_ms, w_tot_m, n_tr_rows, use_d, dX_m, fit_ctx

    def _predict_phase(
        ps: str,
        X_des: np.ndarray,
        row_mask: np.ndarray,
        w_p: np.ndarray,
        m_weights: dict[str, dict[str, float]],
    ) -> np.ndarray:
        pred = X_des @ w_p
        if valid_metered:
            pred = pred + sum(metered_power[ms][row_mask] * m_weights[ms][ps] for ms in valid_metered)
        return pred

    # 1. Fit on train_mask to compute honest held-out test metrics
    (
        tr_phase_weights,
        tr_meter_weights,
        tr_quiet_ms,
        tr_w_tot,
        transition_rows,
        train_use_delta,
        dX_tr,
        tr_fit_ctx,
    ) = _fit_on_mask(train_mask)
    use_delta = train_use_delta
    has_test = bool(np.any(test_mask))
    phase_metrics: dict[str, Any] = {}
    test_pred_by_phase: dict[str, np.ndarray] = {}
    for ps, w_p in tr_phase_weights.items():
        yp = y_phases[ps]
        pred_tr = _predict_phase(ps, X_tr_tot, train_mask, w_p, tr_meter_weights)
        m_tr = regression_metrics(yp[train_mask], pred_tr)
        if has_test:
            pred_te = _predict_phase(ps, X_te_tot, test_mask, w_p, tr_meter_weights)
            m_te = regression_metrics(yp[test_mask], pred_te)
            test_pred_by_phase[ps] = pred_te
        else:
            m_te = m_tr
        phase_metrics[ps] = {"train": m_tr, "test": m_te}

    tot_pred_tr = (X_tr_tot @ tr_w_tot) + metered_sum[train_mask]
    tot_pred_te = ((X_te_tot @ tr_w_tot) + metered_sum[test_mask]) if has_test else tot_pred_tr
    tot_metrics = {
        "train": regression_metrics(y_total[train_mask], tot_pred_tr),
        "test": regression_metrics(y_total[test_mask], tot_pred_te) if has_test else regression_metrics(y_total[train_mask], tot_pred_tr),
    }

    if len(tr_phase_weights) == len(phase_sensors) and phase_sensors:
        sum_pred_tr = sum(_predict_phase(ps, X_tr_tot, train_mask, tr_phase_weights[ps], tr_meter_weights) for ps in phase_sensors)
        sum_pred_te = sum(_predict_phase(ps, X_te_tot, test_mask, tr_phase_weights[ps], tr_meter_weights) for ps in phase_sensors) if has_test else sum_pred_tr
        sum_metrics = {
            "train": regression_metrics(y_total[train_mask], sum_pred_tr),
            "test": regression_metrics(y_total[test_mask], sum_pred_te) if has_test else regression_metrics(y_total[train_mask], sum_pred_tr),
        }
    else:
        sum_metrics = tot_metrics

    # Post-fit test evaluation of configured Unmetered Appliances (dark loads):
    # strictly evaluated on held-out post-HA residuals without modifying any HA device
    # weights, baseline intercepts, or warm-start priors (zero target leakage).
    dark_loads_evaluated = 0
    dark_test_active_fraction = 0.0
    if dark_loads and has_test:
        from .dark_loads import evaluate_dark_loads_on_residuals, normalize_dark_loads_list

        norm_dls = normalize_dark_loads_list(dark_loads)
        if norm_dls:
            v_res_eval = virtual_phase_residuals if isinstance(virtual_phase_residuals, dict) else {}
            resid_by_p_te: dict[str, np.ndarray] = {}
            for ps, pred_te_p in test_pred_by_phase.items():
                target_ps = ps
                if ps.startswith("virtual:"):
                    rec = v_res_eval.get(ps)
                    if isinstance(rec, dict) and rec.get("parent"):
                        target_ps = str(rec["parent"])
                    else:
                        continue
                resid_by_p_te[target_ps] = y_phases[ps][test_mask] - pred_te_p

            use_sum_base = len(tr_phase_weights) == len(phase_sensors) and bool(phase_sensors)
            base_te_pred = sum_pred_te if use_sum_base else tot_pred_te
            resid_tot_te = y_total[test_mask] - base_te_pred
            _dark_by_p_te, dark_tot_te, dark_active_n = evaluate_dark_loads_on_residuals(
                norm_dls, resid_by_p_te, resid_tot_te
            )
            dark_loads_evaluated = len(norm_dls)
            dark_test_active_fraction = round(dark_active_n / max(1, len(resid_tot_te)), 4)

            tot_metrics["test_ha_only"] = dict(tot_metrics["test"])
            tot_metrics["test"] = regression_metrics(y_total[test_mask], tot_pred_te + dark_tot_te)
            if sum_metrics is not tot_metrics:
                sum_metrics["test_ha_only"] = dict(sum_metrics["test"])
                sum_metrics["test"] = regression_metrics(y_total[test_mask], base_te_pred + dark_tot_te)

    # Record honest train-only device wattages (before 100% refit) for fair benchmarking
    train_device_watts: list[float] = []
    for j in range(n_feat):
        if len(tr_phase_weights) == len(phase_sensors) and phase_sensors:
            train_device_watts.append(round(sum(float(tr_phase_weights[ps][j + 1]) for ps in phase_sensors), 2))
        else:
            train_device_watts.append(round(float(tr_w_tot[j + 1]), 2))

    # 2. Refit final exported weights on 100% of data so rare solo transitions
    #    that fell inside test_mask still contribute to the final model.
    if has_test and not skip_full_refit:
        all_mask = np.ones(n, dtype=bool)
        (
            phase_weights,
            meter_weights_all,
            skipped_low_var_metered,
            w_tot,
            transition_rows,
            use_delta,
            dX_tr,
            final_fit_ctx,
        ) = _fit_on_mask(all_mask)
    else:
        phase_weights = tr_phase_weights
        meter_weights_all = tr_meter_weights
        skipped_low_var_metered = tr_quiet_ms
        w_tot = tr_w_tot
        final_fit_ctx = tr_fit_ctx

    # Precompute phase/total background noise floors uncontaminated by unrecorded-brightness
    # dimmers, for optional upper-tail 100%-brightness estimation below.
    unrec_dim_idxs = [k for k, g in enumerate(groups) if g.unrecorded_brightness]
    final_mask = final_fit_ctx["mask"]
    X_final = X_feat[final_mask]
    X_des_final = X_design_tot[final_mask]
    bg_noise_by_phase: dict[str, float] = {}
    bg_noise_total = 0.0
    if unrec_dim_idxs and dimmer_upper_sigma > 0.0:
        if use_delta and len(dX_tr) > 0:
            non_dim_tr = np.all(np.abs(dX_tr[:, unrec_dim_idxs]) < 0.1, axis=1)
            for ps in present_phases:
                if int(np.sum(non_dim_tr)) >= 5:
                    e_nd = final_fit_ctx["dph_resid"][ps][non_dim_tr] - (dX_tr[non_dim_tr] @ phase_weights[ps][1:])
                    bg_noise_by_phase[ps] = 1.4826 * float(np.median(np.abs(e_nd)))
                else:
                    bg_noise_by_phase[ps] = _estimate_stationary_noise(X_final, final_fit_ctx["yp_resid"][ps])
            if int(np.sum(non_dim_tr)) >= 5:
                e_nd_t = final_fit_ctx["dtot_resid"][non_dim_tr] - (dX_tr[non_dim_tr] @ w_tot[1:])
                bg_noise_total = 1.4826 * float(np.median(np.abs(e_nd_t)))
            else:
                bg_noise_total = _estimate_stationary_noise(X_final, final_fit_ctx["ytot_resid"])
        else:
            non_dim_lvl = np.all(X_final[:, unrec_dim_idxs] < 0.1, axis=1)
            for ps in present_phases:
                if int(np.sum(non_dim_lvl)) >= 10:
                    e_nd = final_fit_ctx["yp_resid"][ps][non_dim_lvl] - (X_des_final[non_dim_lvl] @ phase_weights[ps])
                    bg_noise_by_phase[ps] = 1.4826 * float(np.median(np.abs(e_nd)))
                else:
                    bg_noise_by_phase[ps] = _estimate_stationary_noise(X_final, final_fit_ctx["yp_resid"][ps])
            if int(np.sum(non_dim_lvl)) >= 10:
                e_nd_t = final_fit_ctx["ytot_resid"][non_dim_lvl] - (X_des_final[non_dim_lvl] @ w_tot)
                bg_noise_total = 1.4826 * float(np.median(np.abs(e_nd_t)))
            else:
                bg_noise_total = _estimate_stationary_noise(X_final, final_fit_ctx["ytot_resid"])

    def _partial_residuals_for_group(j_idx: int, w_full: np.ndarray, y_delta: np.ndarray, y_level: np.ndarray) -> np.ndarray:
        w_vec = w_full[1:]
        if use_delta and len(dX_tr) > 0:
            active_rows = np.where(np.abs(dX_tr[:, j_idx]) >= 0.5)[0]
            if len(active_rows) == 0:
                return np.zeros(0, dtype=float)
            other_change = np.sum(np.abs(dX_tr[active_rows]), axis=1) - np.abs(dX_tr[active_rows, j_idx])
            solo_rows = active_rows[other_change < 0.1]
            use_rows = solo_rows if len(solo_rows) >= 3 else active_rows
            other_pred = (dX_tr[use_rows] @ w_vec) - (dX_tr[use_rows, j_idx] * w_vec[j_idx])
            return (y_delta[use_rows] - other_pred) / dX_tr[use_rows, j_idx]
        on_rows = np.where(X_final[:, j_idx] >= 0.5)[0]
        if len(on_rows) == 0:
            return np.zeros(0, dtype=float)
        other_pred = float(w_full[0]) + (X_final[on_rows] @ w_vec) - (X_final[on_rows, j_idx] * w_vec[j_idx])
        return (y_level[on_rows] - other_pred) / np.maximum(X_final[on_rows, j_idx], 0.05)

    baseline_by_phase: dict[str, float] = {
        ps: round(float(w_p[0]), 2) for ps, w_p in phase_weights.items()
    }
    baseline_total = round(float(w_tot[0]), 2)

    # Record learned phase split fractions for active continuous metered loads
    active_metered_all = [ms for ms in valid_metered if ms not in set(skipped_low_var_metered)]
    metered_phase_splits: dict[str, dict[str, float]] = {
        ms: {ps: round(float(meter_weights_all[ms][ps]), 3) for ps in present_phases}
        for ms in active_metered_all
    }

    # Per-feature parameter variance Cov(w) ≈ sigma^2 * diag((X^T X + ridge*I)^-1)
    def _feature_variances(
        X_mat: np.ndarray,
        y_vec: np.ndarray,
        w_full: np.ndarray,
        bg_noise: float,
        has_intercept: bool,
    ) -> np.ndarray:
        if n_feat == 0:
            return np.zeros(0, dtype=float)
        w_vec = w_full[1:]
        if len(X_mat) == 0 or len(y_vec) != len(X_mat):
            return np.full(n_feat, 2500.0, dtype=float)
        pred = (float(w_full[0]) if has_intercept else 0.0) + (X_mat @ w_vec)
        res = y_vec - pred
        mad = float(np.median(np.abs(res))) if len(res) > 0 else 0.0
        sigma2 = max(float(bg_noise) ** 2, (1.4826 * mad) ** 2, 16.0)
        # When an unpenalized intercept is present (level mode), center X so the
        # Schur-complement covariance reflects actual switching variance p(1-p)
        # instead of underestimating uncertainty for high-duty devices.
        X_design = X_mat - np.mean(X_mat, axis=0, keepdims=True) if has_intercept else X_mat
        xtx = (X_design.T @ X_design) + max(float(ridge), 1e-3) * np.eye(n_feat, dtype=float)
        try:
            cov_diag = np.diag(np.linalg.pinv(xtx))
        except Exception:
            cov_diag = np.full(n_feat, 1.0, dtype=float)
        return np.clip(sigma2 * np.maximum(cov_diag, 0.0), 4.0, 1e6)

    if use_delta and len(dX_tr) > 0:
        X_cov_mat = dX_tr
        var_by_phase: dict[str, np.ndarray] = {
            ps: _feature_variances(
                X_cov_mat,
                final_fit_ctx["dph_resid"].get(ps, np.zeros(0, dtype=float)),
                phase_weights[ps],
                bg_noise_by_phase.get(ps, 0.0),
                has_intercept=False,
            )
            for ps in phase_weights
        }
        var_total_vec = _feature_variances(
            X_cov_mat,
            final_fit_ctx["dtot_resid"],
            w_tot,
            bg_noise_total,
            has_intercept=False,
        )
    else:
        X_cov_mat = X_final
        var_by_phase = {
            ps: _feature_variances(
                X_cov_mat,
                final_fit_ctx["yp_resid"][ps],
                phase_weights[ps],
                bg_noise_by_phase.get(ps, 0.0),
                has_intercept=True,
            )
            for ps in phase_weights
        }
        var_total_vec = _feature_variances(
            X_cov_mat,
            final_fit_ctx["ytot_resid"],
            w_tot,
            bg_noise_total,
            has_intercept=True,
        )

    for j, grp in enumerate(groups):
        if len(phase_weights) == len(phase_sensors) and phase_sensors:
            w_by_p = {ps: round(float(phase_weights[ps][j + 1]), 2) for ps in phase_sensors}
            w_sum = round(sum(w_by_p.values()), 2)
            # Physics-grounded single-phase sparsity:
            # - A single (non-group) device under `min_multiphase_watts` (default 500 W)
            #   is treated as single-phase (120V); keep only its strongest phase.
            # - Above 500 W, keep multi-phase (240V ovens, ACs, water heaters, etc.)
            #   unless one phase overwhelmingly dominates (>= 55% and >= 2x runner-up).
            # - Colinear groups may legitimately span multiple circuits/phases.
            if w_sum > 1.0 and not grp.is_colinear_group and len(w_by_p) >= 2:
                ordered = sorted(w_by_p.items(), key=lambda kv: -kv[1])
                top_ps, top_w = ordered[0]
                second_w = ordered[1][1]
                is_single_phase = (w_sum < min_multiphase_watts) or (
                    top_w >= 0.55 * w_sum and top_w >= 2.0 * second_w
                )
                if is_single_phase:
                    w_by_p = {ps: (top_w if ps == top_ps else 0.0) for ps in phase_sensors}
                    w_sum = top_w
                elif len(w_by_p) > 3:
                    # On per-circuit monitors (>3 channels), a 240V single device belongs
                    # on at most 2 paired breakers; prune spillover on remaining circuits.
                    top_two = {ordered[0][0], ordered[1][0]}
                    w_by_p = {ps: (w_by_p[ps] if ps in top_two else 0.0) for ps in phase_sensors}
                    w_sum = round(sum(w_by_p.values()), 2)
        else:
            w_by_p = {}
            w_sum = round(float(w_tot[j + 1]), 2)

        # Upper-tail 100%-brightness recovery for dimmable groups whose brightness was
        # not recorded in HA history (keeps historical train/test metrics untouched).
        grp.watts_avg_observed = None
        upper_tail_scale = 1.0
        if grp.unrecorded_brightness and dimmer_upper_sigma > 0.0 and w_sum > 1.0:
            old_sum = w_sum
            if w_by_p:
                active_ps = [ps for ps, val in w_by_p.items() if val >= max(2.0, 0.05 * old_sum)]
                for ps in active_ps:
                    r_j = _partial_residuals_for_group(
                        j,
                        phase_weights[ps],
                        final_fit_ctx["dph_resid"].get(ps, np.zeros(0, dtype=float)),
                        final_fit_ctx["yp_resid"][ps],
                    )
                    w_100_p, _ = estimate_upper_tail_100w(
                        r_j, w_by_p[ps], bg_noise_by_phase.get(ps, 0.0), upper_sigma=dimmer_upper_sigma
                    )
                    w_by_p[ps] = round(w_100_p, 2)
                w_sum = round(sum(w_by_p.values()), 2)
            else:
                r_j = _partial_residuals_for_group(
                    j, w_tot, final_fit_ctx["dtot_resid"], final_fit_ctx["ytot_resid"]
                )
                w_100_tot, _ = estimate_upper_tail_100w(
                    r_j, w_sum, bg_noise_total, upper_sigma=dimmer_upper_sigma
                )
                w_sum = round(w_100_tot, 2)
            if w_sum > old_sum + 0.5:
                grp.watts_avg_observed = round(old_sum, 2)
                upper_tail_scale = w_sum / old_sum

        grp.watts_by_phase = w_by_p
        grp.watts_total = w_sum
        t_info = (final_fit_ctx.get("thermo_info") or {}).get(j)
        if t_info is not None and t_info.get("thermostatic", True):
            grp.thermostatic = True
            grp.peak_watts = float(t_info["peak_watts"])
            grp.duty_cycle = float(t_info["duty_cycle"])
            grp.model_type = "thermostatic"
        else:
            grp.thermostatic = False
            grp.peak_watts = None
            grp.duty_cycle = None
        if w_by_p and var_by_phase:
            active_ps = [ps for ps, val in w_by_p.items() if val > 0.0 and ps in var_by_phase]
            if active_ps:
                v_j = float(sum(float(var_by_phase[ps][j]) for ps in active_ps))
            else:
                v_j = float(min(float(var_by_phase[ps][j]) for ps in var_by_phase))
        elif len(var_total_vec) > j:
            v_j = float(var_total_vec[j])
        else:
            v_j = 2500.0
        if t_info is not None:
            duty_sq = float(t_info["duty_cycle"]) ** 2
            v_j = min(1e6, max(v_j * duty_sq, float(t_info.get("episode_var") or 4.0)))
        if upper_tail_scale > 1.0:
            v_j = min(1e6, v_j * (upper_tail_scale ** 2))
        grp.watts_var = round(v_j, 2)
        grp.watts_se = round(math.sqrt(max(0.0, v_j)), 1)
        if w_sum > 1.0 and w_by_p:
            thresh = max(2.0, 0.15 * w_sum)
            grp.dominant_phases = [
                _channel_short_label(ps) for ps, val in sorted(w_by_p.items()) if val >= thresh
            ]
        else:
            grp.dominant_phases = []
        if use_delta:
            grp.transition_count = int(np.sum(np.abs(dX_tr[:, j]) >= 0.1))
        elif n > 1:
            grp.transition_count = int(np.sum(np.abs(np.diff(X_feat[:, j])) >= 0.1))

    result: dict[str, Any] = {
        "regression": "delta" if use_delta else "level",
        "train_regression": "delta" if train_use_delta else "level",
        "half_life_hours": half_life_hours,
        "transition_rows": transition_rows,
        "baseline_total": baseline_total,
        "baseline_by_phase": baseline_by_phase,
        "metered_phase_splits": metered_phase_splits,
        "train_metered_phase_splits": tr_meter_weights,
        "train_device_watts": train_device_watts,
        "skipped_low_var_metered": skipped_low_var_metered,
        "dark_loads_evaluated": dark_loads_evaluated,
        "dark_test_active_fraction": dark_test_active_fraction,
        "total_metrics_direct": tot_metrics,
        "total_metrics_sum_of_phases": sum_metrics,
        "phase_metrics": phase_metrics,
        "train_samples": int(split),
        "test_samples": int(np.sum(test_mask)),
    }
    if return_predictions:
        result["test_pred_by_phase"] = test_pred_by_phase
    return result

def build_metered_consumers_summary(
    metered_sensors: list[str],
    metered_power: dict[str, np.ndarray],
    states_by_id: dict[str, dict[str, Any]],
    area_map: dict[str, str],
    fit: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build structured summary of known metered power consumers."""
    splits_map = fit.get("metered_phase_splits", {})
    low_var = set(fit.get("skipped_low_var_metered", []))
    consumers: list[dict[str, Any]] = []
    for ms in metered_sensors:
        arr = metered_power.get(ms)
        st = states_by_id.get(ms, {})
        attrs = st.get("attributes") or {}
        name = str(attrs.get("friendly_name") or ms)
        area = area_map.get(ms, "Unassigned")
        cur_w = _safe_float_watts(st)
        mean_w = float(np.mean(arr)) if arr is not None and len(arr) > 0 else 0.0
        max_w = float(np.max(arr)) if arr is not None and len(arr) > 0 else 0.0
        std_w = float(np.std(arr)) if arr is not None and len(arr) > 0 else 0.0
        ps = splits_map.get(ms)
        dom_phases: list[str] = []
        if ps:
            dom_phases = [_channel_short_label(p) for p, frac in sorted(ps.items()) if frac >= 0.15]
        consumers.append({
            "entity_id": ms,
            "friendly_name": name,
            "area": area,
            "current_w": round(cur_w, 2) if cur_w is not None else None,
            "mean_w": round(mean_w, 2),
            "max_w": round(max_w, 2),
            "std_w": round(std_w, 2),
            "included_in_phase_fit": ms not in low_var and ps is not None,
            "phase_splits": ps,
            "dominant_phases": dom_phases,
        })
    consumers.sort(key=lambda c: -(c["mean_w"] or 0.0))
    return consumers

_LOCAL_PRIOR_RULES: tuple[tuple[tuple[str, ...], float, float, float, str], ...] = (
    (("oven", "range", "stove", "kiln", "welder"), 2500.0, 1200.0, 4500.0, "heavy resistive appliance"),
    (("dryer",), 2400.0, 1000.0, 4500.0, "clothes dryer"),
    (("water_heater", "boiler"), 3000.0, 1500.0, 4500.0, "water heater"),
    (("air_conditioner", "heat_pump", "hvac", "_ac", "mini_split"), 900.0, 500.0, 1500.0, "AC / HVAC compressor"),
    (("space_heater", "radiator", "heater"), 1200.0, 500.0, 1800.0, "space heater"),
    (("jacuzzi", "hot_tub", "spa"), 1200.0, 400.0, 2000.0, "spa / jacuzzi pump"),
    (("washer", "washing_machine"), 500.0, 150.0, 1200.0, "washing machine"),
    (("dishwasher",), 1200.0, 400.0, 1800.0, "dishwasher"),
    (("coffee", "espresso", "kettle"), 1100.0, 600.0, 1800.0, "coffee / kettle heater"),
    (("grow_light", "grow"), 45.0, 15.0, 150.0, "LED grow light"),
    (("humidifier", "dehumidifier"), 35.0, 15.0, 150.0, "humidifier / dehumidifier"),
    (("air_purifier", "purifier"), 35.0, 10.0, 80.0, "air purifier"),
    (("shop_light", "garage_light"), 40.0, 20.0, 65.0, "LED shop light"),
    (("exhaust", "bathroom_fan", "fan_switch", "_fan"), 35.0, 15.0, 75.0, "exhaust / ceiling fan"),
    (("hue_bulb", "bulb"), 9.0, 4.0, 18.0, "single smart LED bulb"),
    (("strip", "tape", "wled", "gledopto", "led_strip"), 15.0, 5.0, 45.0, "LED strip / tape"),
    (("chandelier", "pendant"), 30.0, 12.0, 80.0, "multi-bulb chandelier / pendant"),
    (("vanity", "bathroom_east_lights", "bathroom_west_lights"), 32.0, 15.0, 60.0, "bathroom vanity lights"),
    (("attic", "utility"), 35.0, 12.0, 100.0, "utility / attic lights"),
    (("cabinet", "closet", "footlight"), 10.0, 3.0, 30.0, "small cabinet / step LED"),
    (("flood", "spot", "wash"), 25.0, 10.0, 120.0, "flood / wash / spot fixture"),
    (("avr", "marantz", "denon", "receiver", "amplifier"), 90.0, 30.0, 250.0, "AV receiver / amplifier"),
    (("tv", "television"), 80.0, 30.0, 200.0, "television"),
    (("smart_plug", "plug"), 35.0, 0.0, 250.0, "unknown plug load"),
)

def estimate_local_prior(entity_id: str, friendly_name: str = "", area: str = "") -> dict[str, Any]:
    """Return an offline heuristic power prior (W) using HA metadata & keywords."""
    blob = f"{entity_id} {friendly_name}".lower()
    domain = entity_id.split(".", 1)[0] if "." in entity_id else ""
    for keywords, prior_w, low_w, high_w, label in _LOCAL_PRIOR_RULES:
        if any(kw in blob for kw in keywords):
            return {
                "prior_w": prior_w,
                "low_w": low_w,
                "high_w": high_w,
                "note": label,
                "source": "local_heuristic",
            }
    if domain == "light":
        return {"prior_w": 20.0, "low_w": 5.0, "high_w": 60.0, "note": "generic light", "source": "local_heuristic"}
    if domain == "climate":
        return {"prior_w": 900.0, "low_w": 400.0, "high_w": 2000.0, "note": "climate / HVAC", "source": "local_heuristic"}
    if domain == "fan":
        return {"prior_w": 35.0, "low_w": 15.0, "high_w": 80.0, "note": "generic fan", "source": "local_heuristic"}
    if domain == "humidifier":
        return {"prior_w": 35.0, "low_w": 15.0, "high_w": 150.0, "note": "humidifier", "source": "local_heuristic"}
    return {"prior_w": 30.0, "low_w": 0.0, "high_w": 200.0, "note": "generic switch/load", "source": "local_heuristic"}

def build_priors_map(
    device_ids: list[str],
    states_by_id: dict[str, dict[str, Any]],
    area_map: dict[str, str],
    ai_priors: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Combine optional HA ai_task priors with offline local keyword priors."""
    ai_priors = ai_priors or {}
    out: dict[str, dict[str, Any]] = {}
    for eid in device_ids:
        if eid in ai_priors:
            out[eid] = ai_priors[eid]
            continue
        name = str(((states_by_id.get(eid) or {}).get("attributes") or {}).get("friendly_name") or eid)
        out[eid] = estimate_local_prior(eid, name, area_map.get(eid, "Unassigned"))
    return out

def attach_group_priors(groups: list[FeatureGroup], priors_map: dict[str, dict[str, Any]]) -> None:
    """Attach aggregated prior_w / low / high / source onto each FeatureGroup."""
    for grp in groups:
        member_priors = [priors_map[m] for m in grp.members if m in priors_map]
        if not member_priors:
            continue
        # For a colinear group, sum typical priors (with a modest overlap cap handled
        # softly by keeping high_w as the sum and low_w as max member low_w).
        grp.prior_w = round(sum(p["prior_w"] for p in member_priors), 1)
        grp.prior_low_w = round(max(p["low_w"] for p in member_priors), 1)
        grp.prior_high_w = round(sum(p["high_w"] for p in member_priors), 1)
        sources = {p.get("source", "local_heuristic") for p in member_priors}
        grp.prior_source = "ha_ai_task" if "ha_ai_task" in sources else "local_heuristic"

def suggest_active_learning_toggles(
    model: dict[str, Any],
    area_map: dict[str, str] | None = None,
    max_suggestions: int = 12,
    low_activation_threshold: float = 0.05,
    high_watt_threshold: float = 50.0,
) -> list[dict[str, Any]]:
    """Rank the highest-value devices to toggle once to break colinearity.

    Priority order:
      1. Minority-area members of cross-area colinear groups (almost always accidental
         colinearity, e.g. Hallway's cleaning_supply_cabinet merged with Kitchen lights).
      2. High-wattage, low-activation loads/groups (`mean_activation < 0.05` and `>= 50W`)
         where overlap with unmodeled appliances can inflate the estimate.
      3. Remaining same-area colinear groups (`k-1` members needed to break rank).
    """
    area_map = area_map or model.get("member_areas") or {}
    suggestions: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(eid: str, priority: int, reason: str, group_name: str, watts: float) -> None:
        if eid in seen:
            return
        seen.add(eid)
        suggestions.append({
            "entity_id": eid,
            "area": area_map.get(eid, "Unassigned"),
            "priority": priority,
            "reason": reason,
            "group": group_name,
            "group_watts": round(float(watts), 1),
        })

    # Pass 1: Cross-area colinear groups -> target minority-area member(s)
    for g in model.get("features", []):
        members = g.get("members") or []
        if len(members) < 2:
            continue
        m_areas = {m: area_map.get(m, "Unassigned") for m in members}
        unique_areas = set(m_areas.values())
        if len(unique_areas) > 1 and "Unassigned" not in unique_areas:
            # Find majority area
            counts: dict[str, int] = {}
            for a in m_areas.values():
                counts[a] = counts.get(a, 0) + 1
            maj_area = max(counts, key=lambda a: counts[a])
            minority = [m for m in members if m_areas[m] != maj_area]
            for m in minority:
                _add(
                    m, 1,
                    f"cross-area colinear ({m_areas[m]} grouped with {maj_area})",
                    g["name"], g.get("watts_total", 0.0),
                )

    # Pass 2: Low-activation high-wattage features
    for g in model.get("features", []):
        w = float(g.get("watts_total") or 0.0)
        act = float(g.get("mean_activation") or 0.0)
        if w >= high_watt_threshold and act < low_activation_threshold:
            for m in g.get("members") or []:
                if m not in seen:
                    _add(
                        m, 2,
                        f"low activation ({act * 100:.1f}%) with high estimate ({w:.0f}W)",
                        g["name"], w,
                    )
                    break

    # Pass 2b: Plausibility check against built-in/ai_task prior range
    for g in model.get("features", []):
        w = float(g.get("watts_total") or 0.0)
        hi = g.get("prior_high_w")
        if hi is not None and w > max(float(hi) * 2.0, float(hi) + 40.0):
            for m in g.get("members") or []:
                if m not in seen:
                    _add(
                        m, 2,
                        f"estimate ({w:.0f}W) far exceeds prior upper bound ({float(hi):.0f}W)",
                        g["name"], w,
                    )
                    break

    # Pass 3: Same-area colinear groups (pick k-1 members)
    for g in model.get("features", []):
        members = g.get("members") or []
        if len(members) < 2:
            continue
        for m in members[:-1]:
            _add(
                m, 3,
                f"same-area colinear group ({len(members)} members, {g.get('watts_total', 0):.0f}W)",
                g["name"], g.get("watts_total", 0.0),
            )

    suggestions.sort(key=lambda s: (s["priority"], -s["group_watts"], s["entity_id"]))
    return suggestions[:max_suggestions]


def apply_incremental_warm_start(
    groups: list[FeatureGroup],
    unobserved: list[str],
    prev_model: dict[str, Any] | None,
    states_by_id: dict[str, dict[str, Any]],
    phase_sensors: list[str],
    *,
    clamped_keys: set[str] | None = None,
) -> tuple[list[FeatureGroup], list[str]]:
    """Combine a newly fitted model with `prev_model` via inverse-variance (Kalman) updates.

    1. **Observed loads (not manually clamped)**:
       Blends `(w_prev, var_prev)` with `(w_obs, var_obs)` using precision weights
       `1 / prior_var` and `1 / obs_var`, with gentle process-noise inflation on
       `var_prev` (`max(1.5 * prev_var, (0.10 * w_prev)^2, 9.0)`) so swapped bulbs
       adapt smoothly over a few refits. New meter phase proportions are always
       preserved even if the meter topology changed.
    2. **Unobserved loads (0 transitions in the new window)**:
       Carries forward previously learned loads (`watts_total >= 1 W`) whose members
       still exist in `states_by_id` (drops deleted HA entities). If the meter
       topology changed (previous phase keys are not in the new `phase_sensors`),
       `watts_total` is preserved while `watts_by_phase` / `dominant_phases` are
       cleared until the device next toggles on the new meter.
    """
    if not isinstance(prev_model, dict):
        return groups, unobserved
    prev_feats = prev_model.get("features") or []
    if not prev_feats:
        return groups, unobserved

    clamped = clamped_keys or set()
    by_members: dict[tuple[str, ...], dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    by_single: dict[str, dict[str, Any]] = {}
    for pf in prev_feats:
        if not isinstance(pf, dict):
            continue
        pm = tuple(sorted(str(m) for m in (pf.get("members") or []) if m))
        if pm:
            by_members[pm] = pf
            if len(pm) == 1:
                by_single[pm[0]] = pf
        pname = str(pf.get("name") or "")
        if pname:
            by_name[pname] = pf

    new_phase_set = set(phase_sensors)

    # 1. Precision-weighted Kalman update for newly observed, non-clamped loads
    for grp in groups:
        members = tuple(sorted(str(m) for m in (grp.members or []) if m))
        if grp.name in clamped or any(m in clamped for m in members):
            continue
        pf = by_members.get(members) or by_name.get(grp.name)
        if pf is None and len(members) == 1:
            pf = by_single.get(members[0])
        if pf is None:
            continue

        prev_w = float(pf.get("watts_total") or 0.0)
        if prev_w < 1.0:
            continue
        raw_prev_var = pf.get("watts_var")
        if raw_prev_var is not None and math.isfinite(float(raw_prev_var)) and float(raw_prev_var) > 0.0:
            prev_var = float(raw_prev_var)
        else:
            prev_n = max(1, int(pf.get("transition_count") or 1))
            prev_var = max(25.0, (25.0 ** 2) / prev_n)

        # If this load was previously recognized as thermostatic and the new window
        # had too few toggles (<6 transitions) to re-evaluate cycling, preserve the
        # previous duty-cycled average instead of letting 1–2 raw peak/0 W steps corrupt it.
        if bool(pf.get("thermostatic")) and not grp.thermostatic and int(grp.transition_count) < 6:
            aged_var = min(1e6, prev_var * 1.15)
            w_merged = prev_w
            var_merged = aged_var
            grp.thermostatic = True
            grp.peak_watts = pf.get("peak_watts")
            grp.duty_cycle = pf.get("duty_cycle")
            grp.model_type = "thermostatic"
        else:
            # Process-noise inflation prevents getting stuck if a bulb/appliance is replaced
            prior_var = max(prev_var * 1.5, (0.10 * prev_w) ** 2, 9.0)
            obs_var = max(float(grp.watts_var or 400.0), 4.0)
            p_prior = 1.0 / prior_var
            p_obs = 1.0 / obs_var
            w_merged = (p_prior * prev_w + p_obs * float(grp.watts_total)) / (p_prior + p_obs)
            var_merged = 1.0 / (p_prior + p_obs)

        if grp.watts_by_phase and grp.watts_total > 1e-6:
            scale = w_merged / float(grp.watts_total)
            grp.watts_by_phase = {ps: round(float(v) * scale, 2) for ps, v in grp.watts_by_phase.items()}
        elif w_merged > 0.0 and phase_sensors:
            # New fit collapsed to 0 W while prior was > 0 W: inherit compatible phase
            # proportions from prior instead of leaving watts_by_phase all-zero.
            prev_bp = {
                str(ps): float(v)
                for ps, v in (pf.get("watts_by_phase") or {}).items()
                if float(v or 0.0) > 0.0
            }
            prev_bp_sum = sum(prev_bp.values())
            if prev_bp and prev_bp_sum > 1e-6 and set(prev_bp.keys()).issubset(new_phase_set):
                grp.watts_by_phase = {
                    ps: round(w_merged * (prev_bp.get(ps, 0.0) / prev_bp_sum), 2)
                    for ps in phase_sensors
                }
        grp.watts_total = round(w_merged, 2)
        if grp.watts_total > 1.0 and grp.watts_by_phase:
            thresh = max(2.0, 0.15 * grp.watts_total)
            grp.dominant_phases = [
                _channel_short_label(ps)
                for ps, val in sorted(grp.watts_by_phase.items())
                if val >= thresh
            ]
        elif grp.watts_by_phase:
            grp.dominant_phases = []
        grp.watts_var = round(var_merged, 2)
        grp.watts_se = round(math.sqrt(max(0.0, var_merged)), 1)
        # Rolling windows overlap across consecutive refits; take max instead of summing
        # to avoid unboundedly inflating transition_count.
        grp.transition_count = max(int(grp.transition_count), int(pf.get("transition_count") or 0))

    # 2. Carry forward previously learned loads with 0 transitions in the new window
    active_members = {str(m) for g in groups for m in (g.members or [])}
    unobs_set = set(unobserved)
    carried_members: set[str] = set()
    carried_groups: list[FeatureGroup] = []

    for pf in prev_feats:
        if not isinstance(pf, dict):
            continue
        pm = [str(m) for m in (pf.get("members") or []) if m]
        pname = str(pf.get("name") or "")
        prev_w = float(pf.get("watts_total") or 0.0)
        if not pm or prev_w < 1.0:
            continue
        if pname in clamped or any(m in clamped for m in pm):
            continue
        if any(m in active_members or m in carried_members for m in pm):
            continue
        # Only carry forward entities still tracked as unobserved in the current config
        # and still present in Home Assistant (never resurrect domain/area-excluded loads).
        if any(m not in unobs_set or m not in states_by_id for m in pm):
            continue

        prev_by_phase = {
            str(ps): float(v)
            for ps, v in (pf.get("watts_by_phase") or {}).items()
            if float(v or 0.0) > 0.0
        }
        if prev_by_phase and set(prev_by_phase.keys()).issubset(new_phase_set):
            kept_by_phase = {ps: round(float(prev_by_phase.get(ps, 0.0)), 2) for ps in phase_sensors}
            kept_dom = list(pf.get("dominant_phases") or [])
        else:
            # Topology changed: keep physical watts_total, clear incompatible phase split
            kept_by_phase = {}
            kept_dom = []

        raw_prev_var = pf.get("watts_var")
        prev_var = (
            float(raw_prev_var)
            if (raw_prev_var is not None and math.isfinite(float(raw_prev_var)) and float(raw_prev_var) > 0.0)
            else max(25.0, (25.0 ** 2) / max(1, int(pf.get("transition_count") or 1)))
        )
        aged_var = min(1e6, prev_var * 1.15)
        carried_groups.append(
            FeatureGroup(
                name=str(pf.get("name") or pm[0]),
                members=pm,
                area=str(pf.get("area") or "Unassigned"),
                is_colinear_group=bool(pf.get("is_colinear_group", len(pm) > 1)),
                watts_total=round(prev_w, 2),
                watts_by_phase=kept_by_phase,
                dominant_phases=kept_dom,
                mean_activation=float(pf.get("mean_activation") or 0.0),
                std_activation=float(pf.get("std_activation") or 0.0),
                transition_count=int(pf.get("transition_count") or 0),
                prior_w=pf.get("prior_w"),
                prior_low_w=pf.get("prior_low_w"),
                prior_high_w=pf.get("prior_high_w"),
                prior_source=str(pf.get("prior_source") or ""),
                brightness_members=list(pf.get("brightness_members") or []),
                unrecorded_brightness=bool(pf.get("unrecorded_brightness", False)),
                watts_avg_observed=pf.get("watts_avg_observed"),
                watts_var=round(aged_var, 2),
                watts_se=round(math.sqrt(max(0.0, aged_var)), 1),
                carried_forward=True,
                model_type=str(pf.get("model_type") or "binary"),
                thermostatic=bool(pf.get("thermostatic", False)),
                peak_watts=pf.get("peak_watts"),
                duty_cycle=pf.get("duty_cycle"),
            )
        )
        carried_members.update(pm)

    merged_groups = list(groups) + carried_groups
    remaining_unobserved = [eid for eid in unobserved if eid not in carried_members]
    return merged_groups, remaining_unobserved


def extract_uncertain_devices(
    groups: list[FeatureGroup],
    states_by_id: dict[str, dict[str, Any]],
    *,
    max_items: int = 5,
) -> list[dict[str, Any]]:
    """Return top devices with high estimate uncertainty (`watts_se`) needing more toggle data."""
    def _fname(eid: str) -> str:
        st = states_by_id.get(eid) or {}
        fn = str((st.get("attributes") or {}).get("friendly_name") or "").strip()
        return fn or eid.split(".", 1)[-1].replace("_", " ").title()

    cands: list[tuple[float, dict[str, Any]]] = []
    for g in groups:
        if g.watts_total < 5.0 or g.watts_se is None:
            continue
        se = float(g.watts_se)
        rel = se / max(float(g.watts_total), 10.0)
        if se >= 15.0 and rel >= 0.20:
            members = g.members or []
            if len(members) >= 4:
                kind = "lights" if all(m.startswith("light.") for m in members) else "devices"
                disp = f"Group of {len(members)} {kind} ({g.area})"
            elif len(members) == 1:
                disp = _fname(members[0])
            else:
                disp = " & ".join(dict.fromkeys(_fname(m) for m in members))
            cands.append((
                se,
                {
                    "key": members[0] if len(members) == 1 else g.name,
                    "name": disp,
                    "area": g.area,
                    "watts_total": round(float(g.watts_total), 1),
                    "watts_se": round(se, 1),
                },
            ))
    cands.sort(key=lambda x: -x[0])
    return [item for _, item in cands[:max_items]]

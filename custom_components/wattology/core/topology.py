"""Meter topology discovery and controllable/metered entity discovery.

Detects single-meter, 2-phase split-phase, 3-phase, and per-circuit panel
topologies using conservation of energy across power history and Home
Assistant device_id groupings, with a static fallback when history is absent.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .model import (
    DEFAULT_EXCLUDE_SUBSTRINGS,
    GENERATED_POWER_SENSOR_SUFFIXES,
    VIRTUAL_UNMONITORED_CHANNEL,
    _NON_DIMMABLE_COLOR_MODES,
    _POWER_UNIT_TO_W,
    _channel_short_label,
    _extract_series,
    _extract_watts_arrays,
    _safe_float_watts,
    _state_to_feature,
    estimate_sensor_period_s,
    slugify_area,
    solve_nnls,
)

_PROBE_DEVICE_DOMAINS: tuple[str, ...] = (
    "light",
    "switch",
    "fan",
    "climate",
    "water_heater",
    "humidifier",
    "media_player",
)


def select_topology_probe_devices(
    states: list[dict[str, Any]],
    entity_category_map: dict[str, str] | None = None,
    *,
    max_devices: int = 30,
) -> list[str]:
    """Select a lightweight sample of controllable entities for topology disambiguation."""
    all_devs = discover_entity_ids(
        states,
        domains=list(_PROBE_DEVICE_DOMAINS),
        entity_category_map=entity_category_map,
    )
    if len(all_devs) <= max_devices:
        return all_devs
    # Prefer lights and switches first (most frequent, clean step transitions)
    priority = [e for e in all_devs if e.startswith(("light.", "switch."))]
    rest = [e for e in all_devs if not e.startswith(("light.", "switch."))]
    return (priority + rest)[:max_devices]


def _extract_device_toggle_events(
    history_by_entity: dict[str, Any],
    *,
    cluster_window_s: float = 5.0,
) -> list[tuple[float, float]]:
    """Extract clustered `(timestamp, sign)` indoor ON (+1) / OFF (-1) toggle events."""
    raw_events: list[tuple[float, float]] = []
    for eid, rows in history_by_entity.items():
        if not rows or "." not in str(eid):
            continue
        dom = str(eid).split(".", 1)[0]
        if dom not in _PROBE_DEVICE_DOMAINS:
            continue
        pts = _extract_series(rows, lambda r, _e=str(eid): _state_to_feature(_e, r))
        if len(pts) < 2:
            continue
        prev_v = pts[0][1]
        for t_ev, v in pts[1:]:
            if abs(v - prev_v) >= 0.5:
                raw_events.append((t_ev, 1.0 if v > prev_v else -1.0))
            prev_v = v

    if not raw_events:
        return []
    raw_events.sort(key=lambda x: x[0])

    # Cluster near-simultaneous toggles (e.g. an automation turning on 10 lights at once)
    clustered: list[tuple[float, float]] = []
    grp_t: list[float] = [raw_events[0][0]]
    grp_s: list[float] = [raw_events[0][1]]
    for t_ev, sgn in raw_events[1:]:
        if (t_ev - grp_t[-1]) <= cluster_window_s:
            grp_t.append(t_ev)
            grp_s.append(sgn)
        else:
            if all(s == grp_s[0] for s in grp_s):
                clustered.append((grp_t[0], grp_s[0]))
            grp_t = [t_ev]
            grp_s = [sgn]
    if all(s == grp_s[0] for s in grp_s):
        clustered.append((grp_t[0], grp_s[0]))
    return clustered


def _score_sensor_device_responsiveness(
    ts_arr: np.ndarray,
    val_arr: np.ndarray,
    toggle_events: list[tuple[float, float]],
) -> tuple[int, int, int, float, float]:
    """Measure how consistently a power sensor moves positively with indoor device toggles.

    Returns `(n_eval, n_pos, n_neg, z_score, median_signed_delta_w)`.
    """
    if len(ts_arr) < 2 or not toggle_events:
        return 0, 0, 0, 0.0, 0.0

    sensor_period_s = estimate_sensor_period_s(ts_arr)
    post_win_s = max(30.0, min(90.0, 1.25 * sensor_period_s))
    ext_win_s = max(60.0, min(180.0, 2.5 * sensor_period_s))
    pre_max_age_s = max(300.0, 5.0 * sensor_period_s)

    signed_deltas: list[float] = []
    n_pos = 0
    n_neg = 0
    n_ev = len(toggle_events)
    for k, (t_ev, sign) in enumerate(toggle_events):
        next_t = toggle_events[k + 1][0] if (k + 1) < n_ev else float("inf")
        idx_pre = int(np.searchsorted(ts_arr, t_ev - 0.1, side="right")) - 1
        if idx_pre < 0 or (t_ev - float(ts_arr[idx_pre])) > pre_max_age_s:
            continue

        post_cap = min(t_ev + post_win_s, next_t - 0.5)
        idx_post = int(np.searchsorted(ts_arr, post_cap, side="right")) - 1
        if idx_post < 0 or float(ts_arr[idx_post]) < t_ev:
            ext_cap = min(t_ev + ext_win_s, next_t - 0.5)
            idx_post = int(np.searchsorted(ts_arr, ext_cap, side="right")) - 1

        if idx_post < 0 or float(ts_arr[idx_post]) < t_ev:
            delta = 0.0
        else:
            delta = sign * (float(val_arr[idx_post]) - float(val_arr[idx_pre]))
        signed_deltas.append(delta)
        if delta >= 3.0:
            n_pos += 1
        elif delta <= -3.0:
            n_neg += 1

    n_eval = len(signed_deltas)
    n_sig = n_pos + n_neg
    z_score = ((n_pos - n_neg) / math.sqrt(n_sig)) if n_sig > 0 else 0.0
    med_delta = float(np.median(signed_deltas)) if signed_deltas else 0.0
    return n_eval, n_pos, n_neg, z_score, med_delta

_WHOLE_HOUSE_KEYWORDS = (
    "clamp_meter",
    "whole_house",
    "grid_power",
    "mains_power",
    "total_power",
    "home_power",
    "panel_power",
    "meter_power",
)

_AGGREGATE_SUFFIXES = ("_total", "_mains", "_all", "_sum", "_balance", "_net")

_PHASE_3_SUFFIX_SETS: tuple[tuple[str, str, str], ...] = (
    ("_a", "_b", "_c"),
    ("_l1", "_l2", "_l3"),
    ("_phase_1", "_phase_2", "_phase_3"),
    ("_phase_a", "_phase_b", "_phase_c"),
    ("_1", "_2", "_3"),
)

_PHASE_2_SUFFIX_SETS: tuple[tuple[str, str], ...] = (
    ("_a", "_b"),
    ("_l1", "_l2"),
    ("_phase_1", "_phase_2"),
    ("_phase_a", "_phase_b"),
    ("_leg_1", "_leg_2"),
    ("_leg1", "_leg2"),
    ("_1", "_2"),
)

def extract_circuit_phase_map(
    model_or_topo: dict[str, Any] | None,
) -> tuple[list[str], dict[str, list[str]]]:
    """Extract `(main_phases, circuit_sensors)` from a detected topology or saved model.

    Maps every auto-detected topology (`single`, `2-phase`, `3-phase`, `per-circuit`,
    `hybrid`) 1-to-1 into the manual configuration fields so everything can be inspected
    and overridden cleanly:
      - `main_phases`: list of main AC phase sensor entity_ids (empty for single / pure per-circuit)
      - `circuit_sensors`: `{circuit_entity_id: [parent_phase_ids...]}`
    """
    if not isinstance(model_or_topo, dict):
        return [], {}
    topo = model_or_topo.get("meter_topology") if "meter_topology" in model_or_topo else model_or_topo
    topo = topo if isinstance(topo, dict) else {}

    monitored = [
        str(c)
        for c in (model_or_topo.get("monitored_circuits") or topo.get("monitored_circuits") or [])
        if c and not str(c).startswith("virtual:")
    ]
    v_res = model_or_topo.get("virtual_phase_residuals") or topo.get("virtual_phase_residuals") or {}
    parent_phases = [
        str(p)
        for p in (model_or_topo.get("parent_phase_sensors") or topo.get("parent_phase_sensors") or [])
        if p and not str(p).startswith("virtual:")
    ]
    raw_phases = [
        str(p)
        for p in (model_or_topo.get("phase_sensors") or topo.get("phase_sensors") or [])
        if p and not str(p).startswith("virtual:")
    ]

    if monitored:
        main_phases = list(dict.fromkeys(parent_phases))
        main_set = set(main_phases)
        circuit_map: dict[str, list[str]] = {}
        for c in dict.fromkeys(monitored):
            parents: list[str] = []
            for recipe in v_res.values():
                if not isinstance(recipe, dict):
                    continue
                parent = str(recipe.get("parent") or "")
                sub = recipe.get("subtract") or {}
                if parent in main_set and float(sub.get(c, 0.0) or 0.0) > 0.0 and parent not in parents:
                    parents.append(parent)
            circuit_map[c] = parents
        return main_phases, circuit_map

    return list(dict.fromkeys(raw_phases)), {}


def compile_manual_topology(
    total_sensor: str,
    main_phases: list[str],
    circuit_sensors: dict[str, list[str]],
) -> dict[str, Any]:
    """Compile manual `(total_sensor, main_phases, circuit_sensors)` into a full topology dict.

    Supports all 5 layouts (`single`, `2-phase`, `3-phase`, `per-circuit`, and `hybrid`
    with explicit per-circuit parent-phase assignments for 120V single-phase and 240V
    two-phase circuits) with zero double-counting.
    """
    tot_clean = str(total_sensor or "").strip()
    if tot_clean.lower() == "auto":
        tot_clean = ""
    phases = [
        str(p).strip()
        for p in dict.fromkeys(main_phases or [])
        if str(p).strip() and not str(p).strip().startswith("virtual:")
    ]
    phase_set = set(phases)
    circuits: dict[str, list[str]] = {}
    for c_raw, p_list in (circuit_sensors or {}).items():
        c = str(c_raw).strip()
        if not c or c.startswith("virtual:") or c in phase_set or c == tot_clean:
            continue
        valid_parents = [str(p).strip() for p in dict.fromkeys(p_list or []) if str(p).strip() in phase_set]
        circuits[c] = valid_parents

    if not circuits:
        n_ch = len(phases)
        t_label = "single" if n_ch == 0 else ("2-phase" if n_ch == 2 else ("3-phase" if n_ch == 3 else f"{n_ch}-phase"))
        eff_tot = tot_clean or ("virtual:sum_of_phases" if phases else "auto")
        return {
            "topology": t_label,
            "total_sensor": eff_tot,
            "phase_sensors": phases,
            "description": f"Configured {t_label} ({n_ch or 1} channel{'s' if (n_ch or 1) != 1 else ''})",
        }

    monitored = list(circuits.keys())
    if phases:
        # Hybrid: main AC phases + monitored sub-circuits with per-phase unmonitored residuals
        eff_tot = tot_clean or "virtual:sum_of_phases"
        v_res: dict[str, dict[str, Any]] = {}
        residual_channels: list[str] = []
        for p in phases:
            sub: dict[str, float] = {}
            for c in monitored:
                c_parents = circuits[c]
                if c_parents:
                    if p in c_parents:
                        sub[c] = round(1.0 / len(c_parents), 4)
                else:
                    # Unassigned circuit under hybrid: split equally across main phases
                    sub[c] = round(1.0 / len(phases), 4)
            if sub:
                slug = p.split(".", 1)[-1]
                v_name = f"virtual:unmonitored_{slug}"
                v_res[v_name] = {"parent": p, "subtract": sub}
                residual_channels.append(v_name)
            else:
                residual_channels.append(p)
        return {
            "topology": "hybrid",
            "total_sensor": eff_tot,
            "phase_sensors": monitored + residual_channels,
            "parent_phase_sensors": phases,
            "monitored_circuits": monitored,
            "virtual_phase_residuals": v_res,
            "description": f"Configured hybrid ({len(phases)} phases + {len(monitored)} circuits)",
        }

    # Per-circuit (no main phase clamps)
    if tot_clean and not tot_clean.startswith("virtual:"):
        v_res = {"virtual:unmonitored": {"parent": tot_clean, "subtract": {c: 1.0 for c in monitored}}}
        eff_channels = monitored + ["virtual:unmonitored"]
        eff_tot = tot_clean
    else:
        v_res = {}
        eff_channels = list(monitored)
        eff_tot = "virtual:sum_of_phases"
    return {
        "topology": "per-circuit",
        "total_sensor": eff_tot,
        "phase_sensors": eff_channels,
        "monitored_circuits": monitored,
        "virtual_phase_residuals": v_res,
        "description": f"Configured per-circuit ({len(monitored)} circuits)",
    }


def check_recorder_config_warnings(
    recorder_info: dict[str, Any] | None,
    total_sensor: str,
    phase_sensors: list[str] | None = None,
    device_ids: list[str] | None = None,
) -> list[str]:
    """Return actionable warnings when HA recorder retention or filters starve Wattology of history."""
    if not isinstance(recorder_info, dict) or not recorder_info:
        return []
    warnings: list[str] = []
    excluded = {str(e) for e in (recorder_info.get("excluded_entities") or []) if e}

    tot = str(total_sensor or "").strip()
    if tot and tot.lower() != "auto" and not tot.startswith("virtual:") and tot in excluded:
        warnings.append(
            f"{tot} is excluded from Home Assistant's recorder — Wattology cannot learn loads until it is recorded in your recorder configuration."
        )

    real_phases = [
        str(p).strip()
        for p in (phase_sensors or [])
        if str(p).strip() and not str(p).strip().startswith("virtual:")
    ]
    excl_phases = [p for p in real_phases if p in excluded]
    if excl_phases:
        preview = ", ".join(excl_phases[:4]) + (f" (+{len(excl_phases) - 4} more)" if len(excl_phases) > 4 else "")
        warnings.append(
            f"Configured phase/circuit sensor(s) ({preview}) are excluded from Home Assistant's recorder."
        )

    devs = [str(d) for d in (device_ids or []) if d]
    if devs and excluded:
        n_excl = sum(1 for d in devs if d in excluded)
        if n_excl > 0 and ((n_excl / len(devs)) >= 0.50 and (len(devs) >= 5 or n_excl == len(devs))):
            warnings.append(
                f"{n_excl} of {len(devs)} tracked controllable devices are excluded from Home Assistant's recorder — check your recorder include/exclude rules."
            )

    raw_days = recorder_info.get("keep_days")
    if raw_days is not None:
        try:
            keep_days = int(raw_days)
            if 0 < keep_days < 7:
                warnings.append(
                    f"Home Assistant recorder retention (purge_keep_days={keep_days}) is under 7 days. "
                    "Increasing it to at least 10 days improves modeled wattage accuracy for rarely used devices."
                )
        except (TypeError, ValueError):
            pass
    return warnings


def check_net_solar_meter_warnings(
    total_sensor: str,
    y_total: np.ndarray,
) -> list[str]:
    """Warn when the whole-house total meter regularly goes negative (net grid export with PV/battery)."""
    if not total_sensor or total_sensor.startswith("virtual:") or len(y_total) < 20:
        return []
    neg_frac = float(np.mean(y_total < -50.0))
    min_w = float(np.min(y_total))
    if neg_frac >= 0.05 and min_w <= -100.0:
        return [
            f"{total_sensor} reports negative power ({neg_frac * 100:.0f}% of readings, down to {min_w:.0f} W), "
            "indicating net grid import/export with solar or battery. "
            "Solar swings add noise to modeled device wattages; if available, select a whole-house consumption sensor instead of net grid power."
        ]
    return []


def check_phase_sum_warnings(
    total_sensor: str,
    phase_sensors: list[str],
    y_total: np.ndarray,
    y_phases: dict[str, np.ndarray],
) -> list[str]:
    """Return warning(s) when configured phase/circuit sensors do not add up to total_sensor.

    Shared by both `PowerEstimator.fit()` and live Settings topology validation so
    users get immediate, identical feedback before and during learning.
    """
    if not phase_sensors or not total_sensor or total_sensor.startswith("virtual:"):
        return []
    if len(y_total) < 20 or not isinstance(y_phases, dict):
        return []
    phase_arrays = [y_phases[ps] for ps in phase_sensors if ps in y_phases]
    if not phase_arrays:
        return []
    ph_sum = np.sum(np.vstack(phase_arrays), axis=0)
    diff_ps = y_total - ph_sum
    abs_diff_ps = np.abs(diff_ps)
    q95_ps = float(np.percentile(abs_diff_ps, 95))
    keep_ps = abs_diff_ps <= max(q95_ps, 1e-6)
    t_eval = y_total[keep_ps]
    d_eval = diff_ps[keep_ps]
    ss_res_ps = float(np.sum(d_eval * d_eval))
    ss_tot_ps = float(np.sum((t_eval - float(np.mean(t_eval))) ** 2))
    r2_ps = (1.0 - ss_res_ps / ss_tot_ps) if ss_tot_ps > 1e-6 else (1.0 if ss_res_ps < 1.0 else 0.0)
    med_err_ps = float(np.median(abs_diff_ps))
    med_tot_ps = max(float(np.median(np.abs(y_total))), 1.0)
    if r2_ps < 0.85 and med_err_ps > 50.0 and (med_err_ps / med_tot_ps) > 0.15:
        real_neg = any(
            float(np.mean(y_phases[ps] < -25.0)) > 0.05
            for ps in phase_sensors
            if not ps.startswith("virtual:") and ps in y_phases
        )
        if real_neg:
            return [
                f"Configured phase/circuit sensors do not add up to {total_sensor} "
                f"(R²={r2_ps:.2f}, median gap {med_err_ps:.0f} W) and go negative "
                "(likely grid import/export with PV or battery). "
                "Consider switching to single-meter mode (clear Phases in Configure)."
            ]
        return [
            f"Configured phase/circuit sensors do not add up to {total_sensor} "
            f"(R²={r2_ps:.2f}, median gap {med_err_ps:.0f} W). "
            "Check your phase/circuit configuration or try single-meter mode."
        ]
    return []


def validate_topology_from_history(
    total_sensor: str,
    phase_sensors: list[str],
    circuit_sensors: dict[str, list[str]] | None,
    history_by_entity: dict[str, list[dict[str, Any]]],
) -> list[str]:
    """Fast history-backed validation of a proposed `(total, phases, circuits)` config.

    Only requires recorder history for the configured power sensors (typically 2–6
    entities over 48h), allowing instant feedback in the Settings UI before or while
    full model learning runs.
    """
    tot = str(total_sensor or "").strip()
    if not tot or tot.lower() == "auto" or tot.startswith("virtual:"):
        return []
    topo = compile_manual_topology(tot, phase_sensors or [], circuit_sensors or {})
    eff_phases = [str(p) for p in (topo.get("phase_sensors") or []) if p]
    v_res = dict(topo.get("virtual_phase_residuals") or {})
    real_channels = list(
        dict.fromkeys(
            [str(p).strip() for p in (phase_sensors or []) if str(p).strip() and not str(p).strip().startswith("virtual:")]
            + [str(c).strip() for c in (circuit_sensors or {}).keys() if str(c).strip() and not str(c).strip().startswith("virtual:")]
        )
    )
    t_tot, w_tot = _extract_watts_arrays(history_by_entity.get(tot, []))
    if len(t_tot) < 20:
        return []

    if not real_channels:
        return check_net_solar_meter_warnings(tot, w_tot)

    warnings: list[str] = []
    tot_n = len(t_tot)
    series_by_id: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    dropped_short: set[str] = set()
    latest_start = float(t_tot[0])

    for ps in real_channels:
        t_ps, w_ps = _extract_watts_arrays(history_by_entity.get(ps, []))
        if len(t_ps) == 0:
            loss_frac = 1.0
        else:
            kept_n = int(np.sum(t_tot >= t_ps[0]))
            loss_frac = 1.0 - (kept_n / tot_n)
        if loss_frac > 0.70:
            dropped_short.add(ps)
            warnings.append(
                f"Skipped {ps} because its history starts late and would drop "
                f"{loss_frac * 100:.0f}% of training events."
            )
        else:
            if loss_frac >= 0.25:
                warnings.append(
                    f"{ps} has shorter history than {tot} "
                    f"(trimmed {loss_frac * 100:.0f}% of training events)."
                )
            series_by_id[ps] = (t_ps, w_ps)
            if float(t_ps[0]) > latest_start:
                latest_start = float(t_ps[0])

    surviving_real = [ps for ps in real_channels if ps not in dropped_short]
    if not surviving_real:
        return warnings

    mask = t_tot >= latest_start
    t_eval = t_tot[mask]
    y_tot_eval = w_tot[mask]
    if len(t_eval) < 20:
        return warnings

    y_real: dict[str, np.ndarray] = {tot: y_tot_eval}
    for ps in surviving_real:
        t_ps, w_ps = series_by_id[ps]
        idx = np.clip(np.searchsorted(t_ps, t_eval, side="right") - 1, 0, len(w_ps) - 1)
        y_real[ps] = w_ps[idx]

    y_phases: dict[str, np.ndarray] = {}
    eval_channels: list[str] = []
    for ch in eff_phases:
        if ch.startswith("virtual:"):
            recipe = v_res.get(ch)
            if not isinstance(recipe, dict):
                continue
            parent = str(recipe.get("parent") or "")
            if parent not in y_real:
                continue
            arr = y_real[parent].copy()
            for sub_id, coeff in (recipe.get("subtract") or {}).items():
                if sub_id in y_real:
                    arr = arr - float(coeff) * y_real[sub_id]
            y_phases[ch] = np.maximum(0.0, arr)
            eval_channels.append(ch)
        elif ch in y_real:
            y_phases[ch] = y_real[ch]
            eval_channels.append(ch)

    warnings.extend(check_net_solar_meter_warnings(tot, y_tot_eval))
    warnings.extend(check_phase_sum_warnings(tot, eval_channels, y_tot_eval, y_phases))
    return warnings


def _discover_topology_from_history(
    all_power: list[str],
    states_by_id: dict[str, dict[str, Any]],
    history_by_entity: dict[str, list[dict[str, Any]]],
    device_map: dict[str, str] | None = None,
    exclude_generation: set[str] | None = None,
) -> dict[str, Any] | None:
    """Physics- and device-registry-based meter topology detector using history.

    Methodology
    -----------
    Rather than relying on brittle entity-name/prefix heuristics (which break
    whenever circuits are renamed to room/appliance names on Emporia Vue, Span,
    or IotaWatt, or when unrelated smart plugs share a generic prefix like
    `sensor.smart_*`), this detector uses conservation of energy and Home
    Assistant's device registry (`device_id`) across aligned power history:

      1. **Grid alignment (LOCF)**: Extract `(timestamp, watts)` for all
         candidate power sensors (scaling `kW`/`mW` -> `W`), trim leading and
         trailing 2% of the union timestamp span so sensors have settled,
         subsample to <= 800 timestamps, and align each series via last-
         observation-carried-forward (excluding sensors missing > 25% at start).
      2. **Mirror deduplication**: Drop identical duplicate entities sharing a
         `device_id` (`median(|y_i - y_j|) <= max(2 W, 2% of scale)`), preferring
         `*_power` over `*_instantaneous_demand`.
      3. **Whole-house total detection (upper-bound dominance)**: A whole-house
         total sensor `T` must upper-bound all other candidates
         (`T(t) >= max_{j != T} S_j(t) - tol`, with `tol = max(20 W, 5%)`) on
         >= 85% of non-negative samples (tolerating occasional solar export).
         Ties are broken by 90th-percentile power.
      4. **Additive leaf-partition discovery (`sum(C_i(t)) ≈ T(t)`)**:
         Validates conservation with `R² >= 0.95` and `median(|T - sum|) <= 15 W`
         (or <= 8% of `median(|T|)`):
           a. *Same-`device_id` siblings*: Checked first (e.g., 3-phase clamp
              meter whose total and A/B/C channels live on one device).
           b. *General NNLS partition*: `solve_nnls(Y_others, y_T, ridge=1e-4)`
              selecting channels with weight in `[0.75, 1.25]` (handles renamed
              circuits across separate child devices with zero shared prefix).
           c. *Recursive nested sub-panel expansion*: Any selected channel that
              is itself an exact additive sum (`R² >= 0.98`, residual <= 10 W
              or 5%) of >= 2 unused channels (e.g. a main sub-panel feeding
              individual breakers) is replaced by its leaf channels (up to
              depth 3).
           d. *Greedy residual completion*: Recovers small nearly-constant
              circuits (e.g. a 9 W utility plug or 40 W network rack) that
              coordinate-descent NNLS can under-weight when collinear with a
              nested sub-panel, adding an unused channel only if it cuts
              residual sum-of-squares by >= 20% without overshooting (`>= -5 W`
              on >= 90% of samples).
         Partition size `K` maps directly to topology: `K == 2` -> `2-phase`,
         `K == 3` -> `3-phase`, `K >= 4` -> `per-circuit`; otherwise `single`.
      5. **No-total-sensor fallback (`device_id` group)**: If no single sensor
         dominates, checks multi-channel `device_id` groups (`len >= 2`) whose
         sum dominates all external sensors (>= 85%) and is active (`> 5 W` on
         >= 50% of samples).
      6. **Negative guards**: Raises `ValueError` when no single sensor or
         multi-channel device dominates (only independent smart plugs), or when
         a lone sensor without whole-house keywords is near `0 W` for > 50% of
         history (intermittent appliance such as an AC or dishwasher).

    Offline Validation Results (AMPds2 `Electricity_P`, 4,320 1-min rows)
    ---------------------------------------------------------------------
    Tested offline on 3 days of real 1-minute Canadian residential power data
    (AMPds2, DOI:10.7910/DVN/FIE0S4, 23 meters) with all entities renamed to
    unrelated HA names (zero shared prefixes):

      - **Full nested panel** (`WHE` + nested `MHE` sub-panel + 20 active leaf
        circuits + 1 always-0 W circuit `EBE` + `UNE` balance):
        Detected `per-circuit` (20 active circuits; `MHE` expanded to leaves;
        0 W `EBE` omitted), `R² = 1.0000`, median residual `0.0 W`.
      - **Partial panel** (`WHE` + 19 circuits, missing unmetered `UNE`):
        Detected `per-circuit` with synthesized `virtual:unmonitored` residual
        channel (`y_unmonitored = max(0, total - sum(circuits))`), preserving
        100% of whole-house load while keeping per-circuit SNR.
      - **3-phase** (renamed `red/black/blue` lines + 4 smart plugs):
        Detected `3-phase` (3 channels), `R² = 1.0000`, median residual `0.0 W`.
      - **2-phase split-phase without total** (2 legs on same `device_id` +
        4 smart plugs):
        Detected `2-phase` (2 channels), sum dominance `100%`, `p90 = 2729 W`.
      - **Single whole-house meter** (`WHE` + 4 smart plugs):
        Detected `single` (1 channel), dominance `100%`, `p90 = 2729 W`.
      - **Negative — 4 smart plugs only** (no whole-house meter):
        Cleanly rejected with `ValueError`.
      - **Negative — lone intermittent appliance** (dishwasher only, `0 W` for
        97% of history):
        Cleanly rejected with `ValueError`.

    Returns `None` only when history is too sparse (< 5 aligned timestamps) so
    the caller can fall back to static state inspection.
    """
    dev_map = device_map or {}

    # 1. Extract (ts, watts) series for every candidate power sensor.
    series_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    all_ts: list[np.ndarray] = []
    for eid in all_power:
        rows = history_by_entity.get(eid) or []
        if not rows:
            continue
        default_unit = str(
            ((states_by_id.get(eid) or {}).get("attributes") or {}).get("unit_of_measurement")
            or "W"
        ).strip()
        pts = _extract_series(rows, lambda r, du=default_unit: _safe_float_watts(r, default_unit=du))
        if len(pts) < 2:
            continue
        ts_arr = np.fromiter((p[0] for p in pts), dtype=float, count=len(pts))
        val_arr = np.fromiter((p[1] for p in pts), dtype=float, count=len(pts))
        series_map[eid] = (ts_arr, val_arr)
        all_ts.append(ts_arr)

    if not series_map:
        return None

    union_ts = np.unique(np.concatenate(all_ts))
    if len(union_ts) < 5:
        return None

    # Trim extreme leading/trailing 2% so sensors have settled, then subsample <= 800 pts.
    lo = int(0.02 * len(union_ts))
    hi = max(lo + 5, int(0.98 * len(union_ts)))
    grid_ts = union_ts[lo:hi]
    if len(grid_ts) > 800:
        idx_sub = np.linspace(0, len(grid_ts) - 1, 800, dtype=int)
        grid_ts = grid_ts[idx_sub]
    span = float(grid_ts[-1] - grid_ts[0])

    # Align each series onto grid_ts via step-hold (LOCF), backfilling brief startup gaps.
    active_ids: list[str] = []
    cols: list[np.ndarray] = []
    for eid in sorted(series_map.keys()):
        ts_arr, val_arr = series_map[eid]
        if span > 0 and float(ts_arr[0] - grid_ts[0]) > 0.25 * span:
            continue
        pos = np.searchsorted(ts_arr, grid_ts, side="right") - 1
        pos = np.clip(pos, 0, len(val_arr) - 1)
        cols.append(val_arr[pos])
        active_ids.append(eid)

    if not active_ids:
        return None

    Y = np.column_stack(cols)
    n_samples, n_sensors = Y.shape

    # 2. Deduplicate identical mirror entities on the same device_id.
    dropped: set[int] = set()
    by_dev: dict[str, list[int]] = {}
    for idx, eid in enumerate(active_ids):
        did = dev_map.get(eid, "")
        if did:
            by_dev.setdefault(did, []).append(idx)
    for did, idxs in by_dev.items():
        if len(idxs) < 2:
            continue
        for a_pos in range(len(idxs)):
            i = idxs[a_pos]
            if i in dropped:
                continue
            for b_pos in range(a_pos + 1, len(idxs)):
                j = idxs[b_pos]
                if j in dropped:
                    continue
                # Compare strictly on active samples (|y| > 5 W) so two unrelated
                # low-duty circuits on the same breaker panel (e.g., microwave and
                # kettle each active <2.5% of the window) are never confused for mirrors.
                yi = Y[:, i]
                yj = Y[:, j]
                active_pair = (np.abs(yi) > 5.0) | (np.abs(yj) > 5.0)
                if int(np.sum(active_pair)) < 5:
                    continue
                yi_a = yi[active_pair]
                yj_a = yj[active_pair]
                p95_scale = max(
                    float(np.percentile(np.abs(yi_a), 95)),
                    float(np.percentile(np.abs(yj_a), 95)),
                    1.0,
                )
                p95_diff = float(np.percentile(np.abs(yi_a - yj_a), 95))
                if p95_diff <= max(2.0, 0.02 * p95_scale):
                    if float(np.std(yi_a)) > 2.0 and float(np.std(yj_a)) > 2.0:
                        corr = float(np.corrcoef(yi_a, yj_a)[0, 1])
                        if not np.isfinite(corr) or corr < 0.98:
                            continue
                    ei, ej = active_ids[i], active_ids[j]
                    # Prefer *_power over *_instantaneous_demand; otherwise keep earlier name.
                    if "instantaneous_demand" in ei and "instantaneous_demand" not in ej:
                        dropped.add(i)
                        break
                    dropped.add(j)

    keep_idxs = [i for i in range(n_sensors) if i not in dropped]
    if len(keep_idxs) < n_sensors:
        active_ids = [active_ids[i] for i in keep_idxs]
        Y = Y[:, keep_idxs]
        n_sensors = len(active_ids)

    # 2b. Language-independent physics classification: flag flat or monotonically
    #     non-decreasing high-value sensors (e.g., monthly peak demand like 6,040 W
    #     in any language). Keep them in `Y` (a quiet phase like 220 W standby can
    #     still participate in an additive sum), but exclude them from total-meter
    #     dominance competition so a monthly peak can never mask the real live total.
    static_peak_idxs: set[int] = set()
    if n_sensors > 1 and n_samples >= 10:
        for i in range(n_sensors):
            yi = Y[:, i]
            diffs = np.diff(yi)
            std_y = float(np.std(yi))
            med_abs = float(np.median(np.abs(yi)))
            n_down = int(np.sum(diffs < -2.0))
            n_up = int(np.sum(diffs > 2.0))
            if med_abs > 50.0 and (std_y < 1.0 or (n_down == 0 and n_up <= 5)):
                static_peak_idxs.add(i)
        if len(static_peak_idxs) == n_sensors:
            static_peak_idxs.clear()

    # 2c. Flag unambiguous generation/PV/export sensors so solar generation (e.g. 3 kW PV
    #     while house draws 400 W) neither masks the real house total in dominance
    #     competition nor gets treated as a load circuit in cross-device partitions.
    _GEN_SUBSTRINGS = (
        "solar", "pv_power", "photovoltaic", "feed_in", "feedin",
        "grid_return", "zonnepaneel", "opwek", "teruglevering",
        "erzeugung", "einspeisung",
    )
    excl_gen_set = {str(e) for e in (exclude_generation or ()) if e}
    generation_idxs: set[int] = set()
    for i in range(n_sensors):
        if active_ids[i] in excl_gen_set:
            generation_idxs.add(i)
            continue
        eid_low = active_ids[i].lower()
        fn_low = str(
            ((states_by_id.get(active_ids[i]) or {}).get("attributes") or {}).get("friendly_name") or ""
        ).lower().replace(" ", "_")
        if any(sub in eid_low or sub in fn_low for sub in _GEN_SUBSTRINGS):
            generation_idxs.add(i)
    if len(generation_idxs) == n_sensors:
        generation_idxs.clear()

    def _check_additive_sum(
        target_y: np.ndarray,
        chan_idxs: list[int],
        *,
        min_r2: float = 0.95,
        max_abs_err: float = 15.0,
        max_rel_err: float = 0.08,
    ) -> tuple[bool, float, float]:
        if len(chan_idxs) < 2:
            return False, 0.0, float("inf")
        s = Y[:, chan_idxs].sum(axis=1)
        diff = target_y - s
        abs_diff = np.abs(diff)
        med_err = float(np.median(abs_diff))
        med_y = max(float(np.median(np.abs(target_y))), 1.0)
        # Trim the top 5% largest |diff| samples before computing R^2 so
        # asynchronous staggered-timestamp meters (where Total and A/B/C report
        # 0.5-2s apart during a 3000W appliance jump) don't fail R^2.
        if len(diff) >= 20:
            q95 = float(np.percentile(abs_diff, 95))
            keep = abs_diff <= max(q95, 1e-6)
            t_eval = target_y[keep]
            d_eval = diff[keep]
        else:
            t_eval = target_y
            d_eval = diff
        ss_res = float(np.sum(d_eval * d_eval))
        ss_tot = float(np.sum((t_eval - float(np.mean(t_eval))) ** 2))
        r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-6 else (1.0 if ss_res < 1.0 else 0.0)
        ok = (r2 >= min_r2) and (med_err <= max_abs_err or (med_err / med_y) <= max_rel_err)
        return ok, r2, med_err

    def _find_leaf_partition(target_idx: int, other_idxs: list[int]) -> tuple[list[int], float, float] | None:
        if len(other_idxs) < 2:
            return None
        target_y = Y[:, target_idx]
        target_dev = dev_map.get(active_ids[target_idx], "")

        # Priority A: exact same-device_id siblings (e.g. clamp meter total + A/B/C).
        partition: list[int] | None = None
        if target_dev:
            sibs = [i for i in other_idxs if dev_map.get(active_ids[i], "") == target_dev]
            if len(sibs) >= 2:
                ok, _, _ = _check_additive_sum(target_y, sibs)
                if ok:
                    partition = list(sibs)

        # Priority B: general additive partition via NNLS across non-negative load candidates
        # (handles renamed Emporia Vue / Span / IotaWatt circuits on separate child devices,
        # while rejecting supply-side energy balances like Home = Grid + PV + Battery where
        # exporting grid phases or charging batteries go significantly negative).
        def _is_load_circuit_candidate(idx: int) -> bool:
            yi = Y[:, idx]
            if float(np.mean(yi < -25.0)) > 0.05:
                return False
            if idx in generation_idxs:
                return False
            return True

        pool_idxs = list(other_idxs)
        if partition is None:
            load_cands = [i for i in other_idxs if _is_load_circuit_candidate(i)]
            pool_idxs = load_cands
            if len(load_cands) >= 2:
                w = solve_nnls(Y[:, load_cands], target_y, ridge=1e-4, has_intercept=False)
                sel = [load_cands[k] for k, wk in enumerate(w) if 0.75 <= wk <= 1.25]
                if len(sel) >= 2:
                    ok, _, _ = _check_additive_sum(target_y, sel)
                    if ok:
                        partition = sel

        if partition is None:
            return None

        # Recursively expand any nested sub-panel (e.g. Main House -> 19 breakers)
        # into its leaf channels when the sub-panel is itself an exact additive sum.
        used = {target_idx, *partition}
        for _ in range(3):
            expanded = False
            new_part: list[int] = []
            for c in partition:
                rem = [i for i in pool_idxs if i not in used]
                sub_found: list[int] | None = None
                if len(rem) >= 2:
                    w_sub = solve_nnls(Y[:, rem], Y[:, c], ridge=1e-4, has_intercept=False)
                    sub = [rem[k] for k, wk in enumerate(w_sub) if 0.75 <= wk <= 1.25]
                    if len(sub) >= 2:
                        ok_sub, _, _ = _check_additive_sum(
                            Y[:, c], sub, min_r2=0.98, max_abs_err=10.0, max_rel_err=0.05
                        )
                        if ok_sub:
                            sub_found = sub
                if sub_found is not None:
                    new_part.extend(sub_found)
                    used.update(sub_found)
                    expanded = True
                else:
                    new_part.append(c)
            partition = new_part
            if not expanded:
                break

        # Greedy residual completion: recover small nearly-constant circuits
        # (e.g. a 40W network rack or 9W utility plug) that coordinate-descent
        # NNLS may under-weight when collinear with a nested sub-panel.
        for _ in range(len(pool_idxs)):
            res = target_y - Y[:, partition].sum(axis=1)
            cur_ss = float(np.sum(res * res))
            if cur_ss <= 1e-6:
                break
            best_add: tuple[float, int] | None = None
            for i in pool_idxs:
                if i in used:
                    continue
                yi = Y[:, i]
                if float(np.max(np.abs(yi))) <= 1e-6:
                    continue
                new_res = res - yi
                new_ss = float(np.sum(new_res * new_res))
                # Must strictly reduce residual SS by at least 20% and not overshoot.
                if new_ss < 0.80 * cur_ss and float(np.mean(new_res >= -5.0)) >= 0.90:
                    if best_add is None or new_ss < best_add[0]:
                        best_add = (new_ss, i)
            if best_add is None:
                break
            partition.append(best_add[1])
            used.add(best_add[1])

        ok_final, r2_final, med_err_final = _check_additive_sum(target_y, partition)
        if not ok_final:
            return None
        partition = sorted(partition, key=lambda i: active_ids[i])
        return partition, r2_final, med_err_final

    def _topo_label(k: int) -> tuple[str, str]:
        if k == 2:
            return "2-phase", "2-phase split-phase meter (120/240V)"
        if k == 3:
            return "3-phase", "3-phase meter"
        return "per-circuit", f"Per-circuit monitor ({k} circuits)"

    # 3. Compute dominance of each dynamic sensor over all other dynamic candidates.
    #    For a whole-house total T, T(t) >= max_{j != T} S_j(t) - tol on >= 85% of timestamps.
    #    Static/monotonic peak sensors are excluded from dominance competition so a
    #    6,040 W monthly peak never masks a 235 W live total meter.
    dom_candidates = [
        i for i in range(n_sensors) if i not in static_peak_idxs and i not in generation_idxs
    ]
    if not dom_candidates:
        dom_candidates = [i for i in range(n_sensors) if i not in static_peak_idxs]

    # 3a. Device-transition responsiveness: when multiple sensors compete for whole-house
    #     total (e.g. an unlabeled solar/PV/forecast sensor vs real house consumption) and
    #     controllable device history is available, exclude clearly non-responsive sensors
    #     from dominance competition whenever at least one candidate clearly responds to
    #     indoor device toggles. (Kept in `other_idxs` so quiet AC phases stay in partitions.)
    non_responsive_idxs: set[int] = set()
    if len(dom_candidates) >= 2:
        toggle_events = _extract_device_toggle_events(history_by_entity)
        if len(toggle_events) >= 6:
            resp_stats: dict[int, tuple[int, int, int, float, float]] = {}
            responsive_found: set[int] = set()
            for i in dom_candidates:
                t_i, v_i = _extract_watts_arrays(history_by_entity.get(active_ids[i], []))
                st_i = _score_sensor_device_responsiveness(t_i, v_i, toggle_events)
                resp_stats[i] = st_i
                n_ev_i, n_pos_i, n_neg_i, z_i, med_i = st_i
                if n_ev_i >= 6 and n_pos_i >= n_neg_i + 4 and z_i >= 2.0 and med_i >= 3.0:
                    responsive_found.add(i)
            if responsive_found:
                for i in dom_candidates:
                    _, _, _, z_i, med_i = resp_stats[i]
                    if z_i < 0.75 or med_i < 1.0:
                        non_responsive_idxs.add(i)
                filtered_dom = [i for i in dom_candidates if i not in non_responsive_idxs]
                if filtered_dom:
                    dom_candidates = filtered_dom

    dom_scores: list[tuple[float, float, int]] = []
    for i in dom_candidates:
        yi = Y[:, i]
        others = [j for j in dom_candidates if j != i]
        if not others:
            dom = 1.0
        else:
            other_max = np.max(Y[:, others], axis=1)
            tol = np.maximum(20.0, 0.05 * np.maximum(np.abs(yi), np.abs(other_max)))
            # Evaluate on non-negative samples of yi if solar export occasionally goes negative.
            pos_mask = yi >= -5.0
            if int(np.sum(pos_mask)) >= max(5, int(0.5 * n_samples)):
                dom = float(np.mean(yi[pos_mask] >= other_max[pos_mask] - tol[pos_mask]))
            else:
                dom = float(np.mean(yi >= other_max - tol))
        p90 = float(np.percentile(yi, 90))
        dom_scores.append((dom, p90, i))

    # Prefer sensors with dom >= 0.85, breaking ties by highest p90 power.
    dominating = [item for item in dom_scores if item[0] >= 0.85]
    if dominating:
        best_dom, best_p90, t_idx = max(dominating, key=lambda x: (round(x[0], 2), x[1]))
        t_eid = active_ids[t_idx]
        t_y = Y[:, t_idx]
        frac_gt_5 = float(np.mean(np.abs(t_y) > 5.0))
        p10_abs = float(np.percentile(np.abs(t_y), 10))
        t_blob = f"{t_eid} {((states_by_id.get(t_eid) or {}).get('attributes') or {}).get('friendly_name', '')}".lower()
        has_house_kw = any(kw in t_blob for kw in _WHOLE_HOUSE_KEYWORDS)

        # Reject a lone intermittent appliance (e.g. AC or smart plug that is off > 50% of the time).
        if n_sensors == 1 and frac_gt_5 < 0.50 and p10_abs < 5.0 and not has_house_kw:
            raise ValueError(
                f"Only one power sensor found ({t_eid}), but it is near 0 W for "
                f"{(1.0 - frac_gt_5) * 100:.0f}% of history — looks like an individual appliance, "
                "not a whole-house meter. Pass --total-sensor explicitly to override."
            )

        other_idxs = [i for i in range(n_sensors) if i != t_idx]
        part = _find_leaf_partition(t_idx, other_idxs)
        if part is not None:
            chan_idxs, r2, med_err = part
            chan_eids = [active_ids[i] for i in chan_idxs]
            topo_name, label = _topo_label(len(chan_eids))

            # Check for hybrid panel: main phases (2-phase or 3-phase) PLUS partial
            # sub-circuit clamps sharing the same panel device_id.
            if topo_name in ("2-phase", "3-phase"):
                panel_devs = {dev_map.get(t_eid, "")} | {dev_map.get(pe, "") for pe in chan_eids}
                panel_devs.discard("")
                rem_panel = [
                    i
                    for i in other_idxs
                    if i not in chan_idxs
                    and i not in static_peak_idxs
                    and i not in generation_idxs
                    and float(np.mean(Y[:, i] < -25.0)) <= 0.05
                    and dev_map.get(active_ids[i], "") in panel_devs
                ]
                if rem_panel:
                    # Route each panel sub-circuit to 1 or 2 parent phases via delta/level NNLS
                    Y_phases_mat = Y[:, chan_idxs]
                    dY_phases = np.diff(Y_phases_mat, axis=0) if n_samples > 2 else Y_phases_mat
                    valid_circs: list[int] = []
                    circ_weights: dict[int, dict[int, float]] = {}
                    for c_idx in rem_panel:
                        yc = Y[:, c_idx]
                        if float(np.max(np.abs(yc))) <= 2.0:
                            continue
                        tol_c = np.maximum(20.0, 0.05 * np.maximum(np.abs(t_y), np.abs(yc)))
                        if float(np.mean(yc <= t_y + tol_c)) < 0.90:
                            continue
                        # Estimate each parent phase's share using robust median jump ratio
                        # on timestamps where circuit `c` itself actually changed (immune to
                        # large coincident jumps from unrelated appliances on other circuits).
                        dyc = np.diff(yc) if n_samples > 2 else yc
                        jump_thresh = max(10.0, 0.20 * float(np.max(np.abs(dyc)))) if len(dyc) > 0 else 10.0
                        jump_mask = np.abs(dyc) >= jump_thresh
                        w_by_p: dict[int, float] = {}
                        for p_pos, p_idx in enumerate(chan_idxs):
                            dyp = dY_phases[:, p_pos]
                            if int(np.sum(jump_mask)) >= 2:
                                ratios = dyp[jump_mask] / dyc[jump_mask]
                                slope = float(np.median(ratios))
                            else:
                                denom = float(np.dot(dyc, dyc))
                                slope = float(np.dot(dyc, dyp) / denom) if denom > 25.0 else 0.0
                            yp = Y[:, p_idx]
                            tol_p = np.maximum(20.0, 0.05 * np.maximum(np.abs(yp), np.abs(yc)))
                            if slope > 0.15 and float(np.mean(0.5 * yc <= yp + tol_p)) >= 0.90:
                                w_by_p[p_idx] = min(1.0, slope)
                        if not w_by_p:
                            # Fallback for steady/flat circuits: assign to the phase with max headroom
                            best_p = max(
                                chan_idxs,
                                key=lambda p_i: float(np.mean(Y[:, p_i] >= yc - 15.0)),
                            )
                            if float(np.mean(Y[:, best_p] >= yc - 20.0)) >= 0.90:
                                w_by_p[best_p] = 1.0
                        if not w_by_p:
                            continue
                        # Snap cleanly to 1-phase (1.0) or 2-phase split (normalized to sum=1.0)
                        ordered_p = sorted(w_by_p.items(), key=lambda kv: -kv[1])
                        top_p, top_s = ordered_p[0]
                        if len(ordered_p) == 1 or top_s >= 0.70 or (len(ordered_p) >= 2 and top_s >= 2.0 * ordered_p[1][1]):
                            snapped = {top_p: 1.0}
                        else:
                            p1, s1 = ordered_p[0]
                            p2, s2 = ordered_p[1]
                            s_tot = s1 + s2
                            snapped = {p1: round(s1 / s_tot, 4), p2: round(s2 / s_tot, 4)}
                        valid_circs.append(c_idx)
                        circ_weights[c_idx] = snapped

                    # Verify per-phase conservation: sum(circuits on phase p) <= phase_p on >= 90%
                    if valid_circs:
                        phase_ok = True
                        for p_idx in chan_idxs:
                            sub_sum = np.zeros(n_samples, dtype=float)
                            for c_idx in valid_circs:
                                w_cp = circ_weights[c_idx].get(p_idx, 0.0)
                                if w_cp > 0.0:
                                    sub_sum += w_cp * Y[:, c_idx]
                            yp = Y[:, p_idx]
                            tol_p = np.maximum(20.0, 0.05 * np.maximum(np.abs(yp), np.abs(sub_sum)))
                            if float(np.mean(sub_sum <= yp + tol_p)) < 0.90:
                                phase_ok = False
                                break
                        if phase_ok:
                            circ_eids = sorted(active_ids[i] for i in valid_circs)
                            eid_to_idx = {active_ids[i]: i for i in valid_circs}
                            v_residuals: dict[str, dict[str, Any]] = {}
                            out_phase_sensors: list[str] = list(circ_eids)
                            short_labels = [_channel_short_label(p) for p in chan_eids]
                            use_full_slug = len(set(short_labels)) < len(short_labels)
                            for p_idx, p_eid, s_lbl in zip(chan_idxs, chan_eids, short_labels):
                                sub_map = {
                                    c_eid: round(circ_weights[eid_to_idx[c_eid]][p_idx], 4)
                                    for c_eid in circ_eids
                                    if circ_weights[eid_to_idx[c_eid]].get(p_idx, 0.0) > 0.0
                                }
                                if sub_map:
                                    p_tag = p_eid.split(".", 1)[-1] if use_full_slug else s_lbl
                                    v_name = f"virtual:unmonitored_{p_tag}"
                                    v_residuals[v_name] = {"parent": p_eid, "subtract": sub_map}
                                    out_phase_sensors.append(v_name)
                                else:
                                    out_phase_sensors.append(p_eid)
                            return {
                                "topology": "hybrid",
                                "total_sensor": t_eid,
                                "phase_sensors": out_phase_sensors,
                                "parent_phase_sensors": chan_eids,
                                "monitored_circuits": circ_eids,
                                "virtual_phase_residuals": v_residuals,
                                "description": (
                                    f"Hybrid {topo_name} + {len(circ_eids)} monitored circuit(s) "
                                    f"[verified from history: phases R²={r2:.4f}, median residual={med_err:.1f}W]"
                                ),
                                "verification": {
                                    "method": "history_hybrid_panel",
                                    "r2": round(r2, 6),
                                    "median_residual_w": round(med_err, 3),
                                    "dominance": round(best_dom, 4),
                                    "monitored_circuits": len(circ_eids),
                                    "parent_phases": len(chan_eids),
                                    "samples": n_samples,
                                },
                            }

            ch_note = f"{label} ({len(chan_eids)} channels)" if topo_name != "per-circuit" else label
            res_dict: dict[str, Any] = {
                "topology": topo_name,
                "total_sensor": t_eid,
                "phase_sensors": chan_eids,
                "description": (
                    f"{ch_note} [verified from history: sum vs total R²={r2:.4f}, "
                    f"median residual={med_err:.1f}W]"
                ),
                "verification": {
                    "method": "history_conservation",
                    "r2": round(r2, 6),
                    "median_residual_w": round(med_err, 3),
                    "dominance": round(best_dom, 4),
                    "samples": n_samples,
                },
            }
            if topo_name == "per-circuit":
                res_dict["monitored_circuits"] = list(chan_eids)
            return res_dict

        # Partial-panel per-circuit monitor (e.g. Emporia Vue without Balance sensor
        # or AMPds2 without UNE): >= 4 non-overlapping circuits covering >= 50% of T
        # with sum(circuits) <= T. Synthesize `virtual:unmonitored = max(0, T - sum)`.
        load_other = [
            i
            for i in other_idxs
            if i not in static_peak_idxs
            and i not in generation_idxs
            and float(np.mean(Y[:, i] < -25.0)) <= 0.05
        ]
        if len(load_other) >= 4:
            X_part = np.hstack([np.ones((n_samples, 1), dtype=float), Y[:, load_other]])
            w_part = solve_nnls(X_part, t_y, ridge=1e-4, has_intercept=True)
            sel = [load_other[k] for k, wk in enumerate(w_part[1:]) if 0.70 <= wk <= 1.30]
            # Expand any nested sub-panel inside sel so circuits are never double-counted
            if len(sel) >= 2:
                used_p = {t_idx, *sel}
                for _ in range(3):
                    expanded = False
                    new_sel: list[int] = []
                    for c in sel:
                        rem = [i for i in load_other if i not in used_p]
                        sub_found: list[int] | None = None
                        if len(rem) >= 2:
                            w_sub = solve_nnls(Y[:, rem], Y[:, c], ridge=1e-4, has_intercept=False)
                            sub = [rem[k] for k, wk in enumerate(w_sub) if 0.75 <= wk <= 1.25]
                            if len(sub) >= 2:
                                ok_sub, _, _ = _check_additive_sum(
                                    Y[:, c], sub, min_r2=0.98, max_abs_err=10.0, max_rel_err=0.05
                                )
                                if ok_sub:
                                    sub_found = sub
                        if sub_found is not None:
                            new_sel.extend(sub_found)
                            used_p.update(sub_found)
                            expanded = True
                        else:
                            new_sel.append(c)
                    sel = new_sel
                    if not expanded:
                        break
            if len(sel) >= 4:
                s_part = Y[:, sel].sum(axis=1)
                tol_p = np.maximum(20.0, 0.05 * np.maximum(np.abs(t_y), np.abs(s_part)))
                sub_dom = float(np.mean(s_part <= t_y + tol_p))
                cov = float(np.median(s_part / np.maximum(np.abs(t_y), 1.0)))
                std_t = float(np.std(t_y))
                std_s = float(np.std(s_part))
                corr = float(np.corrcoef(t_y, s_part)[0, 1]) if (std_t > 1e-6 and std_s > 1e-6) else 0.0
                if sub_dom >= 0.90 and cov >= 0.50 and corr >= 0.75:
                    chan_eids = sorted(active_ids[i] for i in sel)
                    return {
                        "topology": "per-circuit",
                        "total_sensor": t_eid,
                        "phase_sensors": chan_eids + [VIRTUAL_UNMONITORED_CHANNEL],
                        "monitored_circuits": chan_eids,
                        "virtual_residual_channel": VIRTUAL_UNMONITORED_CHANNEL,
                        "virtual_phase_residuals": {
                            VIRTUAL_UNMONITORED_CHANNEL: {
                                "parent": t_eid,
                                "subtract": {c: 1.0 for c in chan_eids},
                            }
                        },
                        "description": (
                            f"Per-circuit monitor ({len(chan_eids)} circuits + virtual unmonitored residual) "
                            f"[verified from history: coverage={cov * 100:.0f}%, corr={corr:.3f}, "
                            f"sum<=total={sub_dom * 100:.0f}%]"
                        ),
                        "verification": {
                            "method": "history_partial_panel",
                            "coverage": round(cov, 4),
                            "corr": round(corr, 4),
                            "sub_dominance": round(sub_dom, 4),
                            "dominance": round(best_dom, 4),
                            "samples": n_samples,
                        },
                    }

        return {
            "topology": "single",
            "total_sensor": t_eid,
            "phase_sensors": [],
            "description": (
                f"Single whole-house power meter (1 channel) "
                f"[verified from history: dominance={best_dom * 100:.0f}%, p90={best_p90:.0f}W]"
            ),
            "verification": {
                "method": "history_dominance",
                "dominance": round(best_dom, 4),
                "p90_w": round(best_p90, 1),
                "samples": n_samples,
            },
        }

    # 4. No single dominating total sensor: check multi-channel device_id groups
    #    (e.g. 2-phase/3-phase/per-circuit meter with no separate total entity).
    #    Exclude static peak demand and solar/generation sensors consistently with Step 3.
    excl_group_idxs = static_peak_idxs | generation_idxs
    ext_excl_idxs = excl_group_idxs | non_responsive_idxs
    best_group: tuple[float, float, list[int]] | None = None
    for did, idxs in by_dev.items():
        grp = [
            i for i in range(n_sensors)
            if dev_map.get(active_ids[i], "") == did and i not in excl_group_idxs
        ]
        if len(grp) < 2:
            continue
        grp_sum = Y[:, grp].sum(axis=1)
        ext = [i for i in range(n_sensors) if i not in set(grp) and i not in ext_excl_idxs]
        if ext:
            ext_max = np.max(Y[:, ext], axis=1)
            tol = np.maximum(20.0, 0.05 * np.maximum(np.abs(grp_sum), np.abs(ext_max)))
            pos_mask = grp_sum >= -5.0
            if int(np.sum(pos_mask)) >= max(5, int(0.5 * n_samples)):
                dom = float(np.mean(grp_sum[pos_mask] >= ext_max[pos_mask] - tol[pos_mask]))
            else:
                dom = float(np.mean(grp_sum >= ext_max - tol))
        else:
            dom = 1.0
        frac_gt_5 = float(np.mean(np.abs(grp_sum) > 5.0))
        if dom >= 0.85 and frac_gt_5 >= 0.50:
            p90 = float(np.percentile(grp_sum, 90))
            if best_group is None or (dom, p90) > (best_group[0], best_group[1]):
                best_group = (dom, p90, sorted(grp, key=lambda i: active_ids[i]))

    if best_group is not None:
        dom, p90, grp_idxs = best_group
        chan_eids = [active_ids[i] for i in grp_idxs]
        topo_name, label = _topo_label(len(chan_eids))
        ch_note = f"{label} ({len(chan_eids)} channels)" if topo_name != "per-circuit" else label
        out_no_tot: dict[str, Any] = {
            "topology": topo_name,
            "total_sensor": "virtual:sum_of_phases",
            "phase_sensors": chan_eids,
            "description": (
                f"{ch_note} (no separate total sensor; summing channels) "
                f"[verified from device_id + history: sum dominance={dom * 100:.0f}%, p90={p90:.0f}W]"
            ),
            "verification": {
                "method": "history_device_group",
                "dominance": round(dom, 4),
                "p90_w": round(p90, 1),
                "samples": n_samples,
            },
        }
        if topo_name == "per-circuit":
            out_no_tot["monitored_circuits"] = list(chan_eids)
        return out_no_tot

    # 5. Neither a dominating total sensor nor a dominating multi-channel device exists:
    #    this home only has independent sub-meters (e.g. smart plugs), no whole-house meter.
    raise ValueError(
        "No whole-house power meter found in history: no single sensor or multi-channel "
        f"meter device dominates the other {n_sensors} power sensors "
        f"({', '.join(active_ids[:5])}{'...' if n_sensors > 5 else ''}). "
        "Pass --total-sensor explicitly to override."
    )

def discover_power_meter_topology(
    states: list[dict[str, Any]],
    history_by_entity: dict[str, list[dict[str, Any]]] | None = None,
    device_map: dict[str, str] | None = None,
    platform_map: dict[str, str] | None = None,
    exclude_generation: set[str] | None = None,
) -> dict[str, Any]:
    """Auto-detect house power meter topology from HA states and history.

    When `history_by_entity` is supplied, uses physics (conservation of energy:
    `sum(channels) ≈ total`, upper-bound dominance, and `device_id` grouping)
    instead of brittle entity-name heuristics. Falls back to name/suffix rules
    only when history is unavailable or too sparse.

    Recognizes four layouts:
      1. `per-circuit`: >= 4 channel sensors partitioning the whole house
         (e.g. Emporia Vue, Span, IotaWatt, AMPds2-style panel monitors).
      2. `3-phase`: 3 phase channels (e.g. commercial 208V/400V 3-phase).
      3. `2-phase`: 2 phase channels (US split-phase 120/240V).
      4. `single`: a single whole-house power sensor (`phase_sensors=[]`).

    Returns `{"topology", "total_sensor", "phase_sensors", "description"}`.
    """
    all_power = discover_metered_power_sensors(states, "", [], platform_map=platform_map)
    if not all_power:
        raise ValueError("No available power sensors found in Home Assistant states.")
    states_by_id = {str(s.get("entity_id") or ""): s for s in states}

    if history_by_entity:
        hist_topo = _discover_topology_from_history(
            all_power,
            states_by_id,
            history_by_entity,
            device_map=device_map,
            exclude_generation=exclude_generation,
        )
        if hist_topo is not None:
            return hist_topo

    if exclude_generation:
        excl_gen = {str(e) for e in exclude_generation if e}
        non_gen = [e for e in all_power if e not in excl_gen]
        if non_gen:
            all_power = non_gen
    power_set = set(all_power)

    def _find_total_for_base(base: str, exclude: set[str]) -> str:
        # Exact base match (e.g. sensor.power_clamp_meter_power)
        if base in power_set and base not in exclude:
            return base
        # Strip trailing _power/_watts and check aggregate suffixes
        stem = base
        for suf in ("_power", "_watts", "_watt"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        for cand in (
            f"{stem}_power",
            f"{stem}_total_power",
            f"{stem}_total",
            f"{stem}_mains_power",
            f"{stem}_mains",
            f"{stem}_all_power",
            f"{stem}_balance_power",
        ):
            if cand in power_set and cand not in exclude:
                return cand
        return ""

    # 1. Per-circuit monitor: >= 4 circuit channels sharing a real multi-token device
    #    prefix (e.g. sensor.emporia_vue_*, sensor.span_panel_*, sensor.iotawatt_*),
    #    explicitly excluding unrelated individual smart plugs/outlets/appliances that
    #    merely share a generic adjective like `sensor.smart_*`.
    _INDIVIDUAL_LOAD_TOKENS = (
        "plug", "outlet", "dimmer", "switch", "bulb", "lamp",
        "fridge", "oven", "display", "charger", "tv", "heater",
    )
    prefix_buckets: dict[str, list[str]] = {}
    for eid in all_power:
        lower = eid.lower()
        if any(tok in lower for tok in _INDIVIDUAL_LOAD_TOKENS):
            continue
        body = eid.split(".", 1)[-1]
        parts = body.split("_")
        # Require at least a 2-token device prefix (e.g. `emporia_vue_`, not `smart_`)
        if len(parts) > 2:
            pfx = f"sensor.{'_'.join(parts[:2])}_"
            prefix_buckets.setdefault(pfx, []).append(eid)

    best_circuit_group: list[str] = []
    best_circuit_total = ""
    for pfx, members in sorted(prefix_buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        agg = [
            e for e in members
            if any(e.endswith(suf) or e.endswith(f"{suf}_power") or e.endswith(f"{suf}_watts") for suf in _AGGREGATE_SUFFIXES)
            or any(other.startswith(f"{e}_") for other in members if other != e)
        ]
        chans = sorted(e for e in members if e not in set(agg))
        if len(chans) >= 4 and len(chans) > len(best_circuit_group):
            best_circuit_group = chans
            best_circuit_total = agg[0] if agg else _find_total_for_base(pfx.rstrip("_"), set(chans))
    if best_circuit_group:
        total_s = best_circuit_total or best_circuit_group[0]
        note = " (no separate total sensor; aligning on first circuit)" if not best_circuit_total else ""
        return {
            "topology": "per-circuit",
            "total_sensor": total_s,
            "phase_sensors": best_circuit_group,
            "description": f"Per-circuit monitor ({len(best_circuit_group)} circuits){note}",
        }

    # 2. 3-phase meter (e.g. commercial 208V 3-phase: _a/_b/_c, _l1/_l2/_l3, etc.)
    # 3. 2-phase split-phase meter (e.g. US 120/240V split-phase: _a/_b, _l1/_l2, etc.)
    for topo_name, suffix_sets, label in (
        ("3-phase", _PHASE_3_SUFFIX_SETS, "3-phase meter"),
        ("2-phase", _PHASE_2_SUFFIX_SETS, "2-phase split-phase meter (120/240V)"),
    ):
        for s_set in suffix_sets:
            end_s = s_set[0]
            for eid in all_power:
                # Match either <base><end_s> or <stem><end_s>_power
                matched_base = ""
                cands: list[str] = []
                if eid.endswith(end_s):
                    matched_base = eid[: -len(end_s)]
                    cands = [f"{matched_base}{sf}" for sf in s_set]
                else:
                    for psuf in ("_power", "_watts", "_watt"):
                        if eid.endswith(f"{end_s}{psuf}"):
                            stem = eid[: -len(f"{end_s}{psuf}")]
                            matched_base = f"{stem}{psuf}"
                            cands = [f"{stem}{sf}{psuf}" for sf in s_set]
                            break
                if cands and all(c in power_set for c in cands):
                    total_s = _find_total_for_base(matched_base, set(cands))
                    note = " (no separate total sensor; aligning on first phase)" if not total_s else ""
                    return {
                        "topology": topo_name,
                        "total_sensor": total_s or cands[0],
                        "phase_sensors": cands,
                        "description": f"{label} ({len(cands)} channels){note}",
                    }

    # 4. Single whole-house meter fallback
    def _single_rank(eid: str) -> tuple[int, float, str]:
        st = states_by_id.get(eid, {})
        blob = f"{eid} {(st.get('attributes') or {}).get('friendly_name', '')}".lower()
        kw_hit = 1 if any(kw in blob for kw in _WHOLE_HOUSE_KEYWORDS) else 0
        watts = _safe_float_watts(st) or 0.0
        return (kw_hit, watts, eid)

    best_single = max(all_power, key=_single_rank)
    return {
        "topology": "single",
        "total_sensor": best_single,
        "phase_sensors": [],
        "description": "Single whole-house power meter (1 channel)",
    }

_NON_INSTANTANEOUS_POWER_SUBSTRINGS: tuple[str, ...] = (
    # Peak / rolling / summary / derivative statistics
    "peak_demand",
    "average_demand",
    "avg_demand",
    "max_demand",
    "min_demand",
    "monthly_peak",
    "daily_peak",
    "peak_power",
    "max_power",
    "min_power",
    "average_power",
    "avg_power",
    "mean_power",
    "median_power",
    "rolling_",
    "derivative",
    "min_max",
    "current_month",
    "current_year",
    "last_month",
    "this_month",
    "contracted_power",
    "subscribed_power",
    "power_limit",
    "apparent_power",
    "reactive_power",
    # Solar / load forecasts & predictions (not live physical consumption)
    "solcast",
    "forecast",
    "predicted",
)

_SUPPLIER_POWER_SUBSTRINGS: tuple[str, ...] = (
    # Power suppliers / generation / export (not consumers)
    "solar",
    "pv_power",
    "inverter",
    "generation",
    "production",
    "export",
    "feed_in",
    "feedin",
    "grid_return",
    "power_returned",
    "returned_power",
    "battery_discharge",
    "discharging",
    "zonnepaneel",
    "opwek",
    "teruglevering",
    "erzeugung",
    "einspeisung",
)


def _is_non_instantaneous_power_sensor(entity_id: str, friendly_name: str = "") -> bool:
    """Return True for rolling/monthly peak/average/derivative or limit sensors (not live W)."""
    eid_low = entity_id.lower()
    name_low = friendly_name.lower().replace(" ", "_")
    return any(sub in eid_low or sub in name_low for sub in _NON_INSTANTANEOUS_POWER_SUBSTRINGS)


def _is_supplier_power_sensor(entity_id: str, friendly_name: str = "") -> bool:
    """Return True for power supplier/generation/export sensors (solar, PV, grid return)."""
    eid_low = entity_id.lower()
    name_low = friendly_name.lower().replace(" ", "_")
    return any(sub in eid_low or sub in name_low for sub in _SUPPLIER_POWER_SUBSTRINGS)


def filter_metered_consumers_from_history(
    metered_sensors: list[str],
    history_by_entity: dict[str, list[dict[str, Any]]],
    states_by_id: dict[str, dict[str, Any]],
    total_sensor: str,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Language-independent physics filter for auto-discovered metered consumers.

    Rejects sensors whose historical behavior contradicts being an in-home consumer:
      1. Static / monotonically non-decreasing peak/max statistics (`std < 1 W` or
         0 downward steps while `median > 50 W`).
      2. Bidirectional / negative-power export sensors (`> 25%` of samples `< -10 W`).
      3. Power suppliers (solar/PV/battery discharge) whose step changes are strongly
         *negatively* correlated with `total_sensor` (`corr(Δm, Δtotal) < -0.25`).
      4. Sensors that regularly exceed `total_sensor` (`> 25%` of active samples).

    Returns `(kept_sensors, dropped_with_reasons)`.
    """
    if not metered_sensors:
        return [], []

    # Extract (ts, watts) series for total_sensor and each candidate
    def _unit_for(eid: str) -> str:
        attrs = (states_by_id.get(eid) or {}).get("attributes") or {}
        return str(attrs.get("unit_of_measurement") or "W")

    series_by_id: dict[str, list[tuple[float, float]]] = {}
    all_ts: list[float] = []
    for eid in [total_sensor, *metered_sensors]:
        rows = history_by_entity.get(eid) or []
        if not rows:
            continue
        du = _unit_for(eid)
        pts = _extract_series(rows, lambda r, _du=du: _safe_float_watts(r, default_unit=_du))
        if pts:
            series_by_id[eid] = pts
            all_ts.append(pts[0][0])
            all_ts.append(pts[-1][0])

    if len(all_ts) < 2:
        return list(metered_sensors), []

    t_min, t_max = min(all_ts), max(all_ts)
    if t_max - t_min < 300.0:
        return list(metered_sensors), []
    grid = np.arange(t_min, t_max + 1.0, 60.0)
    if len(grid) < 10:
        return list(metered_sensors), []

    def _zoh(pts: list[tuple[float, float]]) -> np.ndarray:
        arr = np.full(len(grid), np.nan)
        idx = 0
        last_v: float | None = None
        for gi, tg in enumerate(grid):
            while idx < len(pts) and pts[idx][0] <= tg:
                last_v = pts[idx][1]
                idx += 1
            if last_v is not None:
                arr[gi] = last_v
        return arr

    tot_y: np.ndarray | None = None
    if total_sensor in series_by_id:
        tot_y = _zoh(series_by_id[total_sensor])
        if not np.isfinite(tot_y).any():
            tot_y = None

    kept: list[str] = []
    dropped: list[tuple[str, str]] = []
    zoh_by_id: dict[str, np.ndarray] = {}
    for eid in metered_sensors:
        pts = series_by_id.get(eid)
        if not pts or len(pts) < 2:
            kept.append(eid)
            continue
        my = _zoh(pts)
        valid = np.isfinite(my)
        if int(np.sum(valid)) < 10:
            kept.append(eid)
            continue
        mv = my[valid]
        diffs = np.diff(mv)
        std_m = float(np.std(mv))
        med_abs = float(np.median(np.abs(mv)))
        n_down = int(np.sum(diffs < -2.0))
        n_up = int(np.sum(diffs > 2.0))

        # 1. Static / monotonically non-decreasing peak or max statistic
        if med_abs > 50.0 and (std_m < 1.0 or (n_down == 0 and n_up <= 5)):
            dropped.append((eid, "static/monotonic peak statistic"))
            continue

        # 2. Frequently negative or significantly bidirectional (export / charging battery)
        if float(np.mean(mv < -10.0)) > 0.25 or float(np.mean(mv < -25.0)) > 0.05:
            dropped.append((eid, "frequently negative (supplier/export/battery)"))
            continue

        if tot_y is not None:
            both = valid & np.isfinite(tot_y)
            if int(np.sum(both)) >= 10:
                mb = my[both]
                tb = tot_y[both]
                # 3. Exceeds whole-house total consumption on >25% of its active samples
                #    (evaluates only when mb > 20 W so daytime-only solar/forecast sensors
                #    that sit at 0 W all night aren't diluted below the 25% threshold).
                active_both = (mb > 20.0) & (tb > 20.0)
                if int(np.sum(active_both)) >= 15:
                    tol = np.maximum(25.0, 0.08 * tb[active_both])
                    if float(np.mean(mb[active_both] > tb[active_both] + tol)) > 0.25:
                        dropped.append((eid, "exceeds whole-house total on active samples"))
                        continue
                # 4. Negative delta correlation with net grid total -> power supplier (solar/PV)
                dm = np.diff(mb)
                dt_y = np.diff(tb)
                active_dm = np.abs(dm) > 15.0
                if int(np.sum(active_dm)) >= 6 and float(np.std(dm[active_dm])) > 5.0 and float(np.std(dt_y[active_dm])) > 5.0:
                    corr = float(np.corrcoef(dm[active_dm], dt_y[active_dm])[0, 1])
                    if np.isfinite(corr) and corr < -0.25:
                        dropped.append((eid, f"negatively correlated with total (r={corr:.2f}, likely supplier)"))
                        continue

        kept.append(eid)
        zoh_by_id[eid] = my

    # 5. Cross-integration duplicate load deduplication (e.g. EVCC + native wallbox,
    #    or smart plug + appliance integration reporting the same washing machine).
    #    Restricted to high-power (>500 W) or varying (>100 W, std>15 W) loads so two
    #    identical grouped binary smart-plug lamps (e.g. 45 W each) are never collapsed.
    def _is_dedup_eligible(arr: np.ndarray) -> bool:
        fin = arr[np.isfinite(arr)]
        if len(fin) < 10:
            return False
        p95 = float(np.percentile(fin, 95))
        if p95 < 100.0:
            return False
        active = fin[fin > 10.0]
        if len(active) < 5:
            return False
        return p95 >= 500.0 or float(np.std(active)) > 15.0

    dup_dropped: set[str] = set()
    for idx_a in range(len(kept)):
        ei = kept[idx_a]
        if ei in dup_dropped or ei not in zoh_by_id:
            continue
        yi = zoh_by_id[ei]
        if not _is_dedup_eligible(yi):
            continue
        for idx_b in range(idx_a + 1, len(kept)):
            ej = kept[idx_b]
            if ej in dup_dropped or ej not in zoh_by_id:
                continue
            yj = zoh_by_id[ej]
            if not _is_dedup_eligible(yj):
                continue
            both = np.isfinite(yi) & np.isfinite(yj)
            if int(np.sum(both)) < 15:
                continue
            yi_b = yi[both]
            yj_b = yj[both]
            active_pair = (yi_b > 10.0) | (yj_b > 10.0)
            if int(np.sum(active_pair)) < 10:
                continue
            if float(np.std(yi_b)) < 5.0 or float(np.std(yj_b)) < 5.0:
                continue
            corr = float(np.corrcoef(yi_b, yj_b)[0, 1])
            if not np.isfinite(corr) or corr < 0.97:
                continue
            scale = max(float(np.median(np.maximum(yi_b[active_pair], yj_b[active_pair]))), 1.0)
            rel_err = float(np.median(np.abs(yi_b[active_pair] - yj_b[active_pair]))) / scale
            if rel_err <= 0.08:
                # Keep the sensor with more history points (higher update fidelity)
                if len(series_by_id.get(ej, [])) > len(series_by_id.get(ei, [])):
                    dup_dropped.add(ei)
                    dropped.append((ei, f"duplicate of {ej} (r={corr:.2f})"))
                    break
                dup_dropped.add(ej)
                dropped.append((ej, f"duplicate of {ei} (r={corr:.2f})"))

    if dup_dropped:
        kept = [eid for eid in kept if eid not in dup_dropped]
    return kept, dropped


VIRTUAL_POWER_PLATFORMS = frozenset({
    "powercalc",
    "wattology",
    "wattsplit",
    "forecast_solar",
    "solcast_solar",
    "open_meteo_solar_forecast",
    "statistics",
    "filter",
})

AGGREGATE_HELPER_PLATFORMS = frozenset({"group", "min_max"})
NON_APPLIANCE_POWER_PLATFORMS = frozenset({"mobile_app"})


def is_virtual_power_sensor(
    entity_id: str,
    attributes: dict[str, Any] | None = None,
    platform_map: dict[str, str] | None = None,
) -> bool:
    """Return True for synthetic/virtual, forecast, or statistical power sensors.

    Excludes Powercalc, Wattology, WattSplit, solar forecast integrations
    (Forecast.Solar, Solcast, Open-Meteo Solar), and rolling Statistics / Filter
    helpers so they never distort topology detection or double-count loads.
    """
    eid = str(entity_id or "")
    attrs = attributes if isinstance(attributes, dict) else {}
    if attrs.get("wattology_role"):
        return True
    if eid.endswith(GENERATED_POWER_SENSOR_SUFFIXES):
        return True
    plat = str((platform_map or {}).get(eid) or "").strip().lower()
    if plat in VIRTUAL_POWER_PLATFORMS:
        return True
    if plat == "min_max":
        mm_type = str(attrs.get("type") or "").strip().lower()
        if mm_type and mm_type != "sum":
            return True
    if str(attrs.get("integration") or "").strip().lower() in VIRTUAL_POWER_PLATFORMS:
        return True
    if attrs.get("calculation_mode") is not None:
        return True
    return False


def discover_metered_power_sensors(
    states: list[dict[str, Any]],
    total_sensor: str,
    phase_sensors: list[str],
    exclude_sensors: set[str] | None = None,
    device_map: dict[str, str] | None = None,
    platform_map: dict[str, str] | None = None,
) -> list[str]:
    """Auto-discover live sub-meter power sensors (W/kW/mW) in Home Assistant.

    Excludes:
      - the whole-house total/phase meter sensors,
      - any sibling power sensors sharing the same HA `device_id` as the main
        meter (language-independent exclusion of P1/DSMR peak demand, rolling
        average demand, export/return stats, etc.),
      - unavailable/unknown sensors and virtual/forecast/statistical power sensors
        (Powercalc, Wattology, WattSplit, solar forecasts, Statistics/Filter),
      - `group` / `min_max` sensor-group helpers when discovering metered consumers
        (to avoid double-counting grouped smart plugs),
      - known English non-instantaneous demand/peak statistic names as fallback
        when `device_map` is absent.
    """
    excluded = {total_sensor, *phase_sensors, *(exclude_sensors or ())}
    meter_device_ids: set[str] = set()
    if device_map:
        for meid in (total_sensor, *phase_sensors):
            did = device_map.get(meid)
            if did:
                meter_device_ids.add(str(did))
    out: list[str] = []
    for st in sorted(states, key=lambda x: x.get("entity_id", "")):
        eid = st.get("entity_id", "")
        if not eid.startswith("sensor.") or eid in excluded:
            continue
        if meter_device_ids and device_map and str(device_map.get(eid) or "") in meter_device_ids:
            continue
        attrs = st.get("attributes") or {}
        if is_virtual_power_sensor(eid, attrs, platform_map):
            continue
        plat = str((platform_map or {}).get(eid) or "").strip().lower()
        if plat in NON_APPLIANCE_POWER_PLATFORMS:
            continue
        if total_sensor and plat in AGGREGATE_HELPER_PLATFORMS:
            continue
        if str(st.get("state", "")).lower() in ("unavailable", "unknown", ""):
            continue
        fname = str(attrs.get("friendly_name") or "")
        if _is_non_instantaneous_power_sensor(eid, fname):
            continue
        # Only skip suppliers when discovering consumers (i.e. total_sensor is set)
        if total_sensor and _is_supplier_power_sensor(eid, fname):
            continue
        dev_class = str(attrs.get("device_class") or "").lower()
        unit = str(attrs.get("unit_of_measurement") or "").strip()
        if dev_class == "power" or unit in _POWER_UNIT_TO_W:
            # Skip non-watt power_factor / apparent power etc. if unit isn't W/kW/mW
            if unit and unit not in _POWER_UNIT_TO_W:
                continue
            out.append(eid)
    # Deduplicate Zigbee *_instantaneous_demand when the sibling *_power sensor exists
    out_set = set(out)
    deduped: list[str] = []
    for eid in out:
        if eid.endswith("_instantaneous_demand"):
            sibling = eid[: -len("_instantaneous_demand")] + "_power"
            if sibling in out_set:
                continue
        deduped.append(eid)
    return deduped

def discover_dimmable_entities(states: list[dict[str, Any]]) -> set[str]:
    """Return `light.*` entity_ids that support dimming from live HA `/api/states`.

    Modern Home Assistant Core (>= 2024.8) omits `brightness` from recorder
    history by default, but live state attributes still expose
    `supported_color_modes` (and `brightness` whenever a light is on).
    """
    dimmable: set[str] = set()
    for st in states:
        eid = str(st.get("entity_id") or "")
        if not eid.startswith("light."):
            continue
        attrs = st.get("attributes") or {}
        modes = attrs.get("supported_color_modes")
        if isinstance(modes, (list, tuple, set)):
            if any(str(m).lower() not in _NON_DIMMABLE_COLOR_MODES for m in modes):
                dimmable.add(eid)
                continue
        if attrs.get("brightness") is not None:
            dimmable.add(eid)
    return dimmable

def extract_leaf_light_groups(states: list[dict[str, Any]]) -> list[list[str]]:
    """Extract leaf HA Light/Switch groups and ZHA groups (ignoring nested mega-groups)."""
    group_members: dict[str, list[str]] = {}
    for st in states:
        eid = st.get("entity_id", "")
        attrs = st.get("attributes") or {}
        # Standard HA helper groups use `entity_id`; ZHA Zigbee groups use `group_entities`.
        members = attrs.get("entity_id")
        if not (isinstance(members, list) and len(members) >= 2 and all(isinstance(x, str) for x in members)):
            members = attrs.get("group_entities")
        if eid and isinstance(members, list) and len(members) >= 2 and all(isinstance(x, str) for x in members):
            group_members[eid] = list(members)

    all_group_ids = set(group_members.keys())
    leaf_groups: list[list[str]] = []
    for eid, members in sorted(group_members.items()):
        if any(m in all_group_ids for m in members):
            continue  # skip parent/room mega-groups
        leaf_groups.append(sorted(set(members)))
    return leaf_groups

def discover_entity_ids(
    states: list[dict[str, Any]],
    domains: tuple[str, ...] = ("light", "switch", "humidifier", "fan", "climate", "media_player"),
    areas_filter: set[str] | None = None,
    area_map: dict[str, str] | None = None,
    entity_category_map: dict[str, str] | None = None,
) -> list[str]:
    area_map = area_map or {}
    entity_category_map = entity_category_map or {}
    out: list[str] = []
    for st in sorted(states, key=lambda x: x.get("entity_id", "")):
        eid = st.get("entity_id", "")
        if "." not in eid:
            continue
        domain = eid.split(".", 1)[0]
        if domain not in domains:
            continue
        if str(entity_category_map.get(eid) or "").lower() in ("config", "diagnostic"):
            continue  # skip HA config/diagnostic toggles (LED indicators, camera settings, etc.)
        attrs = st.get("attributes") or {}
        if attrs.get("wattology_role"):
            continue  # skip Wattology's own entities (e.g. Show AC Phases switch)
        if (isinstance(attrs.get("entity_id"), list) and attrs.get("entity_id")) or (
            isinstance(attrs.get("group_entities"), list) and attrs.get("group_entities")
        ):
            continue  # skip HA helper groups & ZHA Zigbee groups
        lower = eid.lower()
        name_lower = str(attrs.get("friendly_name") or "").lower()
        if any(sub in lower for sub in DEFAULT_EXCLUDE_SUBSTRINGS) or "uncalibrated" in name_lower:
            continue
        if areas_filter:
            a = area_map.get(eid, "Unassigned")
            if a.lower() not in areas_filter and slugify_area(a) not in areas_filter:
                continue
        out.append(eid)
    return out

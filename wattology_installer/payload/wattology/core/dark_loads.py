"""Dark-load (unmonitored, no-state appliance) residual matching and hypothesis detection.

Operates strictly on the post-HA per-phase / total residuals:
    R_p(t) = y_p(t) - M_p(t) - X(t) @ w_p - b_p

Key properties:
  - Conservation-safe: active dark loads are verified against the live residual
    level `R_p(t)` (with turn-ON / stay-ON hysteresis) so a missed edge can never
    leave an appliance latched ON, and attributed watts never exceed the residual.
  - Phase-aware: on 2-phase / 3-phase homes, `(phase_vector, watts)` distinguishes
    identical-wattage appliances wired to different phases (e.g. 2100 W kettle on
    Phase A vs 2100 W dishwasher heater on Phase B).
  - Real-time hypothesis discovery: scans a rolling 60-minute residual ring buffer
    for recurring unexplained plateaus >= `MIN_DARK_LOAD_WATTS` (300 W) so users
    can name and track them directly from the main dashboard or Settings.
"""

from __future__ import annotations

import hashlib
from itertools import combinations
import math
import re
from typing import Any

import numpy as np

from .model import CompactSeries, _channel_short_label, _parse_ts, estimate_current_room_power

MIN_DARK_LOAD_WATTS = 300.0
TURN_ON_RATIO = 0.85
TRIGGER_TURN_ON_RATIO = 0.75
STAY_ON_RATIO = 0.72
OVERALLOC_TOL_MIN_W = 90.0
OVERALLOC_TOL_FRAC = 0.15
UNDERALLOC_TOL_MIN_W = 250.0
UNDERALLOC_TOL_FRAC = 0.25
START_TRIGGER_WINDOW_S = 180.0
TRIGGER_MATCH_BONUS_W = 150.0
HYPOTHESIS_WINDOW_S = 3600.0
HYPOTHESIS_MIN_DURATION_S = 20.0
HYPOTHESIS_MIN_CLUSTER_DURATION_S = 30.0
HYPOTHESIS_MIN_ENERGY_WH = 5.0
HYPOTHESIS_ACTIVE_MIN_DURATION_S = 10.0
PULSE_TRAIN_MIN_PULSES = 3
PULSE_TRAIN_MAX_PULSE_S = 120.0
PULSE_TRAIN_MAX_GAP_S = 180.0
DURATION_SPLIT_BAND = 4.0


def slugify_dark_load_id(name: str, fallback: str = "appliance") -> str:
    """Create a deterministic, entity-id-safe slug for a dark load."""
    raw = re.sub(r"[^a-z0-9]+", "_", str(name or "").strip().lower()).strip("_")
    if raw:
        return raw[:40]
    h = hashlib.sha1(str(name or fallback).encode("utf-8")).hexdigest()[:8]
    return f"{fallback}_{h}"


def format_phase_labels(phases: list[str]) -> str:
    """Format phase entity IDs into short human labels (e.g. 'Phase A', 'Phase A + B')."""
    labels = [_channel_short_label(p) for p in phases if p and not str(p).startswith("virtual:")]
    if not labels:
        return ""
    if len(labels) == 1:
        lbl = labels[0]
        return lbl if lbl.lower().startswith(("phase", "l1", "l2", "l3")) else f"Phase {lbl}"
    return " + ".join(labels)


def _normalize_signature(raw: Any) -> dict[str, Any] | None:
    """Validate and normalize a single `(watts_total, watts_by_phase, phases)` signature."""
    if not isinstance(raw, dict):
        return None
    raw_bp = raw.get("watts_by_phase")
    clean_bp: dict[str, float] = {}
    if isinstance(raw_bp, dict):
        for k, v in raw_bp.items():
            ps = str(k or "").strip()
            if not ps or ps.startswith("virtual:"):
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv) and fv >= 50.0:
                clean_bp[ps] = round(fv, 1)

    try:
        wt = float(raw.get("watts_total") or 0.0)
    except (TypeError, ValueError):
        wt = 0.0
    if not math.isfinite(wt):
        wt = 0.0

    raw_phases = raw.get("phases")
    if not clean_bp and isinstance(raw_phases, list) and wt >= MIN_DARK_LOAD_WATTS:
        valid_p = [str(p).strip() for p in raw_phases if str(p).strip() and not str(p).strip().startswith("virtual:")]
        if valid_p:
            per_p = round(wt / len(valid_p), 1)
            clean_bp = {p: per_p for p in dict.fromkeys(valid_p)}

    wt = round(sum(clean_bp.values()), 1) if clean_bp else round(wt, 1)
    if wt < MIN_DARK_LOAD_WATTS or wt > 50000.0:
        return None
    phases = sorted(clean_bp.keys())
    return {
        "watts_total": wt,
        "watts_by_phase": clean_bp,
        "phases": phases,
        "phase_label": format_phase_labels(phases),
    }


def dark_load_signatures(dl: dict[str, Any]) -> list[dict[str, Any]]:
    """Return normalized list of power signatures for a dark load (backwards-compatible)."""
    raw_sigs = dl.get("signatures")
    if isinstance(raw_sigs, list) and raw_sigs:
        out = [s for s in (_normalize_signature(x) for x in raw_sigs) if s is not None]
        if out:
            return out
    single = _normalize_signature(dl)
    return [single] if single is not None else []


def best_signature_for_watts(dl: dict[str, Any], watts_live: float) -> dict[str, Any]:
    """Return the signature of `dl` whose `watts_total` is closest to `watts_live`."""
    sigs = dark_load_signatures(dl)
    if not sigs:
        return {"watts_total": float(dl.get("watts_total") or 0.0), "watts_by_phase": dict(dl.get("watts_by_phase") or {}), "phases": list(dl.get("phases") or []), "phase_label": str(dl.get("phase_label") or "")}
    return min(sigs, key=lambda s: abs(float(s["watts_total"]) - float(watts_live)))


def normalize_dark_load(raw: Any, *, existing_ids: set[str] | None = None) -> dict[str, Any] | None:
    """Validate and normalize a dark-load definition dict (1 or more wattage signatures)."""
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "").strip()
    if not name:
        return None
    area = str(raw.get("area") or "Unassigned").strip() or "Unassigned"

    sigs: list[dict[str, Any]] = []
    raw_sigs = raw.get("signatures")
    if isinstance(raw_sigs, list) and raw_sigs:
        for item in raw_sigs:
            ns = _normalize_signature(item)
            if ns is None:
                continue
            # Deduplicate near-identical signatures on the same appliance
            if any(
                s["phases"] == ns["phases"] and abs(s["watts_total"] - ns["watts_total"]) <= 25.0
                for s in sigs
            ):
                continue
            sigs.append(ns)
    if not sigs:
        single = _normalize_signature(raw)
        if single is not None:
            sigs.append(single)
    if not sigs:
        return None

    # Sort highest wattage first so primary `watts_total` is deterministic
    sigs.sort(key=lambda s: -float(s["watts_total"]))
    primary = sigs[0]

    dl_id = str(raw.get("id") or "").strip()
    if not dl_id:
        base = slugify_dark_load_id(name)
        used = existing_ids or set()
        dl_id = base
        idx = 2
        while dl_id in used:
            dl_id = f"{base}_{idx}"
            idx += 1

    all_phases = sorted({p for s in sigs for p in s["phases"]})
    raw_triggers = raw.get("start_triggers")
    if isinstance(raw_triggers, str):
        raw_triggers = [x.strip() for x in raw_triggers.split(",")]
    start_triggers: list[str] = []
    if isinstance(raw_triggers, (list, tuple, set)):
        for item in raw_triggers:
            tid = str(item or "").strip()
            if "." in tid and tid not in start_triggers:
                start_triggers.append(tid)
    return {
        "id": dl_id,
        "name": name[:60],
        "area": area[:60],
        "watts_total": primary["watts_total"],
        "watts_by_phase": dict(primary["watts_by_phase"]),
        "phases": list(primary["phases"]),
        "phase_label": primary["phase_label"],
        "all_phases": all_phases,
        "signatures": sigs,
        "start_triggers": start_triggers,
    }


def normalize_dark_loads_list(raw_list: Any) -> list[dict[str, Any]]:
    """Normalize a list of dark-load dicts, deduplicating IDs cleanly."""
    if not isinstance(raw_list, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_list:
        norm = normalize_dark_load(item, existing_ids=seen)
        if norm is None or norm["id"] in seen:
            continue
        seen.add(norm["id"])
        out.append(norm)
    return out


def find_dark_load_collisions(dark_loads: list[dict[str, Any]], *, rel_tol: float = 0.15) -> list[dict[str, Any]]:
    """Return warning dicts for pairs of dark loads with any overlapping `(phase, watts)` signature."""
    collisions: list[dict[str, Any]] = []
    for i in range(len(dark_loads)):
        a = dark_loads[i]
        sigs_a = dark_load_signatures(a)
        for j in range(i + 1, len(dark_loads)):
            b = dark_loads[j]
            sigs_b = dark_load_signatures(b)
            matched_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
            for sa in sigs_a:
                pa = set(sa.get("phases") or [])
                wa = float(sa.get("watts_total") or 0.0)
                for sb in sigs_b:
                    pb = set(sb.get("phases") or [])
                    wb = float(sb.get("watts_total") or 0.0)
                    same_scope = (not pa) or (not pb) or (pa == pb)
                    if not same_scope:
                        continue
                    hi = max(wa, wb, 1.0)
                    if abs(wa - wb) <= max(100.0, rel_tol * hi):
                        matched_pair = (sa, sb)
                        break
                if matched_pair is not None:
                    break
            if matched_pair is not None:
                sa, sb = matched_pair
                scope_lbl = sa.get("phase_label") or sb.get("phase_label") or "whole-house total"
                tr_a = set(a.get("start_triggers") or [])
                tr_b = set(b.get("start_triggers") or [])
                has_disambig = bool((tr_a or tr_b) and tr_a != tr_b)
                if has_disambig:
                    msg = (
                        f"{a['name']} ({sa['watts_total']:.0f} W) and {b['name']} ({sb['watts_total']:.0f} W) share {scope_lbl} "
                        "with similar wattage (start trigger disambiguates HA-started runs; manual starts may still be ambiguous)."
                    )
                else:
                    msg = (
                        f"{a['name']} ({sa['watts_total']:.0f} W) and {b['name']} ({sb['watts_total']:.0f} W) share {scope_lbl} "
                        "with similar wattage and may be ambiguous when running."
                    )
                collisions.append({
                    "ids": [a["id"], b["id"]],
                    "names": [a["name"], b["name"]],
                    "disambiguated_by_trigger": has_disambig,
                    "message": msg,
                })
    return collisions


def detect_recent_dark_triggers(
    dark_loads: list[dict[str, Any]],
    states_by_id: dict[str, dict[str, Any]],
    *,
    now_ts: float,
    prev_trigger_ts: dict[str, float] | None = None,
    window_s: float = START_TRIGGER_WINDOW_S,
) -> dict[str, float]:
    """Return `{dark_load_id: last_fired_ts}` for appliances whose optional start trigger fired recently.

    Start triggers are strictly an optional soft disambiguation signal: an appliance
    without a recent trigger still matches normally via residual power whenever it is
    turned on manually.
    """
    active: dict[str, float] = {}
    valid_ids = {str(d.get("id") or "") for d in dark_loads if isinstance(d, dict) and d.get("id")}
    for dl_id, ts in (prev_trigger_ts or {}).items():
        if dl_id in valid_ids and 0.0 <= (now_ts - float(ts)) <= window_s:
            active[dl_id] = float(ts)

    for dl in dark_loads:
        if not isinstance(dl, dict):
            continue
        dl_id = str(dl.get("id") or "")
        triggers = dl.get("start_triggers") or []
        if not dl_id or not triggers:
            continue
        for tid in triggers:
            st = states_by_id.get(str(tid))
            if not isinstance(st, dict):
                continue
            state_str = str(st.get("state") or "").strip().lower()
            if state_str in ("unknown", "unavailable", ""):
                continue
            attrs = st.get("attributes") or {}
            dom = str(tid).split(".", 1)[0].lower()
            cand_ts: float | None = None
            if dom in ("script", "automation", "remote"):
                lt = attrs.get("last_triggered")
                if lt:
                    cand_ts = _parse_ts(str(lt))
                if cand_ts is None and state_str == "on":
                    lc = st.get("last_changed") or st.get("last_updated")
                    cand_ts = _parse_ts(str(lc)) if lc else None
            elif dom in ("button", "input_button", "event"):
                cand_ts = _parse_ts(str(st.get("state") or ""))
                if cand_ts is None:
                    lc = st.get("last_changed") or st.get("last_updated")
                    cand_ts = _parse_ts(str(lc)) if lc else None
            else:
                # switch / light / input_boolean: only an ON state counts as a start trigger
                # (live event listener captures sub-second relay flashes into `prev_trigger_ts`).
                if state_str == "on":
                    lc = st.get("last_changed") or st.get("last_updated")
                    cand_ts = _parse_ts(str(lc)) if lc else None
            if cand_ts is not None and 0.0 <= (now_ts - cand_ts) <= window_s:
                if cand_ts > active.get(dl_id, -1.0):
                    active[dl_id] = cand_ts
    return active


def match_dark_loads_live(
    dark_loads: list[dict[str, Any]],
    resid_by_phase: dict[str, float],
    resid_total: float | None,
    prev_active_ids: set[str] | None = None,
    excluded_ids: set[str] | None = None,
    triggered_ids: set[str] | None = None,
) -> dict[str, float]:
    """Match configured dark loads against live post-HA residuals with hysteresis & conservation.

    Ranks valid subsets within lower/upper guards by closest symmetric L1 power match
    (plus a small parsimony penalty favoring single-device explanations, mild hysteresis,
    and a soft disambiguation bonus for appliances whose optional HA start trigger fired
    recently—without ever requiring a trigger for manually started appliances).
    Returns `{dark_load_id: attributed_watts}` for currently active dark loads.
    """
    if not dark_loads:
        return {}
    prev_set = prev_active_ids or set()
    excl_set = excluded_ids or set()
    trig_set = triggered_ids or set()
    has_phases = bool(resid_by_phase)
    avail_tot = max(0.0, float(resid_total)) if resid_total is not None else (
        sum(max(0.0, float(v)) for v in resid_by_phase.values()) if has_phases else 0.0
    )
    if avail_tot < MIN_DARK_LOAD_WATTS * STAY_ON_RATIO:
        return {}

    # Expand each appliance's power signatures into feasible candidates (mutually exclusive per appliance ID)
    candidates: list[dict[str, Any]] = []
    for dl in dark_loads:
        dl_id = str(dl.get("id") or "")
        if not dl_id or dl_id in excl_set:
            continue
        if dl_id in prev_set:
            ratio_req = STAY_ON_RATIO
        elif dl_id in trig_set:
            ratio_req = TRIGGER_TURN_ON_RATIO
        else:
            ratio_req = TURN_ON_RATIO
        for sig in dark_load_signatures(dl):
            wt = float(sig.get("watts_total") or 0.0)
            if wt < MIN_DARK_LOAD_WATTS:
                continue
            bp: dict[str, float] = sig.get("watts_by_phase") or {}
            feasible = (
                all(float(resid_by_phase[ps]) >= ratio_req * w_p for ps, w_p in bp.items())
                if (has_phases and bp and all(ps in resid_by_phase for ps in bp))
                else (avail_tot >= ratio_req * wt)
            )
            if feasible:
                candidates.append({
                    "id": dl_id,
                    "watts_total": wt,
                    "watts_by_phase": bp,
                })

    if not candidates:
        return {}

    # Exact subset search (up to 3 simultaneous distinct appliances when <= 12 candidates; greedy otherwise)
    max_k = min(3, len({c["id"] for c in candidates}))

    def _score_subset(sub: tuple[dict[str, Any], ...]) -> tuple[float, float, int, int] | None:
        sum_by_p: dict[str, float] = {}
        tol_by_p: dict[str, float] = {}
        has_prev_by_p: dict[str, bool] = {}
        sum_unphased = 0.0
        tol_unphased = 0.0
        has_prev_unphased = False
        sum_all = 0.0
        tot_tol = 0.0
        for dl in sub:
            wt = float(dl["watts_total"])
            sum_all += wt
            is_prev = dl["id"] in prev_set
            frac_tol = (1.0 - STAY_ON_RATIO) if is_prev else OVERALLOC_TOL_FRAC
            tot_tol += frac_tol * wt
            bp = dl.get("watts_by_phase") or {}
            if has_phases and bp and all(ps in resid_by_phase for ps in bp):
                for ps, w_p in bp.items():
                    sum_by_p[ps] = sum_by_p.get(ps, 0.0) + float(w_p)
                    tol_by_p[ps] = tol_by_p.get(ps, 0.0) + frac_tol * float(w_p)
                    if is_prev:
                        has_prev_by_p[ps] = True
            else:
                sum_unphased += wt
                tol_unphased += frac_tol * wt
                if is_prev:
                    has_prev_unphased = True

        # Hard conservation check: cannot over-allocate beyond residual + tolerance
        if sum_all > avail_tot + max(OVERALLOC_TOL_MIN_W, tot_tol):
            return None

        unexplained = 0.0
        overalloc = 0.0
        if has_phases and sum_by_p:
            for ps, assigned_p in sum_by_p.items():
                r_p = max(0.0, float(resid_by_phase.get(ps, 0.0)))
                p_tol = max(OVERALLOC_TOL_MIN_W, tol_by_p.get(ps, 0.0))
                if assigned_p > r_p + p_tol:
                    return None
                # Upper-bound closeness check for freshly activating loads:
                # do not match a small configured load (e.g. 838 W blender) against a
                # much larger unknown appliance (e.g. 1,760 W microwave) on the same phase;
                # leave it unmatched so Unidentified Loads proposes the true ~1,760 W device!
                if not has_prev_by_p.get(ps, False):
                    max_excess_p = max(UNDERALLOC_TOL_MIN_W, UNDERALLOC_TOL_FRAC * assigned_p)
                    if (r_p - assigned_p) > max_excess_p:
                        return None
                if assigned_p > r_p:
                    overalloc += assigned_p - r_p
                else:
                    unexplained += r_p - assigned_p
            # Include any remaining unphased dark load against leftover total residual
            if sum_unphased > 0.0:
                rem_tot = max(0.0, avail_tot - sum(sum_by_p.values()))
                u_tol = max(OVERALLOC_TOL_MIN_W, tol_unphased)
                if sum_unphased > rem_tot + u_tol:
                    return None
                if not has_prev_unphased:
                    max_excess_u = max(UNDERALLOC_TOL_MIN_W, UNDERALLOC_TOL_FRAC * sum_unphased)
                    if (rem_tot - sum_unphased) > max_excess_u:
                        return None
                overalloc += max(0.0, sum_unphased - rem_tot)
                unexplained += max(0.0, rem_tot - sum_unphased)
            # Also add unexplained power on phases not touched by this subset so subsets
            # covering more active phases score better (lower total error!).
            for ps, r_v in resid_by_phase.items():
                if ps not in sum_by_p and float(r_v) > 0.0:
                    unexplained += float(r_v)
        else:
            if not has_prev_unphased:
                max_excess_tot = max(UNDERALLOC_TOL_MIN_W, UNDERALLOC_TOL_FRAC * sum_all)
                if (avail_tot - sum_all) > max_excess_tot:
                    return None
            overalloc = max(0.0, sum_all - avail_tot)
            unexplained = max(0.0, avail_tot - sum_all)

        # Rank valid subsets by symmetric L1 closeness |r_p - assigned_p|, with a small
        # parsimony penalty (35 W per extra simultaneous device), mild hysteresis (40 W),
        # and a soft disambiguation bonus (150 W) for recently fired optional start triggers.
        kept_prev = sum(1 for dl in sub if dl["id"] in prev_set)
        trig_hits = sum(1 for dl in sub if dl["id"] in trig_set)
        l1_err = unexplained + overalloc
        cost = l1_err + 35.0 * (len(sub) - 1) - 40.0 * kept_prev - TRIGGER_MATCH_BONUS_W * trig_hits
        return (cost, l1_err, -trig_hits, -kept_prev)

    best_sub: tuple[dict[str, Any], ...] = ()
    best_score: tuple[float, float, int, int] | None = None

    if len(candidates) <= 12:
        for k in range(1, max_k + 1):
            for sub in combinations(candidates, k):
                # Mutual exclusion: at most one power signature per appliance may be active at once
                if k > 1 and len({c["id"] for c in sub}) < k:
                    continue
                sc = _score_subset(sub)
                if sc is not None and (best_score is None or sc < best_score):
                    best_score = sc
                    best_sub = sub
    else:
        # Greedy fallback for unusually large dark-load lists
        rem_p = {ps: max(0.0, float(v)) for ps, v in resid_by_phase.items()}
        rem_tot = avail_tot
        chosen: list[dict[str, Any]] = []
        chosen_ids: set[str] = set()
        ordered = sorted(
            candidates,
            key=lambda d: (d["id"] not in prev_set, d["id"] not in trig_set, -float(d["watts_total"])),
        )
        for dl in ordered:
            if dl["id"] in chosen_ids:
                continue
            wt = float(dl["watts_total"])
            bp = dl.get("watts_by_phase") or {}
            if dl["id"] in prev_set:
                ratio_req = STAY_ON_RATIO
            elif dl["id"] in trig_set:
                ratio_req = TRIGGER_TURN_ON_RATIO
            else:
                ratio_req = TURN_ON_RATIO
            if has_phases and bp and all(ps in rem_p for ps in bp):
                if all(rem_p[ps] >= ratio_req * w_p for ps, w_p in bp.items()):
                    chosen.append(dl)
                    chosen_ids.add(dl["id"])
                    for ps, w_p in bp.items():
                        rem_p[ps] = max(0.0, rem_p[ps] - w_p)
                    rem_tot = max(0.0, rem_tot - wt)
            elif rem_tot >= ratio_req * wt:
                chosen.append(dl)
                chosen_ids.add(dl["id"])
                rem_tot = max(0.0, rem_tot - wt)
        cand_sub = tuple(chosen)
        best_sub = cand_sub if _score_subset(cand_sub) is not None else ()

    if not best_sub:
        return {}

    # Final conservation-clamped attribution so attributed sum never exceeds live residual
    out: dict[str, float] = {}
    rem_tot_final = avail_tot
    for dl in sorted(best_sub, key=lambda d: -float(d["watts_total"])):
        wt = float(dl["watts_total"])
        bp = dl.get("watts_by_phase") or {}
        if has_phases and bp and all(ps in resid_by_phase for ps in bp):
            cap_p = sum(max(0.0, float(resid_by_phase[ps])) for ps in bp)
            attr = min(wt, cap_p, rem_tot_final)
        else:
            attr = min(wt, rem_tot_final)
        if attr >= MIN_DARK_LOAD_WATTS * 0.5:
            out[dl["id"]] = round(attr, 1)
            rem_tot_final = max(0.0, rem_tot_final - attr)
    return out


def evaluate_dark_loads_on_residuals(
    dark_loads: list[dict[str, Any]],
    resid_by_phase: dict[str, np.ndarray],
    resid_total: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, int]:
    """Replay `match_dark_loads_live()` chronologically across post-fit test residuals.

    Runs strictly post-fit (never enters `X` or modifies HA device weights) so held-out
    test R² and MAE can transparently reflect configured Unmetered Appliances without
    any circular target leakage into learned lights/switches.

    Returns `(dark_pred_by_phase, dark_pred_total, active_row_count)`.
    """
    n_rows = len(resid_total)
    norm_dls = normalize_dark_loads_list(dark_loads)
    phase_keys = list(resid_by_phase.keys())
    dark_by_p: dict[str, np.ndarray] = {ps: np.zeros(n_rows, dtype=float) for ps in phase_keys}
    dark_tot = np.zeros(n_rows, dtype=float)
    if not norm_dls or n_rows == 0:
        return dark_by_p, dark_tot, 0

    dl_by_id = {d["id"]: d for d in norm_dls}
    min_thresh = MIN_DARK_LOAD_WATTS * STAY_ON_RATIO
    prev_active: set[str] = set()
    active_rows = 0

    for i in range(n_rows):
        rt = float(resid_total[i])
        if not prev_active and rt < min_thresh:
            if not phase_keys or all(float(resid_by_phase[ps][i]) < min_thresh for ps in phase_keys):
                continue
        r_bp_i = {ps: float(resid_by_phase[ps][i]) for ps in phase_keys}
        matched = match_dark_loads_live(norm_dls, r_bp_i, rt, prev_active_ids=prev_active)
        prev_active = set(matched.keys())
        if not matched:
            continue
        active_rows += 1
        row_sum = 0.0
        for dl_id, w_live in matched.items():
            row_sum += w_live
            dl = dl_by_id.get(dl_id)
            if not dl or not phase_keys:
                continue
            bp = best_signature_for_watts(dl, w_live).get("watts_by_phase") or {}
            bp_sum = sum(float(v) for v in bp.values()) if bp else 0.0
            if bp and bp_sum > 1e-6:
                for ps, w_p in bp.items():
                    if ps in dark_by_p:
                        dark_by_p[ps][i] += w_live * (float(w_p) / bp_sum)
            else:
                pos_sum = sum(max(0.0, r_bp_i[ps]) for ps in phase_keys)
                if pos_sum > 1e-6:
                    for ps in phase_keys:
                        if r_bp_i[ps] > 0.0:
                            dark_by_p[ps][i] += w_live * (r_bp_i[ps] / pos_sum)
        dark_tot[i] = row_sum

    return dark_by_p, dark_tot, active_rows


def hypothesis_signature(phases: list[str], watts_total: float) -> str:
    """Stable coarse signature key for grouping/dismissing unexplained plateaus."""
    # Bucket watts to nearest 100 W (or ~15% band) for clean dismissal matching
    bucket = int(round(float(watts_total) / 100.0) * 100)
    ph_part = ",".join(sorted(str(p) for p in phases if p)) or "total"
    return f"{ph_part}:{bucket}"


def _collapse_pulse_trains(cluster: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse chains of >= 3 short repeated pulses (e.g. PWM/thermostat cycles) into one run."""
    short_eps = sorted(
        (ep for ep in cluster if float(ep.get("duration_s") or 0.0) <= PULSE_TRAIN_MAX_PULSE_S),
        key=lambda e: float(e["t_start"]),
    )
    if len(short_eps) < PULSE_TRAIN_MIN_PULSES:
        return cluster

    chains: list[list[dict[str, Any]]] = []
    for ep in short_eps:
        if chains:
            prev = chains[-1][-1]
            gap = float(ep["t_start"]) - float(prev["t_end"])
            if 0.0 <= gap <= PULSE_TRAIN_MAX_GAP_S:
                chains[-1].append(ep)
                continue
        chains.append([ep])

    merged_ids: set[int] = set()
    trains: list[dict[str, Any]] = []
    for chain in chains:
        if len(chain) < PULSE_TRAIN_MIN_PULSES:
            continue
        merged_ids.update(id(ep) for ep in chain)
        tot_active_dur = sum(float(ep["duration_s"]) for ep in chain)
        phases = list(chain[0]["phases"])
        if phases:
            w_by_p = {
                ps: round(
                    sum(float(ep["watts_by_phase"].get(ps, 0.0)) * float(ep["duration_s"]) for ep in chain)
                    / max(tot_active_dur, 1.0),
                    0,
                )
                for ps in phases
            }
            w_tot = round(sum(w_by_p.values()), 0)
        else:
            w_by_p = {}
            w_tot = round(
                sum(float(ep["watts_total"]) * float(ep["duration_s"]) for ep in chain)
                / max(tot_active_dur, 1.0),
                0,
            )
        t_start = float(chain[0]["t_start"])
        t_end = float(chain[-1]["t_end"])
        trains.append({
            "t_start": t_start,
            "t_end": t_end,
            "duration_s": tot_active_dur,
            "span_s": max(tot_active_dur, t_end - t_start),
            "active_now": any(bool(ep.get("active_now")) for ep in chain),
            "watts_total": w_tot,
            "watts_by_phase": w_by_p,
            "phases": phases,
            "pulse_count": sum(int(ep.get("pulse_count") or 1) for ep in chain),
        })

    if not trains:
        return cluster
    kept = [ep for ep in cluster if id(ep) not in merged_ids]
    return sorted(kept + trains, key=lambda e: float(e["t_start"]))


def _split_episodes_by_duration(
    episodes: list[dict[str, Any]],
    *,
    depth: int = 0,
) -> list[list[dict[str, Any]]]:
    """Split a wattage cluster into distinct run-length bands (4x median ratio).

    Separates look-alike wattages with very different run lengths (e.g. a 90 s
    kettle vs a 25 min space heater on the same phase) while avoiding splitting
    an in-progress active run away from earlier completed runs.
    """
    completed = [ep for ep in episodes if not ep.get("active_now")]
    active = [ep for ep in episodes if ep.get("active_now")]
    if len(completed) < 2 or depth >= 3:
        return [episodes]

    durs = sorted(float(ep.get("span_s") or ep["duration_s"]) for ep in completed)
    typical = durs[len(durs) // 2]
    lo = typical / DURATION_SPLIT_BAND
    hi = typical * DURATION_SPLIT_BAND
    core = [ep for ep in completed if lo <= float(ep.get("span_s") or ep["duration_s"]) <= hi]
    shorter = [ep for ep in completed if float(ep.get("span_s") or ep["duration_s"]) < lo]
    longer = [ep for ep in completed if float(ep.get("span_s") or ep["duration_s"]) > hi]
    if not shorter and not longer:
        return [episodes]

    groups: list[list[dict[str, Any]]] = [core] if core else []
    for rest in (shorter, longer):
        if rest:
            groups.extend(_split_episodes_by_duration(rest, depth=depth + 1))

    # Re-attach any active-now episode to the closest compatible duration group
    for act in active:
        act_d = float(act.get("span_s") or act["duration_s"])
        best_g = min(
            groups,
            key=lambda g: abs(
                sorted(float(e.get("span_s") or e["duration_s"]) for e in g)[len(g) // 2] - act_d
            ),
        )
        best_g.append(act)
    return groups


def _associate_running_device(
    cluster: list[dict[str, Any]],
    device_on_history: list[tuple[float, frozenset[str]]] | None,
    device_names: dict[str, str] | None,
    *,
    cutoff_ts: float,
) -> tuple[str, str, float] | None:
    """Identify a controllable HA device that is ON far more often during this load than baseline."""
    if not device_on_history:
        return None
    recent = [(t, devs) for t, devs in device_on_history if t >= cutoff_ts]
    n_tot = len(recent)
    if n_tot < 10:
        return None

    tot_dur = sum(float(e["duration_s"]) for e in cluster)
    pulse_total = sum(int(e.get("pulse_count") or 1) for e in cluster)
    if len(cluster) < 2 and pulse_total < PULSE_TRAIN_MIN_PULSES and tot_dur < 120.0:
        return None

    ep_samples = [
        devs
        for t, devs in recent
        if any((float(ep["t_start"]) - 15.0) <= t <= (float(ep["t_end"]) + 15.0) for ep in cluster)
    ]
    n_ep = len(ep_samples)
    if n_ep < 2:
        return None

    base_counts: dict[str, int] = {}
    for _, devs in recent:
        for d in devs:
            base_counts[d] = base_counts.get(d, 0) + 1

    ep_counts: dict[str, int] = {}
    for devs in ep_samples:
        for d in devs:
            ep_counts[d] = ep_counts.get(d, 0) + 1

    best: tuple[float, float, str] | None = None
    for eid, c_ep in ep_counts.items():
        base_rate = base_counts.get(eid, 0) / n_tot
        if base_rate <= 0.0 or base_rate > 0.65:
            continue
        share_on = c_ep / n_ep
        if share_on < 0.50:
            continue
        lift = share_on / max(base_rate, 0.05)
        if lift < 2.0:
            continue
        cand = (lift, share_on, eid)
        if best is None or cand > best:
            best = cand

    if best is None:
        return None
    lift, _share, eid = best
    disp = str((device_names or {}).get(eid) or eid.split(".", 1)[-1].replace("_", " ").title())
    return eid, disp, round(lift, 1)


def detect_unidentified_loads(
    samples: list[tuple[float, dict[str, float], float | None]],
    *,
    now_ts: float,
    min_watts: float = MIN_DARK_LOAD_WATTS,
    min_duration_s: float = HYPOTHESIS_MIN_DURATION_S,
    min_cluster_duration_s: float = HYPOTHESIS_MIN_CLUSTER_DURATION_S,
    min_energy_wh: float = HYPOTHESIS_MIN_ENERGY_WH,
    active_min_duration_s: float = HYPOTHESIS_ACTIVE_MIN_DURATION_S,
    window_s: float = HYPOTHESIS_WINDOW_S,
    dismissed_sigs: set[str] | None = None,
    configured_dark_loads: list[dict[str, Any]] | None = None,
    device_on_history: list[tuple[float, frozenset[str]]] | None = None,
    device_names: dict[str, str] | None = None,
    max_items: int = 5,
) -> list[dict[str, Any]]:
    """Detect and cluster unexplained >= `min_watts` plateaus from the last hour's residuals.

    Each sample is `(unix_ts, post_dark_resid_by_phase, post_dark_resid_total)`.
    Returns compact hypothesized dark-load summaries suitable for the main dashboard
    and Settings UI.
    """
    if not samples:
        return []
    cutoff = now_ts - window_s
    recent = [s for s in samples if s[0] >= cutoff]
    if not recent:
        return []

    dismissed = dismissed_sigs or set()

    def _sample_elevated_w(s: tuple[float, dict[str, float], float | None]) -> float:
        _t, r_bp, r_tot = s
        if r_bp:
            pos_sum = sum(max(0.0, float(v)) for v in r_bp.values())
            if r_tot is not None:
                return max(0.0, min(float(r_tot), pos_sum)) if float(r_tot) > 0.0 else 0.0
            return pos_sum
        return max(0.0, float(r_tot)) if r_tot is not None else 0.0

    # Extract contiguous elevated episodes (>= min_watts)
    episodes: list[dict[str, Any]] = []
    n = len(recent)
    idx = 0
    while idx < n:
        if _sample_elevated_w(recent[idx]) < min_watts:
            idx += 1
            continue
        i0 = idx
        while idx < n and _sample_elevated_w(recent[idx]) >= (0.75 * min_watts):
            idx += 1
        i1 = idx - 1  # inclusive end

        t_start = recent[i0][0]
        is_trailing = (i1 == n - 1) and ((now_ts - recent[i1][0]) <= 180.0) and (_sample_elevated_w(recent[i1]) >= min_watts)
        t_end = now_ts if is_trailing else (recent[i1 + 1][0] if (i1 + 1) < n else recent[i1][0])
        dur_s = max(0.0, t_end - t_start)
        req_dur = active_min_duration_s if is_trailing else min_duration_s
        if dur_s < req_dur:
            continue

        seg = recent[i0 : i1 + 1]
        # Compute median residual per phase across the plateau
        all_ps: set[str] = set()
        for _, r_bp, _ in seg:
            all_ps.update(r_bp.keys())

        w_by_p: dict[str, float] = {}
        if all_ps:
            raw_meds: dict[str, float] = {}
            for ps in sorted(all_ps):
                vals = sorted(max(0.0, float(r_bp.get(ps, 0.0))) for _, r_bp, _ in seg)
                mid = vals[len(vals) // 2]
                raw_meds[ps] = mid
            pos_tot = sum(raw_meds.values())
            if pos_tot < min_watts:
                continue
            for ps, val in raw_meds.items():
                if val >= max(100.0, 0.20 * pos_tot):
                    w_by_p[ps] = round(val, 0)
            w_tot = round(sum(w_by_p.values()), 0)
        else:
            vals = sorted(_sample_elevated_w(s) for s in seg)
            w_tot = round(vals[len(vals) // 2], 0)

        if w_tot < min_watts:
            continue

        episodes.append({
            "t_start": t_start,
            "t_end": t_end,
            "duration_s": dur_s,
            "active_now": is_trailing,
            "watts_total": w_tot,
            "watts_by_phase": w_by_p,
            "phases": sorted(w_by_p.keys()),
        })

    if not episodes:
        return []

    # Cluster repeated episodes with matching phase set and watts within ±20%,
    # collapse rapid thermostatic pulse trains, and split distinct run-length bands.
    raw_clusters: list[list[dict[str, Any]]] = []
    for ep in episodes:
        placed = False
        for cl in raw_clusters:
            ref = cl[0]
            if ref["phases"] == ep["phases"]:
                hi = max(ref["watts_total"], ep["watts_total"], 1.0)
                if abs(ref["watts_total"] - ep["watts_total"]) <= max(120.0, 0.20 * hi):
                    cl.append(ep)
                    placed = True
                    break
        if not placed:
            raw_clusters.append([ep])

    clusters: list[list[dict[str, Any]]] = []
    for cl in raw_clusters:
        collapsed = _collapse_pulse_trains(cl)
        clusters.extend(_split_episodes_by_duration(collapsed))

    out: list[dict[str, Any]] = []
    base_sig_counts: dict[str, int] = {}
    for cl in clusters:
        phases = cl[0]["phases"]
        # Duration-weighted representative watts
        tot_dur = sum(e["duration_s"] for e in cl)
        if phases:
            w_by_p = {
                ps: round(sum(e["watts_by_phase"].get(ps, 0.0) * e["duration_s"] for e in cl) / max(tot_dur, 1.0), 0)
                for ps in phases
            }
            w_tot = round(sum(w_by_p.values()), 0)
        else:
            w_by_p = {}
            w_tot = round(sum(e["watts_total"] * e["duration_s"] for e in cl) / max(tot_dur, 1.0), 0)

        base_sig = hypothesis_signature(phases, w_tot)
        # Skip past-hour plateaus that already match a configured dark load (e.g. right after
        # the user names a load that was running a few minutes ago).
        if configured_dark_loads:
            already_tracked = False
            for dl in configured_dark_loads:
                for dl_sig in dark_load_signatures(dl):
                    dl_p = sorted(dl_sig.get("phases") or [])
                    dl_w = float(dl_sig.get("watts_total") or 0.0)
                    same_ph = (not dl_p) or (dl_p == phases)
                    if same_ph and abs(dl_w - w_tot) <= max(120.0, 0.20 * max(dl_w, w_tot, 1.0)):
                        already_tracked = True
                        break
                if already_tracked:
                    break
            if already_tracked:
                continue
        active_now = any(e["active_now"] for e in cl)
        # Filter out trivial completed blips (e.g. a 20 s 469 W coffee-maker rinse = 2.6 Wh)
        # while still surfacing currently active loads immediately and preserving multi-pulse cycles.
        energy_wh = (float(w_tot) * float(tot_dur)) / 3600.0
        if not active_now and (tot_dur < min_cluster_duration_s or energy_wh < min_energy_wh):
            continue
        base_sig_counts[base_sig] = base_sig_counts.get(base_sig, 0) + 1
        med_span = sorted(float(e.get("span_s") or e["duration_s"]) for e in cl)[len(cl) // 2]
        dur_tag = "short" if med_span < 300.0 else ("med" if med_span < 1800.0 else "long")
        last_end = max(e["t_end"] for e in cl)
        pulse_total = sum(int(e.get("pulse_count") or 1) for e in cl)
        assoc = _associate_running_device(
            cl, device_on_history, device_names, cutoff_ts=cutoff
        )
        item: dict[str, Any] = {
            "sig": base_sig,
            "_base_sig": base_sig,
            "_dur_tag": dur_tag,
            "watts_total": w_tot,
            "watts_by_phase": w_by_p,
            "phases": phases,
            "phase_label": format_phase_labels(phases),
            "active_now": active_now,
            "duration_s": round(tot_dur, 0),
            "last_seen_ago_s": 0 if active_now else max(0, int(round(now_ts - last_end))),
            "occurrences": len(cl),
        }
        if pulse_total > len(cl):
            item["pulse_count"] = pulse_total
        if assoc is not None:
            item["likely_device"] = assoc[0]
            item["likely_device_name"] = assoc[1]
            item["likely_device_lift"] = assoc[2]
        out.append(item)

    # Disambiguate signatures only when duration-splitting produced multiple bands for the same wattage
    final_out: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    for item in out:
        bsig = item.pop("_base_sig")
        dtag = item.pop("_dur_tag")
        sig = f"{bsig}:{dtag}" if base_sig_counts.get(bsig, 0) > 1 else bsig
        if sig in seen_sigs:
            sig = f"{sig}:{int(item['duration_s'])}"
        seen_sigs.add(sig)
        item["sig"] = sig
        if sig in dismissed or bsig in dismissed:
            continue
        final_out.append(item)

    final_out.sort(key=lambda x: (not x["active_now"], -float(x["watts_total"])))
    return final_out[:max_items]


def _active_non_light_device_ids(
    model: dict[str, Any],
    states_by_id: dict[str, dict[str, Any]],
) -> frozenset[str]:
    """Return active non-light controllable HA entities from `model['features']`."""
    active: list[str] = []
    seen: set[str] = set()
    for feat in model.get("features") or []:
        for m in feat.get("members") or []:
            eid = str(m or "")
            if not eid or eid in seen or eid.startswith("light."):
                continue
            seen.add(eid)
            st = states_by_id.get(eid)
            if not st:
                continue
            sv = str(st.get("state") or "").lower()
            if eid.startswith("media_player."):
                if sv in ("on", "playing", "paused", "buffering"):
                    active.append(eid)
            elif eid.startswith("climate."):
                if sv not in ("off", "unavailable", "unknown", ""):
                    active.append(eid)
            elif sv == "on":
                active.append(eid)
    return frozenset(active)


def build_residual_samples_from_history(
    model: dict[str, Any],
    history_by_entity: dict[str, Any],
    *,
    start_ts: float,
    end_ts: float,
    step_s: float = 15.0,
    device_overrides: dict[str, float] | None = None,
    dark_loads: list[dict[str, Any]] | None = None,
    return_device_on: bool = False,
) -> Any:
    """Replay the last ~60 min of recorder history to backfill the dark-load residual buffer.

    Runs in O(total_events + (end_ts - start_ts) / step_s) (~10 ms for 1 hour), so
    Unidentified Loads (Last Hour) survives Home Assistant restarts immediately.
    """
    if not model or not history_by_entity or end_ts <= start_ts or step_s <= 0.0:
        return ([], []) if return_device_on else []

    timelines: dict[str, list[tuple[float, dict[str, Any]]]] = {}
    for eid, series in history_by_entity.items():
        seid = str(eid or "")
        if not seid:
            continue
        pts: list[tuple[float, dict[str, Any]]] = []
        if isinstance(series, CompactSeries):
            u = series.unit or "W"
            for t_v, w_v in zip(series.ts, series.vals):
                pts.append((
                    float(t_v),
                    {"entity_id": seid, "state": str(float(w_v)), "attributes": {"unit_of_measurement": u}},
                ))
        elif isinstance(series, list):
            for row in series:
                if not isinstance(row, dict):
                    continue
                raw_ts = row.get("last_updated") or row.get("last_changed")
                t_val = _parse_ts(raw_ts) if raw_ts else None
                if t_val is None:
                    continue
                st_dict = {
                    "entity_id": seid,
                    "state": str(row.get("state") or ""),
                    "attributes": dict(row.get("attributes") or {}),
                }
                pts.append((float(t_val), st_dict))
        if pts:
            pts.sort(key=lambda x: x[0])
            timelines[seid] = pts

    if not timelines:
        return ([], []) if return_device_on else []

    pointers: dict[str, int] = {eid: 0 for eid in timelines}
    cur_states: dict[str, dict[str, Any]] = {}
    active_dark: set[str] = set()
    samples: list[tuple[float, dict[str, float], float | None]] = []
    dev_on_samples: list[tuple[float, frozenset[str]]] = []

    t_cur = float(start_ts)
    while t_cur <= end_ts + 1e-6:
        for eid, pts in timelines.items():
            idx = pointers[eid]
            n_pts = len(pts)
            while idx < n_pts and pts[idx][0] <= t_cur:
                cur_states[eid] = pts[idx][1]
                idx += 1
            pointers[eid] = idx

        if cur_states:
            live = estimate_current_room_power(
                model,
                cur_states,
                device_overrides=device_overrides,
                dark_loads=dark_loads,
                prev_active_dark_ids=active_dark,
            )
            active_dark = set((live.get("active_dark_loads") or {}).keys())
            samples.append((
                t_cur,
                dict(live.get("post_dark_residual_by_phase") or {}),
                live.get("post_dark_residual_total"),
            ))
            if return_device_on:
                dev_on_samples.append((t_cur, _active_non_light_device_ids(model, cur_states)))
        t_cur += step_s

    if return_device_on:
        return samples, dev_on_samples
    return samples

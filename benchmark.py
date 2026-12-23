#!/usr/bin/env python3
"""Hybrid household power-disaggregation benchmark (real AMPds2 background + simulated devices).

Evaluates how accurately `wattology` recovers ground-truth device wattages
and phase/circuit assignments across:
  - Household sizes: e.g. 40 (small), 80 (medium), 150 (large) controllable devices
  - History spans:   1, 3, 7, 14 days
  - Meter topologies: single, 2-phase, 3-phase, per-circuit (12 clamped + virtual:unmonitored)

Usage:
  python3 benchmark.py
  python3 benchmark.py --sizes 40,80,150 --days 1,3,7,14 --topologies single,2-phase,3-phase,per-circuit
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from typing import Any

import numpy as np

import wattology as pe

DEFAULT_AMPDS2_CSV: str | None = os.environ.get("AMPDS2_CSV") or None


def load_background(days: int, ampds2_csv: str | None, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return 1-minute timestamps, 3 raw unmonitored background channels, and 3 metered loads."""
    n = days * 1440
    t = np.arange(n, dtype=float) * 60.0

    if ampds2_csv and os.path.exists(ampds2_csv):
        rows: list[dict[str, str]] = []
        with open(ampds2_csv) as f:
            for r in csv.DictReader(f):
                if len(rows) >= n:
                    break
                if None in r.values() or any(v == "" for v in r.values()):
                    continue
                rows.append(r)
        if len(rows) >= n:
            def _col(name: str) -> np.ndarray:
                return np.array([float(r[name]) for r in rows[:n]], dtype=float)

            # Real unmonitored residential background (scaled slightly so it's realistic per channel)
            bg = {
                "bg0": _col("BME") * 0.25 + _col("RSE") + _col("DNE") + rng.normal(0.0, 2.0, n),
                "bg1": _col("FRE") * 0.4 + _col("OFE") + _col("TVE") + rng.normal(0.0, 2.0, n),
                "bg2": _col("UNE") * 0.5 + _col("EQE") + _col("HTE") + rng.normal(0.0, 2.5, n),
            }
            metered = {
                "sensor.fridge_watts": _col("FGE"),
                "sensor.dryer_watts": _col("CDE"),
                "sensor.dishwasher_watts": _col("DWE"),
            }
            return t, bg, metered

    # Fallback synthetic background if AMPds2 CSV is unavailable
    tod = (t / 3600.0) % 24.0
    diurnal = 80.0 + 60.0 * np.sin((tod - 6.0) * np.pi / 12.0) ** 2
    bg = {
        "bg0": diurnal + rng.normal(0.0, 5.0, n),
        "bg1": 0.8 * diurnal + rng.normal(0.0, 5.0, n),
        "bg2": 1.2 * diurnal + rng.normal(0.0, 6.0, n),
    }
    metered = {
        "sensor.fridge_watts": 10.0 + 130.0 * ((np.sin(t / 1200.0) > 0.3).astype(float)),
        "sensor.dryer_watts": 3000.0 * ((np.sin(t / 14000.0) > 0.94).astype(float)),
        "sensor.dishwasher_watts": 1100.0 * ((np.sin(t / 11000.0) > 0.92).astype(float)),
    }
    return t, bg, metered


def simulate_household(
    n_devices: int,
    days: int,
    topology: str,
    seed: int = 42,
    ampds2_csv: str | None = DEFAULT_AMPDS2_CSV,
) -> dict[str, Any]:
    """Simulate `n_devices` controllable HA devices over `days` on real AMPds2 background."""
    rng = np.random.default_rng(seed)
    t, bg, metered = load_background(days, ampds2_csv, rng)
    n = len(t)
    tod_hr = (t / 3600.0) % 24.0
    # Human waking-hours activity multiplier (quiet overnight 00:00-06:30, busy evening 17:00-22:30)
    awake_prob = np.where((tod_hr >= 7.0) & (tod_hr <= 23.0), 1.0, 0.08)
    evening_boost = np.where((tod_hr >= 17.5) & (tod_hr <= 22.5), 2.0, 1.0)
    activity = awake_prob * evening_boost

    # Configure channels for each topology
    if topology == "single":
        channels = ["sensor.mains_total"]
    elif topology == "2-phase":
        channels = ["sensor.mains_a", "sensor.mains_b"]
    elif topology == "3-phase":
        channels = ["sensor.mains_a", "sensor.mains_b", "sensor.mains_c"]
    elif topology == "hybrid":
        # Hybrid 2-phase (L1, L2) + 6 monitored circuits + 2 per-phase unmonitored residuals
        channels = [f"sensor.panel_c{i:02d}_power" for i in range(1, 7)] + [
            "virtual:unmonitored_L1",
            "virtual:unmonitored_L2",
        ]
    elif topology == "per-circuit":
        # 12 clamped circuits + 1 virtual:unmonitored channel (~15% unclamped breakers)
        channels = [f"sensor.panel_c{i:02d}_power" for i in range(1, 13)] + [pe.VIRTUAL_UNMONITORED_CHANNEL]
    else:
        raise ValueError(f"Unknown topology: {topology}")

    n_ch = len(channels)
    y_ch: dict[str, np.ndarray] = {c: np.zeros(n, dtype=float) for c in channels}

    # Distribute unmonitored AMPds2 background across channels
    bg_total = bg["bg0"] + bg["bg1"] + bg["bg2"]
    if topology == "single":
        y_ch[channels[0]] += bg_total
    elif topology == "2-phase":
        y_ch[channels[0]] += bg["bg0"] + 0.5 * bg["bg2"]
        y_ch[channels[1]] += bg["bg1"] + 0.5 * bg["bg2"]
    elif topology == "3-phase":
        y_ch[channels[0]] += bg["bg0"]
        y_ch[channels[1]] += bg["bg1"]
        y_ch[channels[2]] += bg["bg2"]
    elif topology == "hybrid":
        # Put ~45% of background across the 6 monitored circuits, ~55% across L1/L2 unmonitored residuals
        c_shares = rng.dirichlet(np.ones(6)) * 0.45
        for ci in range(6):
            y_ch[channels[ci]] += bg_total * c_shares[ci] + rng.normal(0.0, 1.5, n)
        y_ch["virtual:unmonitored_L1"] += 0.55 * (bg["bg0"] + 0.5 * bg["bg2"]) + rng.normal(0.0, 2.0, n)
        y_ch["virtual:unmonitored_L2"] += 0.55 * (bg["bg1"] + 0.5 * bg["bg2"]) + rng.normal(0.0, 2.0, n)
    else:
        # Spread background across the 12 circuits + virtual:unmonitored
        shares = rng.dirichlet(np.ones(n_ch))
        for ci, c in enumerate(channels):
            y_ch[c] += bg_total * shares[ci] + rng.normal(0.0, 1.5, n)

    # Inject realistic unmonitored short-term high-power loads every day
    # (microwave 1200W, kettle 1500W, washing machine heater 1800W)
    for _ in range(days * 2):  # ~2 microwave/kettle bursts/day
        s = int(rng.integers(10, max(11, n - 10)))
        dur = int(rng.integers(2, 6))
        c_pick = channels[int(rng.integers(0, n_ch))]
        y_ch[c_pick][s : min(n, s + dur)] += float(rng.choice([1200.0, 1500.0]))
    for _ in range(max(1, days // 2)):  # ~1 unmonitored washer heater every 2 days
        s = int(rng.integers(10, max(11, n - 20)))
        dur = int(rng.integers(8, 18))
        c_pick = channels[int(rng.integers(0, n_ch))]
        y_ch[c_pick][s : min(n, s + dur)] += 1800.0

    # Route metered appliances cleanly onto channels
    if topology == "single":
        y_ch[channels[0]] += metered["sensor.fridge_watts"] + metered["sensor.dryer_watts"] + metered["sensor.dishwasher_watts"]
    else:
        y_ch[channels[0]] += metered["sensor.fridge_watts"]
        y_ch[channels[1 % n_ch]] += metered["sensor.dishwasher_watts"]
        # 240V dryer split 50/50 across 2 channels
        y_ch[channels[1 % n_ch]] += 0.5 * metered["sensor.dryer_watts"]
        y_ch[channels[2 % n_ch]] += 0.5 * metered["sensor.dryer_watts"]

    # Build N controllable devices across realistic rooms & usage tiers
    rooms = [
        "Kitchen", "Living Room", "Bedroom", "Hallway", "Bathroom East",
        "Bathroom West", "Office", "Gym", "Dining Room", "Garage", "Basement", "Attic",
    ]
    X = np.zeros((n, n_devices), dtype=float)
    entity_ids: list[str] = []
    area_map: dict[str, str] = {}
    true_watts: dict[str, float] = {}
    true_channels: dict[str, list[str]] = {}

    # Track paired colinear fixtures (~5% of devices)
    n_pairs = max(1, n_devices // 40)
    pair_leaders: dict[int, int] = {}
    for p in range(n_pairs):
        lead = 2 * p
        foll = 2 * p + 1
        if foll < n_devices:
            pair_leaders[foll] = lead

    for j in range(n_devices):
        room = rooms[j % len(rooms)]
        u = rng.random()
        if j < int(0.05 * n_devices):
            # 240V high-power device (AC / shop heater / EV trickle)
            eid = f"switch.hvac_load_{j:03d}"
            watts = float(np.round(rng.uniform(600.0, 1400.0), 1))
            toggles_per_day = float(rng.uniform(0.6, 2.0))
            mean_dur_min = float(rng.uniform(25.0, 90.0))
            if n_ch >= 2:
                c1 = int(rng.integers(0, n_ch))
                c2 = (c1 + 1) % n_ch
                ch_assign = {channels[c1]: 0.5 * watts, channels[c2]: 0.5 * watts}
            else:
                ch_assign = {channels[0]: watts}
        elif u < 0.55:
            # Frequent daily light/switch
            eid = f"light.daily_{j:03d}"
            watts = float(np.round(rng.uniform(12.0, 140.0), 1))
            toggles_per_day = float(rng.uniform(1.5, 4.5))
            mean_dur_min = float(rng.uniform(15.0, 120.0))
            c1 = int(rng.integers(0, n_ch))
            ch_assign = {channels[c1]: watts}
        elif u < 0.82:
            # Occasional room light / fan / media player
            eid = f"light.occasional_{j:03d}"
            watts = float(np.round(rng.uniform(20.0, 220.0), 1))
            toggles_per_day = float(rng.uniform(0.4, 1.4))
            mean_dur_min = float(rng.uniform(20.0, 90.0))
            c1 = int(rng.integers(0, n_ch))
            ch_assign = {channels[c1]: watts}
        else:
            # Rare closet / attic / guest room light (1-3x per week)
            eid = f"light.rare_{j:03d}"
            watts = float(np.round(rng.uniform(15.0, 95.0), 1))
            toggles_per_day = float(rng.uniform(0.12, 0.45))
            mean_dur_min = float(rng.uniform(5.0, 35.0))
            c1 = int(rng.integers(0, n_ch))
            ch_assign = {channels[c1]: watts}

        entity_ids.append(eid)
        area_map[eid] = room
        true_watts[eid] = watts
        true_channels[eid] = sorted(pe._channel_short_label(c) for c in ch_assign.keys())

        if j in pair_leaders:
            # Colinear partner: tracks leader 95% of the time
            X[:, j] = X[:, pair_leaders[j]].copy()
            # Keep same room for realism
            area_map[eid] = area_map[entity_ids[pair_leaders[j]]]
        else:
            # Generate realistic diurnal ON/OFF events
            p_on_base = toggles_per_day / max(1.0, float(np.sum(activity[:1440])))
            idx = 0
            while idx < n:
                if rng.random() < p_on_base * activity[idx]:
                    dur = max(3, int(rng.exponential(mean_dur_min)))
                    X[idx : min(n, idx + dur), j] = 1.0
                    idx += dur + 3  # cooldown
                else:
                    idx += 1

        for c, w_c in ch_assign.items():
            y_ch[c] = y_ch[c] + X[:, j] * w_c

    y_total = sum(y_ch.values())
    phase_sensors = [] if topology == "single" else channels

    t0 = time.perf_counter()
    Xf, groups, constant_devs = pe.build_features(
        X, entity_ids, area_map, mode="group", timestamps=t, cluster_on="delta",
    )
    res = pe.fit_nnls_model(
        Xf, groups, y_ch, y_total, phase_sensors,
        ridge=0.01, regression="delta", timestamps=t, metered_power=metered,
    )
    elapsed = time.perf_counter() - t0

    # Evaluate group-level wattage recovery & phase/circuit accuracy against exact ground truth
    abs_errs: list[float] = []
    pct_errs: list[float] = []
    within_tol = 0
    phase_correct = 0
    phase_total = 0

    for g in groups:
        g_true_w = sum(true_watts[m] for m in g.members)
        err = abs(g.watts_total - g_true_w)
        abs_errs.append(err)
        pct_errs.append(100.0 * err / max(g_true_w, 1.0))
        if err <= max(5.0, 0.15 * g_true_w):
            within_tol += 1
        if topology != "single" and not g.is_colinear_group and len(g.members) == 1:
            phase_total += 1
            if sorted(g.dominant_phases) == true_channels[g.members[0]]:
                phase_correct += 1

    observed_devs = n_devices - len(constant_devs)
    return {
        "n_devices": n_devices,
        "days": days,
        "topology": topology,
        "observed_pct": 100.0 * observed_devs / n_devices,
        "n_groups": len(groups),
        "within_tol_pct": (100.0 * within_tol / len(groups)) if groups else 0.0,
        "mae_w": float(np.mean(abs_errs)) if abs_errs else 0.0,
        "med_pct_err": float(np.median(pct_errs)) if pct_errs else 0.0,
        "p90_err_w": float(np.percentile(abs_errs, 90)) if abs_errs else 0.0,
        "phase_acc_pct": (100.0 * phase_correct / phase_total) if phase_total else 100.0,
        "transitions": res["transition_rows"],
        "fit_s": elapsed,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Hybrid household power disaggregation benchmark")
    p.add_argument("--sizes", default="40,80,150", help="Comma-separated device counts")
    p.add_argument("--days", default="1,3,7,14", help="Comma-separated day spans")
    p.add_argument("--topologies", default="single,2-phase,3-phase,per-circuit")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ampds2-csv", default=DEFAULT_AMPDS2_CSV)
    args = p.parse_args()

    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    day_list = [int(x) for x in args.days.split(",") if x.strip()]
    topos = [x.strip() for x in args.topologies.split(",") if x.strip()]

    print(
        f"{'Devs':>4s} {'Days':>4s} {'Topology':<12s} | {'Obs%':>5s} {'Grps':>4s} {'Trans':>5s} | "
        f"{'Acc(±15%/5W)':>12s} {'MAE':>6s} {'Med%':>5s} {'P90':>6s} {'PhAcc':>6s} | {'Time':>5s}"
    )
    print("-" * 92)
    for n_dev in sizes:
        for d in day_list:
            for topo in topos:
                r = simulate_household(n_dev, d, topo, seed=args.seed, ampds2_csv=args.ampds2_csv)
                print(
                    f"{r['n_devices']:4d} {r['days']:4d} {r['topology']:<12s} | "
                    f"{r['observed_pct']:4.0f}% {r['n_groups']:4d} {r['transitions']:5d} | "
                    f"{r['within_tol_pct']:11.1f}% {r['mae_w']:5.1f}W {r['med_pct_err']:4.1f}% "
                    f"{r['p90_err_w']:5.1f}W {r['phase_acc_pct']:5.1f}% | {r['fit_s']:4.2f}s"
                )
        print("-" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Single terminal CLI entry point for fitting, room inference, and HA sync.

Thin wrapper around `PowerEstimator(RestHAInterface(...), JsonFileModelStore(...))`.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from .audit import format_energy_audit_report
from .backends import (
    FitConfig,
    JsonFileModelStore,
    PowerEstimator,
    RestHAInterface,
)
from .ha_integration import (
    DEFAULT_HA_URL,
    HomeAssistantClient,
    format_feature_load_line,
    generate_room_yaml,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fit non-negative per-phase load model from HA history")
    p.add_argument("--url", default=os.environ.get("HA_URL", DEFAULT_HA_URL))
    p.add_argument("--token", default=os.environ.get("HA_TOKEN", ""))
    p.add_argument("--insecure", action="store_true")
    p.add_argument(
        "--total-sensor",
        default="auto",
        help="Whole-house total/alignment power sensor entity_id, or 'auto' to detect topology automatically (default: auto)",
    )
    p.add_argument(
        "--phase-sensors",
        default="auto",
        help="Comma-separated phase or circuit power sensor entity_ids, 'auto' to detect (single/2-phase/3-phase/per-circuit), or 'none' for single-meter mode",
    )
    p.add_argument(
        "--metered-sensors",
        default="auto",
        help="Comma-separated continuous power sensors (W) to include as known metered loads, 'auto' to discover, or 'none' to disable",
    )
    p.add_argument("--hours", type=float, default=240.0, help="Look-back hours of raw recorder history (default: 240h = 10 days)")
    p.add_argument("--guard-seconds", type=float, default=4.0, help="Drop meter readings within N seconds after any device state change")
    p.add_argument("--blackout-seconds", type=float, default=600.0, help="Auto-exclude N seconds after any detected momentary high-power trigger (e.g. coffee machine)")
    p.add_argument("--no-auto-blackout", action="store_true", help="Disable automatic detection of momentary high-power triggers")
    p.add_argument("--mode", choices=("group", "individual"), default="group", help="Merge colinear devices into groups (default) or fit individually")
    p.add_argument("--regression", choices=("delta", "level"), default=None, help="Fit on transition step changes ΔP (default when fitting, prevents baseline leakage) or raw power levels. Omit with --apply-ha to sync from existing --output JSON without re-fitting.")
    p.add_argument("--min-metered-std", type=float, default=5.0, help="Skip metered sensors with std below this (W) as per-phase regression features")
    p.add_argument("--min-multiphase-watts", type=float, default=500.0, help="Minimum total wattage for a single (non-group) device to be allowed across multiple phases")
    p.add_argument("--colinearity", type=float, default=0.95, help="Correlation threshold for merging colinear devices in group mode")
    p.add_argument("--ridge", type=float, default=0.01, help="L2 regularization on non-baseline weights")
    p.add_argument(
        "--half-life-hours",
        type=float,
        default=0.0,
        help="Exponential recency decay half-life in hours (0 = equal weight; e.g. 24 = 24h-old data gets half weight)",
    )
    p.add_argument(
        "--dimmer-upper-sigma",
        type=float,
        default=1.0,
        help="For dimmable lights without recorded brightness history, estimate 100%% wattage from observations above mean + N*std (default: 1.0; 0 disables)",
    )
    p.add_argument(
        "--dimmer-gamma",
        type=float,
        default=1.0,
        help="Power curve exponent (brightness/255)^gamma for live dimmer inference in generated HA templates (default: 1.0 = linear)",
    )
    p.add_argument("--test-fraction", type=float, default=0.2, help="Chronological hold-out fraction for evaluation")
    p.add_argument("--areas", default="", help="Optional comma-separated areas filter")
    p.add_argument("--domains", default="light,switch,humidifier,fan,climate,media_player")
    p.add_argument("--output", default="nnls_model.json")
    p.add_argument("--yaml-output", default="room_power_estimates_nnls.yaml")
    p.add_argument(
        "--apply-ha",
        action="store_true",
        help="Create/update the room, baseline, total, and unaccounted Template sensor helpers directly in Home Assistant. Omit --regression to sync from existing --output JSON without re-fitting.",
    )
    p.add_argument(
        "--remove-ha",
        action="store_true",
        help="Delete all Wattology Template sensor helpers previously created by --apply-ha from Home Assistant (leaves unrelated helpers untouched).",
    )
    p.add_argument(
        "--show-rooms",
        action="store_true",
        help="Print current estimated power per room from existing --output JSON and live HA states (no re-fitting)",
    )
    p.add_argument(
        "--use-ai-task",
        action="store_true",
        help="Query an existing Home Assistant ai_task.* entity (if configured) for wattage priors; always falls back to local heuristics",
    )
    p.add_argument("--ai-task-entity", default="", help="Explicit HA ai_task.* entity_id to use with --use-ai-task")
    p.add_argument(
        "--suggest-toggles",
        action="store_true",
        help="Read existing --output JSON and print ranked active-learning toggles to break colinearity (no HA token needed)",
    )
    p.add_argument(
        "--audit",
        action="store_true",
        help="Run a deterministic energy audit (kWh/mo, cost, overnight/daytime waste) from the saved --output model and HA history",
    )
    p.add_argument(
        "--ai-audit",
        action="store_true",
        help="Run --audit and send the compact audit summary to HA's ai_task.* entity for tailored energy-saving recommendations and automation YAML",
    )
    p.add_argument(
        "--kwh-rate",
        type=float,
        default=None,
        help="Override electricity price per kWh in local currency (default: auto-estimated from HA /api/config location)",
    )
    p.add_argument(
        "--audit-output",
        default="",
        help="Optional path to save the structured energy audit JSON",
    )
    p.add_argument(
        "--record-bundle",
        default="",
        help="Record all HA states/registries/history read during fit into a replay bundle (.json or .json.gz)",
    )
    p.add_argument(
        "--anonymize",
        action="store_true",
        help="Anonymize all entity IDs, device IDs, friendly names, and room names when writing --record-bundle",
    )
    p.add_argument(
        "--replay-bundle",
        default="",
        help="Replay a saved .json / .json.gz bundle completely offline (no HA URL/token required)",
    )
    return p


def _print_live_rooms(live_rooms: dict[str, Any]) -> None:
    print("=== Current Estimated Room Power ===")
    for area, w in live_rooms["rooms"].items():
        print(f"  {w:6.1f} W  {area}")
    print(f"  {live_rooms['baseline_w']:6.1f} W  Baseline")
    if live_rooms["actual_total_w"] is not None:
        print(
            f"  Total estimated: {live_rooms['estimated_total_w']:.1f} W  |  "
            f"Actual meter: {live_rooms['actual_total_w']:.1f} W  |  "
            f"Unaccounted: {live_rooms['unaccounted_w']:+.1f} W"
        )
    else:
        print(f"  Total estimated: {live_rooms['estimated_total_w']:.1f} W")


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    store = JsonFileModelStore(args.output)

    if args.suggest_toggles:
        model = store.load()
        if model is None:
            print(f"Error: model file not found: {args.output}", file=sys.stderr)
            return 2
        # No HA connection required for offline toggle ranking
        from .model import suggest_active_learning_toggles

        suggestions = suggest_active_learning_toggles(model)
        if not suggestions:
            print("No high-value colinear or low-activation toggles found.")
            return 0
        print("=== Suggested Active-Learning Toggles (ranked) ===")
        for i, s in enumerate(suggestions, 1):
            print(f"  {i:2d}. [P{s['priority']}] ({s['area']}) {s['entity_id']} — {s['reason']}")
        print("\nTip: toggle each listed device on/off independently for ~35 seconds, then re-run Wattology to separate colinear groups.")
        return 0

    if args.replay_bundle:
        from .replay import ReplayHAInterface

        replay_ha = ReplayHAInterface.from_file(args.replay_bundle)
        estimator = PowerEstimator(ha=replay_ha, store=store, log_cb=lambda msg: print(msg, flush=True))
        cfg = replay_ha.get_fit_config()
        cfg.fresh_start = True
        model = estimator.fit(cfg, now=replay_ha.get_now())
        Path(args.yaml_output).write_text(generate_room_yaml(model), encoding="utf-8")
        print(
            f"Replayed {args.replay_bundle}: topology={model['meter_topology']['topology']}, "
            f"features={len(model['features'])}, baseline={model['baseline_total']:.0f} W"
        )
        return 0

    if not args.token:
        print("Error: set HA_TOKEN environment variable or pass --token.", file=sys.stderr)
        return 2

    client = HomeAssistantClient(args.url, args.token, verify_ssl=not args.insecure)
    raw_ha = RestHAInterface(client)
    recorder_ha = None
    if args.record_bundle:
        from .replay import RecordingHAInterface

        recorder_ha = RecordingHAInterface(raw_ha)
        ha: Any = recorder_ha
    else:
        ha = raw_ha
    estimator = PowerEstimator(ha=ha, store=store, log_cb=lambda msg: print(msg, flush=True))

    if args.show_rooms:
        live_rooms = estimator.estimate_current_rooms()
        _print_live_rooms(live_rooms)
        return 0

    if (args.audit or args.ai_audit) and args.regression is None:
        audit = estimator.run_audit(
            hours=args.hours,
            kwh_rate=args.kwh_rate,
            use_ai=args.ai_audit,
            ai_task_entity=args.ai_task_entity,
            progress_cb=lambda idx, tot, attrs: print(
                f"  Fetching audit history chunk {idx}/{tot}...",
                flush=True,
            ),
        )
        print()
        print(format_energy_audit_report(audit))
        if audit.get("ai_advice"):
            print("\n=== AI Energy-Saving Recommendations ===")
            print(audit["ai_advice"])
        if args.audit_output:
            import json as _json

            Path(args.audit_output).write_text(_json.dumps(audit, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved audit JSON to {args.audit_output}")
        return 0

    if args.remove_ha:
        rem_res = estimator.remove_sensors()
        print(
            f"Removed {len(rem_res['removed'])} Wattology Template helper(s) from Home Assistant"
            + (f": {', '.join(rem_res['removed'])}" if rem_res["removed"] else ".")
        )
        return 0

    if args.apply_ha and args.regression is None:
        sync_res = estimator.sync_sensors()
        print(
            f"Synced Template helpers from {args.output} to Home Assistant: "
            f"{len(sync_res['created'])} created, {len(sync_res['updated'])} updated."
        )
        return 0

    cfg = FitConfig(
        total_sensor=args.total_sensor,
        phase_sensors=args.phase_sensors,
        metered_sensors=args.metered_sensors,
        hours=args.hours,
        guard_seconds=args.guard_seconds,
        blackout_seconds=args.blackout_seconds,
        no_auto_blackout=args.no_auto_blackout,
        mode=args.mode,
        regression=args.regression or "delta",
        min_metered_std=args.min_metered_std,
        min_multiphase_watts=args.min_multiphase_watts,
        colinearity=args.colinearity,
        ridge=args.ridge,
        half_life_hours=args.half_life_hours,
        dimmer_upper_sigma=args.dimmer_upper_sigma,
        dimmer_gamma=args.dimmer_gamma,
        test_fraction=args.test_fraction,
        areas=args.areas,
        domains=args.domains,
        use_ai_task=args.use_ai_task,
        ai_task_entity=args.ai_task_entity,
    )
    try:
        model = estimator.fit(
            cfg,
            progress_cb=lambda idx, tot, attrs: print(
                f"  Fetching history chunk {idx}/{tot}{' (lights w/ brightness)' if attrs else ''}...",
                flush=True,
            ),
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if recorder_ha is not None and args.record_bundle:
        from .replay import anonymize_recording, save_replay_bundle

        bundle = recorder_ha.to_bundle(fit_config=cfg)
        if args.anonymize:
            bundle = anonymize_recording(bundle)
        out_p = save_replay_bundle(bundle, args.record_bundle)
        print(
            f"Saved {'anonymized ' if args.anonymize else ''}replay bundle to {out_p} "
            f"({out_p.stat().st_size / 1024:.1f} KB)"
        )

    Path(args.yaml_output).write_text(generate_room_yaml(model), encoding="utf-8")

    fit = model["fit"]
    print("\n=== Known Metered Consumers ===")
    for mc in model["metered_consumers"]:
        ph = ",".join(mc["dominant_phases"]) or ("low-var" if not mc["included_in_phase_fit"] else "-")
        print(
            f"  {mc['mean_w']:6.1f} W avg (max {mc['max_w']:6.1f} W)  [{ph:>7}]  "
            f"({mc['area']}) {mc['entity_id']}"
        )

    print("\n=== Top Estimated Loads ===")
    for g in model["features"][:20]:
        if g["watts_total"] < 1.0:
            continue
        print(format_feature_load_line(g))
    print(f"  {fit['baseline_total']:6.1f} W  [{'-':>5}]  [{'base':<6}]  (House) Baseline")

    live_rooms = estimator.estimate_current_rooms(model=model)
    print()
    _print_live_rooms(live_rooms)

    print(
        f"\nTotal (sum of phases) train: {fit['total_metrics_sum_of_phases']['train']}  "
        f"test: {fit['total_metrics_sum_of_phases']['test']}"
    )
    print(f"\nSaved {args.output} and {args.yaml_output}")
    if args.apply_ha:
        sync_res = estimator.sync_sensors(model=model)
        print(
            f"Synced Template helpers to Home Assistant: "
            f"{len(sync_res['created'])} created, {len(sync_res['updated'])} updated."
        )
    return 0

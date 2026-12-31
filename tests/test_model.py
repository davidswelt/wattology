#!/usr/bin/env python3
"""Unit tests for wattology.model."""

from __future__ import annotations

import datetime as dt
import unittest
import numpy as np

import wattology as pnf


class TestPowerModel(unittest.TestCase):
    def test_event_dataset_excludes_transients_and_scales_brightness(self) -> None:
        hist = {
            "sensor.tot": [
                {"state": "100", "last_updated": "2026-12-18T12:00:00+00:00"},
                {"state": "120", "last_updated": "2026-12-18T12:00:15+00:00"},  # +5s after toggle -> dropped
                {"state": "150", "last_updated": "2026-12-18T12:00:25+00:00"},  # +15s after toggle -> kept
            ],
            "sensor.a": [
                {"state": "40", "last_updated": "2026-12-18T12:00:00+00:00"},
                {"state": "60", "last_updated": "2026-12-18T12:00:15+00:00"},
                {"state": "90", "last_updated": "2026-12-18T12:00:25+00:00"},
            ],
            "sensor.b": [
                {"state": "60", "last_updated": "2026-12-18T12:00:00+00:00"},
            ],
            "light.dim": [
                {"state": "off", "last_updated": "2026-12-18T11:59:00+00:00"},
                {"state": "on", "attributes": {"brightness": 127.5}, "last_updated": "2026-12-18T12:00:10+00:00"},
            ],
        }
        t, X, y_ph, y_tot, stats, m_pow = pnf.build_event_dataset(
            hist, ["light.dim"], "sensor.tot", ["sensor.a", "sensor.b"], guard_seconds=10.0
        )
        self.assertEqual(m_pow, {})
        self.assertEqual(stats["raw_meter_events"], 3)
        self.assertEqual(stats["dropped_transient"], 1)
        self.assertEqual(stats["kept_rows"], 2)
        self.assertAlmostEqual(X[0, 0], 0.0)
        self.assertAlmostEqual(X[1, 0], 0.5, places=3)
        self.assertEqual(list(y_tot), [100.0, 150.0])
        self.assertEqual(list(y_ph["sensor.a"]), [40.0, 90.0])

    def test_build_features_clusters_colinear_and_drops_constant(self) -> None:
        rng = np.random.default_rng(0)
        a = rng.integers(0, 2, size=100).astype(float)
        b = a.copy()  # perfectly colinear with a
        c = rng.integers(0, 2, size=100).astype(float)
        d = np.zeros(100)  # constant -> unobserved
        X = np.column_stack([a, b, c, d])
        area_map = {"light.a": "Gym", "light.b": "Gym", "light.c": "Kitchen", "light.d": "Bedroom"}
        Xf, groups, unobserved = pnf.build_features(
            X, ["light.a", "light.b", "light.c", "light.d"], area_map, mode="group", colinearity_threshold=0.95
        )
        self.assertEqual(unobserved, ["light.d"])
        self.assertEqual(Xf.shape[1], 2)
        grp_sizes = sorted(len(g.members) for g in groups)
        self.assertEqual(grp_sizes, [1, 2])
        colin = [g for g in groups if g.is_colinear_group][0]
        self.assertEqual(colin.members, ["light.a", "light.b"])
        self.assertEqual(colin.area, "Gym")

    def test_fit_nnls_recovers_3phase_weights(self) -> None:
        rng = np.random.default_rng(7)
        n = 500
        X = np.column_stack([
            rng.integers(0, 2, size=n),  # dev0: 45W on B
            rng.uniform(0, 1, size=n),   # dev1: 60W on A
            rng.integers(0, 2, size=n),  # dev2: 30W on B, 30W on C
        ])
        y_a = 100.0 + 60.0 * X[:, 1] + rng.normal(0, 0.5, n)
        y_b = 200.0 + 45.0 * X[:, 0] + 300.0 * X[:, 2] + rng.normal(0, 0.5, n)
        y_c = 150.0 + 300.0 * X[:, 2] + rng.normal(0, 0.5, n)
        y_tot = y_a + y_b + y_c

        groups = [
            pnf.FeatureGroup("light.dev0", ["light.dev0"], "Gym"),
            pnf.FeatureGroup("light.dev1", ["light.dev1"], "Kitchen"),
            pnf.FeatureGroup("switch.dev2", ["switch.dev2"], "Bedroom"),
        ]
        fit = pnf.fit_nnls_model(
            X, groups, {"a": y_a, "b": y_b, "c": y_c}, y_tot, ["a", "b", "c"], ridge=0.01
        )
        self.assertAlmostEqual(groups[0].watts_total, 45.0, delta=1.5)
        self.assertEqual(groups[0].dominant_phases, ["B"])
        self.assertAlmostEqual(groups[1].watts_total, 60.0, delta=1.5)
        self.assertEqual(groups[1].dominant_phases, ["A"])
        self.assertAlmostEqual(groups[2].watts_total, 600.0, delta=2.0)
        self.assertEqual(groups[2].dominant_phases, ["B", "C"])
        self.assertGreater(fit["total_metrics_sum_of_phases"]["test"]["r2"], 0.99)

    def test_fit_nnls_separates_two_phase_metered_oven(self) -> None:
        rng = np.random.default_rng(11)
        n = 400
        # 1 binary light (40W on B) + 1 metered 2-phase oven (0..2000W split 50/50 on B & C)
        X = rng.integers(0, 2, size=(n, 1)).astype(float)
        oven = rng.choice([0.0, 800.0, 1600.0, 2000.0], size=n)
        y_a = 100.0 + rng.normal(0, 0.5, n)
        y_b = 150.0 + 40.0 * X[:, 0] + 0.5 * oven + rng.normal(0, 0.5, n)
        y_c = 120.0 + 0.5 * oven + rng.normal(0, 0.5, n)
        y_tot = y_a + y_b + y_c

        groups = [pnf.FeatureGroup("light.kitchen", ["light.kitchen"], "Kitchen")]
        fit = pnf.fit_nnls_model(
            X, groups, {"a": y_a, "b": y_b, "c": y_c}, y_tot, ["a", "b", "c"],
            ridge=0.01, metered_power={"sensor.oven": oven},
        )
        self.assertAlmostEqual(groups[0].watts_total, 40.0, delta=1.5)
        self.assertEqual(groups[0].dominant_phases, ["B"])
        splits = fit["metered_phase_splits"]["sensor.oven"]
        self.assertAlmostEqual(splits["a"], 0.0, delta=0.02)
        self.assertAlmostEqual(splits["b"], 0.5, delta=0.02)
        self.assertAlmostEqual(splits["c"], 0.5, delta=0.02)
        self.assertGreater(fit["total_metrics_sum_of_phases"]["test"]["r2"], 0.999)

    def test_delta_nnls_ignores_baseline_drift_and_clamps_metered(self) -> None:
        # Simulate a daytime timer light (30W on B only) with a slow +200W background wave
        # on BOTH Phase A and Phase B that correlates with daytime!
        n = 600
        t = np.arange(n, dtype=float) * 10.0  # every 10s
        grow = np.zeros(n)
        # Toggle grow_light cleanly several times
        for start, end in [(40, 120), (200, 300), (380, 480)]:
            grow[start:end] = 1.0
        bg_wave_a = 100.0 + 150.0 * np.sin(np.pi * t / (n * 10.0))
        bg_wave_b = 120.0 + 100.0 * np.sin(np.pi * t / (n * 10.0))
        y_a = bg_wave_a
        y_b = bg_wave_b + 30.0 * grow
        y_c = np.full(n, 150.0)
        y_tot = y_a + y_b + y_c

        # Include a flat standby plug (std ~ 0.3W) -> must be skipped
        standby_plug = 3.3 + 0.3 * np.sin(t / 50.0)

        groups = [pnf.FeatureGroup("switch.grow_light", ["switch.grow_light"], "Living Room")]
        fit = pnf.fit_nnls_model(
            grow.reshape(-1, 1), groups,
            {"a": y_a, "b": y_b, "c": y_c}, y_tot, ["a", "b", "c"],
            ridge=0.01, test_fraction=0.1,
            metered_power={"sensor.standby": standby_plug},
            min_metered_std=5.0,
            regression="delta",
            timestamps=t,
        )
        self.assertEqual(fit["regression"], "delta")
        self.assertIn("sensor.standby", fit["skipped_low_var_metered"])
        self.assertAlmostEqual(groups[0].watts_by_phase["a"], 0.0, delta=2.0)
        self.assertAlmostEqual(groups[0].watts_by_phase["b"], 30.0, delta=2.0)
        self.assertEqual(groups[0].dominant_phases, ["B"])

    def test_suggest_active_learning_toggles_prioritizes_cross_area(self) -> None:
        model = {
            "member_areas": {
                "light.cleaning_supply_cabinet": "Hallway",
                "light.kitchen_counter_1": "Kitchen",
                "light.shop_lights_1_cold": "Kitchen",
                "light.gym_a": "Gym",
                "light.gym_b": "Gym",
            },
            "features": [
                {
                    "name": "group:cleaning+kitchen",
                    "members": [
                        "light.cleaning_supply_cabinet",
                        "light.kitchen_counter_1",
                        "light.shop_lights_1_cold",
                    ],
                    "watts_total": 405.2,
                    "mean_activation": 0.038,
                },
                {
                    "name": "group:gym",
                    "members": ["light.gym_a", "light.gym_b"],
                    "watts_total": 160.0,
                    "mean_activation": 0.40,
                },
            ],
        }
        sug = pnf.suggest_active_learning_toggles(model)
        # First suggestion MUST be the minority-area member from the cross-area group!
        self.assertEqual(sug[0]["entity_id"], "light.cleaning_supply_cabinet")
        self.assertEqual(sug[0]["priority"], 1)
        self.assertEqual(sug[0]["area"], "Hallway")
        # Low-activation group also gets flagged as P2
        p2 = [s for s in sug if s["priority"] == 2]
        self.assertEqual(len(p2), 1)
        # Same-area gym group appears as P3
        p3 = [s for s in sug if s["priority"] == 3 and s["area"] == "Gym"]
        self.assertEqual(len(p3), 1)

    def test_build_features_delta_splits_after_single_independent_toggle(self) -> None:
        # Two lights are ON together for 500 level rows (level |r| > 0.99),
        # with just ONE independent toggle of light.cleaning at the end.
        n = 600
        t = np.arange(n, dtype=float) * 10.0
        kitchen = np.zeros(n)
        kitchen[100:500] = 1.0
        cleaning = kitchen.copy()
        cleaning[560:565] = 1.0  # single short active-learning toggle
        X = np.column_stack([kitchen, cleaning])
        area_map = {"light.kitchen": "Kitchen", "light.cleaning": "Hallway"}

        # On raw level rows they stay merged (correlation > 0.95)
        _, groups_lvl, _ = pnf.build_features(
            X, ["light.kitchen", "light.cleaning"], area_map,
            mode="group", colinearity_threshold=0.95, cluster_on="level",
        )
        self.assertEqual(len(groups_lvl), 1)

        # On transition matrix dX, the single independent toggle splits them!
        _, groups_dx, _ = pnf.build_features(
            X, ["light.kitchen", "light.cleaning"], area_map,
            mode="group", colinearity_threshold=0.95,
            timestamps=t, cluster_on="delta",
        )
        self.assertEqual(len(groups_dx), 2)

    def test_robust_huber_nnls_resists_outlier_spikes(self) -> None:
        rng = np.random.default_rng(3)
        n = 20
        dX = np.ones((n, 1))
        y = 40.0 + rng.normal(0, 1.0, size=n)
        # Two huge confounded appliance spikes during toggles
        y[0] += 500.0
        y[1] += 450.0
        w_l2 = pnf.solve_nnls(dX, y, ridge=0.0, has_intercept=False, robust=False)
        w_huber = pnf.solve_nnls(dX, y, ridge=0.0, has_intercept=False, robust=True)
        self.assertGreater(w_l2[0], 80.0)
        self.assertAlmostEqual(w_huber[0], 40.0, delta=6.0)

    def test_mixed_binary_dimmer_group_uses_max_not_mean(self) -> None:
        sw = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
        dim = sw * 0.20  # same fixture permanently fixed at 20% (never varies)
        X = np.column_stack([sw, dim])
        Xf, groups, _ = pnf.build_features(
            X, ["light.pendants", "light.pendants_dim"], {"light.pendants": "Kitchen", "light.pendants_dim": "Kitchen"},
            mode="group", colinearity_threshold=0.95,
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].brightness_members, [])
        np.testing.assert_allclose(Xf[:, 0], sw)

    def test_mixed_binary_and_varying_dimmer_group_preserves_brightness_and_yaml(self) -> None:
        # Companion binary switch (0/1) paired with two varying dimmers (dimmed to 0.2, 0.6, 1.0)
        sw = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
        dim1 = np.array([0.0, 0.0, 0.2, 0.6, 1.0, 0.4, 0.0, 0.0])  # last row: switch-only fallback
        dim2 = np.array([0.0, 0.0, 0.2, 0.8, 1.0, 0.4, 0.0, 0.0])
        X = np.column_stack([sw, dim1, dim2])
        eids = ["switch.living_relay", "light.dining_pendant", "light.chandelier"]
        areas = {e: "Living Room" for e in eids}
        Xf, groups, _ = pnf.build_features(
            X, eids, areas, mode="group", linked_groups=[eids],
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].brightness_members, ["light.chandelier", "light.dining_pendant"])
        # Brightness preserved on rows 2..5 (mean of dim1 & dim2), fallback to switch (1.0) on row 7
        np.testing.assert_allclose(Xf[:, 0], [0.0, 0.0, 0.2, 0.7, 1.0, 0.4, 0.0, 1.0])

        # Generated YAML preserves dimmer average and binary fallback (not max-clamping to 1.0)
        model = {
            "total_sensor": "sensor.tot",
            "baseline_total": 100.0,
            "baseline_by_phase": {"a": 100.0},
            "features": [{
                "name": groups[0].name,
                "members": groups[0].members,
                "brightness_members": groups[0].brightness_members,
                "area": "Living Room",
                "watts_total": 250.0,
            }],
        }
        yml = pnf.generate_room_yaml(model)
        self.assertIn("{% set g0 =", yml)
        self.assertIn("light.chandelier", yml)
        self.assertIn("light.dining_pendant", yml)
        self.assertIn("g0 if g0 > 0 else ([", yml)
        self.assertIn("switch.living_relay", yml)

    def test_detect_momentary_power_triggers_and_blackout(self) -> None:
        base_ts = 1766000000.0
        import datetime as dt
        def iso(offset_s: float) -> str:
            return dt.datetime.fromtimestamp(base_ts + offset_s, tz=dt.timezone.utc).isoformat()

        # Quiet 400W house, then +1100W coffee heater after coffee trigger pulse at t=60s
        meter_rows = []
        for s in range(0, 240, 10):
            p = 1500.0 if 70 <= s <= 180 else 400.0
            meter_rows.append({"state": str(p), "last_updated": iso(s)})

        hist = {
            "sensor.tot": meter_rows,
            # Real momentary high-power trigger (2s pulse, +1100W jump)
            "light.coffee_trigger": [
                {"state": "off", "last_updated": iso(0)},
                {"state": "on", "last_updated": iso(60)},
                {"state": "off", "last_updated": iso(62)},
            ],
            # Harmless pulse (2s pulse, no power jump)
            "light.harmless_pulse": [
                {"state": "off", "last_updated": iso(0)},
                {"state": "on", "last_updated": iso(20)},
                {"state": "off", "last_updated": iso(22)},
            ],
            # Normal long-running light (not momentary)
            "light.normal_light": [
                {"state": "off", "last_updated": iso(0)},
                {"state": "on", "last_updated": iso(50)},
                {"state": "off", "last_updated": iso(200)},
            ],
        }
        detected, windows = pnf.detect_momentary_power_triggers(
            hist,
            ["light.coffee_trigger", "light.harmless_pulse", "light.normal_light"],
            "sensor.tot",
            blackout_seconds=120.0,
        )
        self.assertEqual([d["entity_id"] for d in detected], ["light.coffee_trigger"])
        self.assertGreaterEqual(detected[0]["median_power_jump_w"], 1000.0)
        self.assertEqual(len(windows), 1)

        _, _, _, _, stats, _ = pnf.build_event_dataset(
            hist, ["light.normal_light"], "sensor.tot", [],
            guard_seconds=0.0, blackout_windows=windows,
        )
        self.assertGreater(stats["dropped_blackout"], 0)

    def test_single_phase_sparsity_prunes_spillover_but_keeps_2phase(self) -> None:
        rng = np.random.default_rng(19)
        n = 300
        # dev0: single-phase light on A (30W) with deliberate spillover on B (8W) & C (7W)
        # dev1: balanced 240V 2-phase AC (400W on B, 380W on C -> 780W >= 500W)
        # dev2: small device (<500W) with balanced noise (20W on B, 17W on C) -> forced single-phase!
        X = np.column_stack([
            rng.integers(0, 2, size=n),
            rng.integers(0, 2, size=n),
            rng.integers(0, 2, size=n),
        ]).astype(float)
        y_a = 100.0 + 30.0 * X[:, 0]
        y_b = 100.0 + 8.0 * X[:, 0] + 400.0 * X[:, 1] + 20.0 * X[:, 2]
        y_c = 100.0 + 7.0 * X[:, 0] + 380.0 * X[:, 1] + 17.0 * X[:, 2]
        y_tot = y_a + y_b + y_c
        groups = [
            pnf.FeatureGroup("light.cleaning", ["light.cleaning"], "Hallway"),
            pnf.FeatureGroup("switch.ac_big", ["switch.ac_big"], "Living Room"),
            pnf.FeatureGroup("switch.small_load", ["switch.small_load"], "Gym"),
        ]
        pnf.fit_nnls_model(X, groups, {"a": y_a, "b": y_b, "c": y_c}, y_tot, ["a", "b", "c"], ridge=0.0)
        # Single-phase light pruned to A only (~30W)
        self.assertEqual(groups[0].dominant_phases, ["A"])
        self.assertAlmostEqual(groups[0].watts_total, 30.0, delta=0.5)
        self.assertEqual(groups[0].watts_by_phase["b"], 0.0)
        self.assertEqual(groups[0].watts_by_phase["c"], 0.0)
        # Large (>=500W) balanced 2-phase AC kept on both B and C
        self.assertEqual(groups[1].dominant_phases, ["B", "C"])
        self.assertAlmostEqual(groups[1].watts_total, 780.0, delta=2.0)
        # Small (<500W) single device snapped to its strongest phase B
        self.assertEqual(groups[2].dominant_phases, ["B"])
        self.assertAlmostEqual(groups[2].watts_total, 20.0, delta=0.5)
        self.assertEqual(groups[2].watts_by_phase["c"], 0.0)

    def test_local_priors_and_plausibility_flag(self) -> None:
        self.assertEqual(pnf.estimate_local_prior("light.hall_bulb")["prior_w"], 9.0)
        self.assertEqual(pnf.estimate_local_prior("light.gym_ikea_light")["prior_w"], 20.0)
        self.assertEqual(pnf.estimate_local_prior("switch.grow_light")["prior_w"], 45.0)
        self.assertEqual(pnf.estimate_local_prior("switch.guest_room_air_conditioner")["prior_w"], 900.0)
        self.assertEqual(pnf.estimate_local_prior("light.unknown_lamp")["prior_w"], 20.0)
        self.assertEqual(pnf.estimate_local_prior("light.hall_bulb")["source"], "local_heuristic")

        # Plausibility check flags a bulb estimated far above its prior upper bound
        model = {
            "member_areas": {"light.gym_ikea_light": "Gym"},
            "features": [{
                "name": "light.gym_ikea_light",
                "members": ["light.gym_ikea_light"],
                "watts_total": 106.0,
                "mean_activation": 0.25,
                "prior_w": 9.0,
                "prior_low_w": 4.0,
                "prior_high_w": 18.0,
            }],
        }
        sug = pnf.suggest_active_learning_toggles(model)
        self.assertEqual(len(sug), 1)
        self.assertEqual(sug[0]["entity_id"], "light.gym_ikea_light")
        self.assertIn("exceeds prior upper bound", sug[0]["reason"])

    def test_exponential_recency_weighting_favors_recent_data(self) -> None:
        # 14 days ago -> weight 0.25 with half_life=168h (7 days)
        ts = np.array([0.0, 168.0 * 3600.0, 336.0 * 3600.0])
        w = pnf.compute_recency_weights(ts, half_life_hours=168.0)
        assert w is not None
        np.testing.assert_allclose(w, [0.25, 0.5, 1.0])
        self.assertIsNone(pnf.compute_recency_weights(ts, half_life_hours=0.0))

        # Bulb swapped from 60W (old, 7 days ago) to 10W (recent, today)
        dX = np.ones((20, 1))
        y = np.concatenate([np.full(10, 60.0), np.full(10, 10.0)])
        old_t = np.linspace(0.0, 3600.0, 10)
        new_t = np.linspace(7 * 24 * 3600.0, 7 * 24 * 3600.0 + 3600.0, 10)
        sw = pnf.compute_recency_weights(np.concatenate([old_t, new_t]), half_life_hours=24.0)
        w_uniform = pnf.solve_nnls(dX, y, ridge=0.0, has_intercept=False)
        w_recent = pnf.solve_nnls(dX, y, ridge=0.0, has_intercept=False, sample_weights=sw)
        self.assertAlmostEqual(w_uniform[0], 35.0, delta=0.5)
        self.assertAlmostEqual(w_recent[0], 10.0, delta=1.0)

    def test_short_15s_toggles_do_not_bleed_across_transitions(self) -> None:
        # Simulate an 8s meter with 3 short 16s ON/OFF toggles of a 145W light on Phase C
        t = np.arange(0, 240, 8, dtype=float)
        x = np.zeros_like(t)
        for s_on, s_off in [(40, 56), (104, 120), (168, 184)]:
            x[(t >= s_on) & (t < s_off)] = 1.0
        y_a = np.full_like(t, 100.0)
        y_b = np.full_like(t, 120.0)
        y_c = 500.0 + 145.0 * x
        y_tot = y_a + y_b + y_c

        dX, dph, dtot, _ = pnf.build_transition_dataset(
            t, x.reshape(-1, 1), {"a": y_a, "b": y_b, "c": y_c}, y_tot, {}, ["a", "b", "c"],
            look_window_s=45.0,
        )
        # Every single ON (+1) and OFF (-1) transition must recover the full ±145W step!
        self.assertEqual(len(dtot), 6)
        for i in range(len(dtot)):
            expected = 145.0 * dX[i, 0]
            self.assertAlmostEqual(dph["c"][i], expected, delta=0.1)
            self.assertAlmostEqual(dph["a"][i], 0.0, delta=0.1)

    def test_final_refit_uses_solo_transition_in_validation_fold(self) -> None:
        # 100 samples (8s each); test_fraction=0.2 holds out block 3 (indices 60..79).
        # Dev0 (145W on C) and Dev1 (0W) toggle together in train, while the ONLY solo
        # toggle of Dev1 sits at index 65..70 (inside the held-out block)!
        n = 100
        t = np.arange(n, dtype=float) * 8.0
        dev0 = np.zeros(n)
        dev1 = np.zeros(n)
        for s_on, s_off in [(10, 20), (30, 40), (85, 92)]:
            dev0[s_on:s_off] = 1.0
            dev1[s_on:s_off] = 1.0
        dev1[65:70] = 1.0  # solo toggle inside test_mask!
        X = np.column_stack([dev0, dev1])
        y_c = 500.0 + 145.0 * dev0
        y_a = np.full(n, 100.0)
        y_b = np.full(n, 100.0)
        y_tot = y_a + y_b + y_c

        groups = [
            pnf.FeatureGroup("light.shop", ["light.shop"], "Kitchen"),
            pnf.FeatureGroup("light.counter", ["light.counter"], "Kitchen"),
        ]
        pnf.fit_nnls_model(
            X, groups, {"a": y_a, "b": y_b, "c": y_c}, y_tot, ["a", "b", "c"],
            ridge=0.01, test_fraction=0.2, regression="delta", timestamps=t,
        )
        # Final 100% refit must assign ~145W to light.shop and ~0W to light.counter
        self.assertAlmostEqual(groups[0].watts_total, 145.0, delta=2.0)
        self.assertAlmostEqual(groups[1].watts_total, 0.0, delta=2.0)

    def test_make_block_split_and_transition_dataset_endpoints_and_empty_returns(self) -> None:
        # Block split preserves exact 60..79 for n=100, tf=0.2 and honors tf=0.5, embargo, and bounds
        tr20, te20 = pnf.make_block_split(100, test_fraction=0.2)
        self.assertEqual(list(np.where(te20)[0]), list(range(60, 80)))
        tr50, te50 = pnf.make_block_split(100, test_fraction=0.5)
        self.assertEqual(int(np.sum(te50)), 50)
        self.assertEqual(int(np.sum(tr50)), 50)
        t = np.arange(100, dtype=float) * 10.0
        tr_emb, te_emb = pnf.make_block_split(100, test_fraction=0.2, timestamps=t, embargo_seconds=30.0)
        self.assertEqual(int(np.sum(te_emb)), 20)
        self.assertEqual(int(np.sum(tr_emb)), 74)  # 3 rows dropped on each side
        # Seeded splits are reproducible per seed and move the contiguous block across seeds
        tr_s1, te_s1 = pnf.make_block_split(100, test_fraction=0.2, seed=7)
        tr_s1b, te_s1b = pnf.make_block_split(100, test_fraction=0.2, seed=7)
        np.testing.assert_array_equal(te_s1, te_s1b)
        np.testing.assert_array_equal(tr_s1, tr_s1b)
        self.assertEqual(int(np.sum(te_s1)), 20)
        blocks = {tuple(np.where(pnf.make_block_split(100, test_fraction=0.2, seed=s)[1])[0]) for s in range(10)}
        self.assertGreater(len(blocks), 3)
        with self.assertRaises(ValueError):
            pnf.make_block_split(100, test_fraction=1.0)

        # K-fold blocked splits partition 0..n-1 exactly once with embargo enforcement
        folds = pnf.make_kfold_block_splits(100, n_folds=5, timestamps=t, embargo_seconds=20.0)
        self.assertEqual(len(folds), 5)
        covered = np.zeros(100, dtype=int)
        for f_idx, (tr_f, te_f) in enumerate(folds):
            self.assertEqual(int(np.sum(te_f)), 20)
            self.assertFalse(np.any(tr_f & te_f))
            covered += te_f.astype(int)
            # Interior folds drop 2 rows on each side (76 train), edge folds drop 2 rows on one side (78 train)
            expected_tr = 78 if f_idx in (0, 4) else 76
            self.assertEqual(int(np.sum(tr_f)), expected_tr)
        np.testing.assert_array_equal(covered, np.ones(100, dtype=int))
        with self.assertRaises(ValueError):
            pnf.make_kfold_block_splits(100, n_folds=1)
        with self.assertRaises(ValueError):
            pnf.make_kfold_block_splits(8, n_folds=5)

        # build_transition_dataset early returns always respect return_timestamps & return_endpoints
        res5 = pnf.build_transition_dataset(
            np.arange(10, dtype=float), np.zeros((10, 0)), {"a": np.zeros(10)},
            np.zeros(10), {}, ["a"], return_timestamps=True,
        )
        self.assertEqual(len(res5), 5)
        res7 = pnf.build_transition_dataset(
            np.arange(2, dtype=float), np.zeros((2, 2)), {"a": np.zeros(2)},
            np.zeros(2), {}, ["a"], return_timestamps=True, return_endpoints=True,
        )
        self.assertEqual(len(res7), 7)
        self.assertEqual(res7[5].shape, (0, 2))
        self.assertEqual(res7[6].shape, (0, 2))

        # Non-empty transition endpoints satisfy X_post - X_pre == dX
        x = np.zeros((60, 2))
        x[20:40, 0] = 1.0
        x[30:50, 1] = 1.0
        dX, _, _, _, dt_arr, X_pre, X_post = pnf.build_transition_dataset(
            np.arange(60, dtype=float) * 10.0, x, {"a": np.zeros(60)},
            np.zeros(60), {}, ["a"], return_timestamps=True, return_endpoints=True,
        )
        self.assertGreater(len(dt_arr), 0)
        np.testing.assert_allclose(X_post - X_pre, dX)

    def test_summarize_history_span_and_warning(self) -> None:
        t0 = 1766000000.0
        # Full 96h of 100h requested -> not truncated
        ts_full = np.array([t0, t0 + 96.0 * 3600.0])
        span_full = pnf.summarize_history_span(ts_full, requested_hours=100.0)
        self.assertFalse(span_full["truncated"])
        self.assertAlmostEqual(span_full["actual_hours"], 96.0, places=2)
        self.assertIsNone(pnf.format_history_span_warning(span_full))

        # Only 54h available when 400h requested -> truncated warning emitted
        ts_short = np.array([t0, t0 + 54.0 * 3600.0])
        span_short = pnf.summarize_history_span(ts_short, requested_hours=400.0)
        self.assertTrue(span_short["truncated"])
        self.assertAlmostEqual(span_short["actual_hours"], 54.0, places=2)
        warn = pnf.format_history_span_warning(span_short)
        assert warn is not None
        self.assertIn("54.0h", warn)
        self.assertIn("400.0h", warn)
        self.assertIn("purge_keep_days", warn)

        # Empty timestamps
        span_empty = pnf.summarize_history_span(np.zeros(0), requested_hours=24.0)
        self.assertTrue(span_empty["truncated"])
        self.assertEqual(span_empty["actual_hours"], 0.0)
        self.assertIsNone(span_empty["start_utc"])

    def test_upper_tail_100w_recovers_full_brightness_and_rejects_spikes_and_noise(self) -> None:
        # Direct unit check: rejects giant microwave spike while recovering 100% wattage
        r_with_spike = np.array([60.0, 80.0, 120.0, 195.0, 200.0, 202.0, 198.0, 100.0, 150.0, 1400.0])
        est_spike, info_spike = pnf.estimate_upper_tail_100w(r_with_spike, w_init=150.0, bg_noise_sigma=6.0)
        self.assertAlmostEqual(est_spike, 200.0, delta=6.0)
        self.assertEqual(info_spike["trimmed"], 1)

        # Direct unit check: noise gate protects constant-brightness dimmable light on noisy phase
        rng = np.random.default_rng(12)
        r_const_noisy = 40.0 + rng.normal(0.0, 12.0, size=25)
        est_const, info_const = pnf.estimate_upper_tail_100w(r_const_noisy, w_init=40.0, bg_noise_sigma=12.0)
        self.assertEqual(est_const, 40.0)
        self.assertEqual(info_const["reason"], "within_noise")

        # End-to-end delta-mode fit:
        # - light.chandelier (unrecorded dimmer, 400W at 100% on Phase C): toggles at varying
        #   dim levels [30%, 40%, 60%, 100%, 100%, 50%, 100%, 35%], while history only has 0/1.
        # - light.const_dim (unrecorded dimmer, always 40W on Phase B, never dimmed).
        # - light.hall (binary onoff, 80W on Phase A).
        n = 1200
        t = np.arange(n, dtype=float) * 8.0
        chan_bin = np.zeros(n)
        chan_true_w = np.zeros(n)
        dim_levels = [0.30, 0.40, 0.60, 1.0, 1.0, 0.50, 1.0, 0.35]
        for idx, frac in enumerate(dim_levels):
            s = 30 + idx * 140
            chan_bin[s : s + 50] = 1.0
            chan_true_w[s : s + 50] = 400.0 * frac

        const_dim = np.zeros(n)
        for s in range(95, 1120, 140):
            const_dim[s : s + 30] = 1.0

        hall = np.zeros(n)
        for s in range(125, 1150, 140):
            hall[s : s + 25] = 1.0

        noise_a = rng.normal(0.0, 2.0, size=n)
        noise_b = rng.normal(0.0, 2.0, size=n)
        noise_c = rng.normal(0.0, 2.0, size=n)
        y_a = 100.0 + 80.0 * hall + noise_a
        y_b = 120.0 + 40.0 * const_dim + noise_b
        y_c = 150.0 + chan_true_w + noise_c
        y_tot = y_a + y_b + y_c

        X_bin = np.column_stack([chan_bin, const_dim, hall])
        eids = ["light.chandelier", "light.const_dim", "light.hall"]
        areas = {"light.chandelier": "Living Room", "light.const_dim": "Gym", "light.hall": "Hallway"}
        Xf, groups, _ = pnf.build_features(
            X_bin, eids, areas, mode="group", timestamps=t, cluster_on="delta",
            dimmable_ids={"light.chandelier", "light.const_dim"},
        )
        pnf.fit_nnls_model(
            Xf, groups, {"a": y_a, "b": y_b, "c": y_c}, y_tot, ["a", "b", "c"],
            ridge=0.01, regression="delta", timestamps=t, dimmer_upper_sigma=1.0,
        )
        g_by_name = {g.name: g for g in groups}
        # Chandelier recovers ~400W (100% brightness), with lower observed average recorded
        self.assertAlmostEqual(g_by_name["light.chandelier"].watts_total, 400.0, delta=15.0)
        self.assertEqual(g_by_name["light.chandelier"].dominant_phases, ["C"])
        self.assertEqual(g_by_name["light.chandelier"].watts_by_phase["a"], 0.0)
        self.assertEqual(g_by_name["light.chandelier"].watts_by_phase["b"], 0.0)
        self.assertIsNotNone(g_by_name["light.chandelier"].watts_avg_observed)
        assert g_by_name["light.chandelier"].watts_avg_observed is not None
        self.assertLess(g_by_name["light.chandelier"].watts_avg_observed, 340.0)
        # Constant-brightness dimmable light stays ~40W (not inflated)
        self.assertAlmostEqual(g_by_name["light.const_dim"].watts_total, 40.0, delta=3.0)
        self.assertIsNone(g_by_name["light.const_dim"].watts_avg_observed)
        # Non-dimmable binary light stays ~80W
        self.assertAlmostEqual(g_by_name["light.hall"].watts_total, 80.0, delta=3.0)

        # Level mode also recovers ~400W for the dimmed chandelier
        _, groups_lvl, _ = pnf.build_features(
            X_bin, eids, areas, mode="group",
            dimmable_ids={"light.chandelier", "light.const_dim"},
        )
        pnf.fit_nnls_model(
            X_bin, groups_lvl, {"a": y_a, "b": y_b, "c": y_c}, y_tot, ["a", "b", "c"],
            ridge=0.01, regression="level", timestamps=t, dimmer_upper_sigma=1.0,
        )
        gl_by_name = {g.name: g for g in groups_lvl}
        self.assertAlmostEqual(gl_by_name["light.chandelier"].watts_total, 400.0, delta=15.0)
        self.assertIsNotNone(gl_by_name["light.chandelier"].watts_avg_observed)

        # Setting dimmer_upper_sigma=0 disables upper-tail scaling
        _, groups_off, _ = pnf.build_features(
            X_bin, eids, areas, mode="group", timestamps=t, cluster_on="delta",
            dimmable_ids={"light.chandelier", "light.const_dim"},
        )
        pnf.fit_nnls_model(
            Xf, groups_off, {"a": y_a, "b": y_b, "c": y_c}, y_tot, ["a", "b", "c"],
            ridge=0.01, regression="delta", timestamps=t, dimmer_upper_sigma=0.0,
        )
        go_by_name = {g.name: g for g in groups_off}
        self.assertIsNone(go_by_name["light.chandelier"].watts_avg_observed)
        self.assertLess(go_by_name["light.chandelier"].watts_total, 340.0)

    def test_estimate_current_room_power(self) -> None:
        model = {
            "total_sensor": "sensor.tot",
            "baseline_total": 180.0,
            "baseline_by_phase": {"a": 30.0, "b": 40.0, "c": 130.0},
            "metered_consumers": [
                {"entity_id": "sensor.fridge_watts", "area": "Kitchen"},
                {"entity_id": "sensor.oven_kw", "area": "Kitchen"},
            ],
            "features": [
                {
                    "name": "light.pendant",
                    "members": ["light.pendant"],
                    "brightness_members": ["light.pendant"],
                    "area": "Kitchen",
                    "watts_total": 100.0,
                },
                {
                    "name": "group:chandeliers",
                    "members": ["light.ch1", "light.ch2", "switch.ch_relay"],
                    "brightness_members": ["light.ch1", "light.ch2"],
                    "area": "Living Room",
                    "watts_total": 400.0,
                },
                {
                    "name": "group:fallback",
                    "members": ["light.fb_dim", "switch.fb_relay"],
                    "brightness_members": ["light.fb_dim"],
                    "area": "Gym",
                    "watts_total": 80.0,
                },
                {
                    "name": "light.hall",
                    "members": ["light.hall"],
                    "brightness_members": [],
                    "area": "Hallway",
                    "watts_total": 50.0,
                },
            ],
        }
        states = {
            "sensor.tot": {"state": "650", "attributes": {"unit_of_measurement": "W"}},
            "sensor.fridge_watts": {"state": "55.0", "attributes": {"unit_of_measurement": "W"}},
            "sensor.oven_kw": {"state": "0.1", "attributes": {"unit_of_measurement": "kW"}},
            "light.pendant": {"state": "on", "attributes": {"brightness": 127.5}},  # 50% -> 50W
            "light.ch1": {"state": "on", "attributes": {"brightness": 255}},        # 100%
            "light.ch2": {"state": "on", "attributes": {"brightness": 127.5}},      # 50% -> avg 75% -> 300W
            "switch.ch_relay": {"state": "on"},
            "light.fb_dim": {"state": "off"},
            "switch.fb_relay": {"state": "on"},                                     # fallback -> 80W
            "light.hall": {"state": "off"},                                         # 0W
        }
        res = pnf.estimate_current_room_power(model, states)
        self.assertAlmostEqual(res["rooms"]["Kitchen"], 205.0, places=1)      # 55 + 100 + 50
        self.assertAlmostEqual(res["rooms"]["Living Room"], 300.0, places=1)  # 400 * 0.75
        self.assertAlmostEqual(res["rooms"]["Gym"], 80.0, places=1)           # binary fallback
        self.assertAlmostEqual(res["rooms"]["Hallway"], 0.0, places=1)
        self.assertAlmostEqual(res["baseline_w"], 200.0, places=1)            # 30 + 40 + 130
        self.assertAlmostEqual(res["estimated_total_w"], 785.0, places=1)     # 200 + 205 + 300 + 80
        self.assertAlmostEqual(res["actual_total_w"], 650.0, places=1)
        self.assertAlmostEqual(res["unaccounted_w"], -135.0, places=1)

        # Custom gamma=0.5 applies sqrt(0.5) to light.pendant (~70.7W)
        res_g = pnf.estimate_current_room_power(model, states, dimmer_gamma=0.5)
        self.assertAlmostEqual(res_g["rooms"]["Kitchen"], 225.7, delta=0.2)

    def test_per_circuit_monitor_prunes_to_1_or_2_breakers_and_labels_cleanly(self) -> None:
        self.assertEqual(pnf._channel_short_label("sensor.power_clamp_meter_power_a"), "A")
        self.assertEqual(pnf._channel_short_label("a"), "A")
        self.assertEqual(pnf._channel_short_label("sensor.panel_kitchen_lights_power"), "panel_kitchen_lights")
        self.assertEqual(pnf._channel_short_label("sensor.panel_ac_leg1_watts"), "panel_ac_leg1")

        # Simulate a 6-breaker panel with:
        # - 120V light on circuit 2 (60W + spillover on other circuits)
        # - 240V AC on circuits 4 & 5 (450W + 450W + spillover on circuits 0, 1, 2, 3)
        rng = np.random.default_rng(31)
        n = 300
        circuits = [f"sensor.panel_c{i}_power" for i in range(6)]
        X = rng.integers(0, 2, size=(n, 2)).astype(float)
        y_ph = {}
        for i, c in enumerate(circuits):
            base = 50.0 + rng.normal(0, 0.5, n)
            if i == 2:
                base += 60.0 * X[:, 0] + 150.0 * X[:, 1]  # spillover from AC onto c2
            elif i == 4:
                base += 450.0 * X[:, 1] + 5.0 * X[:, 0]
            elif i == 5:
                base += 450.0 * X[:, 1]
            elif i == 0:
                base += 140.0 * X[:, 1]  # extra spillover onto c0
            y_ph[c] = base
        y_tot = sum(y_ph.values())
        groups = [
            pnf.FeatureGroup("light.kitchen", ["light.kitchen"], "Kitchen"),
            pnf.FeatureGroup("switch.ac_240v", ["switch.ac_240v"], "Living Room"),
        ]
        pnf.fit_nnls_model(X, groups, y_ph, y_tot, circuits, ridge=0.0)
        # 120V light snapped strictly to circuit 2 (post-pruning refit absorbs tiny sample
        # correlation with the synthetic 150W AC spillover injected onto c2)
        self.assertEqual(groups[0].dominant_phases, ["panel_c2"])
        self.assertAlmostEqual(groups[0].watts_total, 60.0, delta=4.0)
        # 240V AC capped to top 2 paired breakers (c4 and c5), zeroing spillover on c0 and c2
        self.assertEqual(groups[1].dominant_phases, ["panel_c4", "panel_c5"])
        self.assertAlmostEqual(groups[1].watts_total, 900.0, delta=3.0)
        self.assertEqual(groups[1].watts_by_phase["sensor.panel_c0_power"], 0.0)
        self.assertEqual(groups[1].watts_by_phase["sensor.panel_c2_power"], 0.0)

    def test_plateau_noise_weighting_downweights_noisy_transitions(self) -> None:
        rng = np.random.default_rng(99)
        n = 600
        t = np.arange(n, dtype=float) * 10.0
        x = np.zeros((n, 1), dtype=float)
        y_a = np.full(n, 100.0, dtype=float)
        # 4 noisy transitions (biased +60W with heavy plateau jitter) and 4 clean quiet transitions (exact 80W)
        for k in range(4):
            s = 30 + k * 60
            x[s : s + 30, 0] = 1.0
            y_a[s - 20 : s + 40] += rng.normal(0.0, 50.0, 60)
            y_a[s : s + 30] += 140.0  # confounded +60W bias during noisy plateau
        for k in range(4):
            s = 300 + k * 60
            x[s : s + 30, 0] = 1.0
            y_a[s : s + 30] += 80.0
        _, _, _, _, nph, ntot = pnf.build_transition_dataset(
            t, x, {"a": y_a}, y_a, {}, ["a"], return_noise=True
        )
        # Noisy half has dramatically larger plateau variance than clean half
        self.assertGreater(float(np.median(nph["a"][:8])), 10.0 * max(1.0, float(np.median(nph["a"][8:]))))
        groups = [pnf.FeatureGroup("light.lamp", ["light.lamp"], "Living Room")]
        pnf.fit_nnls_model(x, groups, {"a": y_a}, y_a, ["a"], ridge=0.01, regression="delta", timestamps=t)
        self.assertAlmostEqual(groups[0].watts_total, 80.0, delta=8.0)

    def test_delta_metered_routing_resists_drift_and_snaps_single_phase(self) -> None:
        rng = np.random.default_rng(7)
        n = 500
        t = np.arange(n, dtype=float) * 10.0
        # 120V metered dishwasher cycling on phase B only, while phase A has correlated slow drift
        m_dish = np.zeros(n, dtype=float)
        for s in range(40, 440, 80):
            m_dish[s : s + 30] = 900.0
        drift_a = 200.0 + 150.0 * np.sin(np.linspace(0, 4 * np.pi, n)) + 0.15 * m_dish.mean()
        y_a = drift_a + rng.normal(0.0, 2.0, n)
        y_b = 50.0 + m_dish + rng.normal(0.0, 2.0, n)
        y_c = 80.0 + rng.normal(0.0, 2.0, n)
        y_tot = y_a + y_b + y_c
        x = (rng.random((n, 1)) < 0.3).astype(float)
        y_c = y_c + 60.0 * x[:, 0]
        y_tot = y_a + y_b + y_c
        groups = [pnf.FeatureGroup("light.hall", ["light.hall"], "Hallway")]
        res = pnf.fit_nnls_model(
            x, groups, {"a": y_a, "b": y_b, "c": y_c}, y_tot, ["a", "b", "c"],
            ridge=0.01, regression="delta", timestamps=t,
            metered_power={"sensor.dishwasher_power": m_dish},
        )
        splits = res["metered_phase_splits"]["sensor.dishwasher_power"]
        self.assertEqual(splits["a"], 0.0)
        self.assertAlmostEqual(splits["b"], 1.0, delta=0.05)
        self.assertEqual(splits["c"], 0.0)

    def test_tukey_biweight_eliminates_coincident_unmonitored_appliance_pull(self) -> None:
        # 20 transitions of a 60W kitchen light; 4 of them (20%) coincide with an
        # unmonitored 1200W microwave turning on at the exact same moment.
        dX = np.ones((20, 1), dtype=float)
        dy = np.full(20, 60.0, dtype=float)
        dy[:4] += 1200.0
        w_huber_only = pnf.solve_nnls(
            dX, dy, ridge=0.0, has_intercept=False, robust=True, tukey_c=0.0
        )[0]
        w_tukey = pnf.solve_nnls(
            dX, dy, ridge=0.0, has_intercept=False, robust=True
        )[0]
        # Huber-only is still pulled up by the 1200W spikes; Tukey biweight rejects them completely
        self.assertGreater(w_huber_only, 64.0)
        self.assertAlmostEqual(w_tukey, 60.0, delta=0.5)

    def test_virtual_unmonitored_channel_synthesized_and_fit_end_to_end(self) -> None:
        self.assertEqual(pnf._channel_short_label(pnf.VIRTUAL_UNMONITORED_CHANNEL), "unmonitored")
        rng = np.random.default_rng(55)
        n = 240
        t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        ts_iso = [(t0 + dt.timedelta(seconds=20 * i)).isoformat() for i in range(n)]
        # Device 0 (60W) is on clamped circuit c1; Device 1 (95W) is on an unclamped breaker!
        x_clamped = np.zeros(n, dtype=float)
        x_unclamped = np.zeros(n, dtype=float)
        for s in range(20, n - 20, 40):
            x_clamped[s : s + 18] = 1.0
        for s in range(10, n - 20, 50):
            x_unclamped[s : s + 22] = 1.0

        c1 = 50.0 + 60.0 * x_clamped + rng.normal(0.0, 0.5, n)
        c2 = 80.0 + rng.normal(0.0, 0.5, n)
        unmon_true = 100.0 + 95.0 * x_unclamped + rng.normal(0.0, 0.5, n)
        tot = c1 + c2 + unmon_true

        def _rows(eid: str, vals, is_dev: bool = False):
            out = []
            for i, v in enumerate(vals):
                st = ("on" if v > 0.5 else "off") if is_dev else f"{float(v):.2f}"
                attrs = {} if is_dev else {"unit_of_measurement": "W"}
                out.append({"entity_id": eid, "state": st, "last_changed": ts_iso[i], "attributes": attrs})
            return out

        hist = {
            "sensor.mains": _rows("sensor.mains", tot),
            "sensor.panel_c1_power": _rows("sensor.panel_c1_power", c1),
            "sensor.panel_c2_power": _rows("sensor.panel_c2_power", c2),
            "light.clamped_room": _rows("light.clamped_room", x_clamped, is_dev=True),
            "light.unclamped_room": _rows("light.unclamped_room", x_unclamped, is_dev=True),
        }
        phases = ["sensor.panel_c1_power", "sensor.panel_c2_power", pnf.VIRTUAL_UNMONITORED_CHANNEL]
        t, X, y_ph, y_tot, stats, _ = pnf.build_event_dataset(
            hist, ["light.clamped_room", "light.unclamped_room"],
            "sensor.mains", phases, guard_seconds=0.0,
        )
        self.assertEqual(stats["dropped_missing_phase"], 0)
        self.assertIn(pnf.VIRTUAL_UNMONITORED_CHANNEL, y_ph)
        groups = [
            pnf.FeatureGroup("light.clamped_room", ["light.clamped_room"], "Kitchen"),
            pnf.FeatureGroup("light.unclamped_room", ["light.unclamped_room"], "Bedroom"),
        ]
        pnf.fit_nnls_model(X, groups, y_ph, y_tot, phases, ridge=0.01, regression="delta", timestamps=t)
        self.assertAlmostEqual(groups[0].watts_total, 60.0, delta=2.0)
        self.assertEqual(groups[0].dominant_phases, ["panel_c1"])
        self.assertAlmostEqual(groups[1].watts_total, 95.0, delta=2.0)
        self.assertEqual(groups[1].dominant_phases, ["unmonitored"])

    def test_async_lagging_smart_plug_routed_accurately_in_delta_mode(self) -> None:
        # Simulate a 5s clamp meter where `sensor.fridge_watts` updates 15s (3 rows)
        # AFTER the clamp meter sees the compressor kick on/off (single-step np.diff
        # would get ~0.0 because the two jumps never land on the same 5s row).
        rng = np.random.default_rng(101)
        n = 600
        t = np.arange(n, dtype=float) * 5.0  # 5s clamp meter over 50 min
        fridge_true = np.full(n, 5.0, dtype=float)
        for s in range(60, 520, 120):
            fridge_true[s : s + 60] = 115.0  # 5-min compressor ON cycles
        # Smart plug lags the clamp meter by 15 seconds (3 rows)
        fridge_plug = np.roll(fridge_true, 3)
        fridge_plug[:3] = 5.0

        y_a = 30.0 + fridge_true + rng.normal(0.0, 1.5, n)
        y_b = 40.0 + rng.normal(0.0, 1.5, n)
        y_c = 150.0 + rng.normal(0.0, 2.0, n)
        x = np.zeros((n, 1), dtype=float)
        for s in range(30, 550, 90):
            x[s : s + 35, 0] = 1.0
        y_c = y_c + 80.0 * x[:, 0]
        y_tot = y_a + y_b + y_c

        groups = [pnf.FeatureGroup("light.kitchen", ["light.kitchen"], "Kitchen")]
        res = pnf.fit_nnls_model(
            x, groups, {"a": y_a, "b": y_b, "c": y_c}, y_tot, ["a", "b", "c"],
            ridge=0.01, regression="delta", timestamps=t,
            metered_power={"sensor.fridge_watts": fridge_plug},
        )
        splits = res["metered_phase_splits"]["sensor.fridge_watts"]
        self.assertAlmostEqual(splits["a"], 1.0, delta=0.06)
        self.assertEqual(splits["b"], 0.0)
        self.assertEqual(splits["c"], 0.0)

    def test_hybrid_panel_per_phase_residuals_and_live_circuit_residual(self) -> None:
        # Hybrid 2-phase panel (L1, L2) + 1 monitored Kitchen circuit (on L1) that feeds
        # BOTH a smart light (60 W) AND a dumb unmonitored 1200 W kettle!
        # Plus unmonitored Living Room light (90 W, on L1) and Bedroom light (45 W, on L2).
        rng = np.random.default_rng(77)
        t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        n = 260
        ts_iso = [(t0 + dt.timedelta(seconds=20 * i)).isoformat() for i in range(n)]

        x_kit = np.zeros(n, dtype=float)
        x_liv = np.zeros(n, dtype=float)
        x_bed = np.zeros(n, dtype=float)
        kettle = np.zeros(n, dtype=float)
        for s in range(15, n - 20, 45):
            x_kit[s : s + 20] = 1.0
        for s in range(25, n - 20, 55):
            x_liv[s : s + 22] = 1.0
        for s in range(10, n - 20, 50):
            x_bed[s : s + 18] = 1.0
        # 2 brief 1200 W kettle boils on the monitored kitchen circuit
        kettle[70:76] = 1200.0
        kettle[180:186] = 1200.0

        y_c_kit = 25.0 + 60.0 * x_kit + kettle + rng.normal(0.0, 0.4, n)
        y_l1 = y_c_kit + 100.0 + 90.0 * x_liv + rng.normal(0.0, 0.5, n)
        y_l2 = 80.0 + 45.0 * x_bed + rng.normal(0.0, 0.5, n)
        y_tot = y_l1 + y_l2

        def _rows(eid: str, vals: np.ndarray, is_dev: bool = False) -> list[dict]:
            return [
                {
                    "entity_id": eid,
                    "state": ("on" if v > 0.5 else "off") if is_dev else f"{float(v):.2f}",
                    "last_changed": ts_iso[i],
                    "attributes": {} if is_dev else {"unit_of_measurement": "W"},
                }
                for i, v in enumerate(vals)
            ]

        hist = {
            "sensor.panel_total": _rows("sensor.panel_total", y_tot),
            "sensor.panel_l1": _rows("sensor.panel_l1", y_l1),
            "sensor.panel_l2": _rows("sensor.panel_l2", y_l2),
            "sensor.circuit_kitchen": _rows("sensor.circuit_kitchen", y_c_kit),
            "light.kitchen_pendants": _rows("light.kitchen_pendants", x_kit, is_dev=True),
            "light.living_lamp": _rows("light.living_lamp", x_liv, is_dev=True),
            "light.bedroom_lamp": _rows("light.bedroom_lamp", x_bed, is_dev=True),
        }
        v_recipes = {
            "virtual:unmonitored_L1": {"parent": "sensor.panel_l1", "subtract": {"sensor.circuit_kitchen": 1.0}},
            "virtual:unmonitored_L2": {"parent": "sensor.panel_l2", "subtract": {}},
        }
        phase_sensors = ["sensor.circuit_kitchen", "virtual:unmonitored_L1", "virtual:unmonitored_L2"]
        dev_ids = ["light.kitchen_pendants", "light.living_lamp", "light.bedroom_lamp"]

        ts, X, y_ph, y_t, _stats, _m = pnf.build_event_dataset(
            hist, dev_ids, "sensor.panel_total", phase_sensors,
            guard_seconds=5.0, virtual_phase_residuals=v_recipes,
        )
        groups = [
            pnf.FeatureGroup("light.kitchen_pendants", ["light.kitchen_pendants"], "Kitchen"),
            pnf.FeatureGroup("light.living_lamp", ["light.living_lamp"], "Living Room"),
            pnf.FeatureGroup("light.bedroom_lamp", ["light.bedroom_lamp"], "Bedroom"),
        ]
        fit = pnf.fit_nnls_model(
            X, groups, y_ph, y_t, phase_sensors, ridge=0.01, regression="delta", timestamps=ts
        )
        by_name = {g.name: g for g in groups}
        self.assertAlmostEqual(by_name["light.kitchen_pendants"].watts_total, 60.0, delta=3.0)
        self.assertEqual(by_name["light.kitchen_pendants"].dominant_phases, ["circuit_kitchen"])
        self.assertAlmostEqual(by_name["light.living_lamp"].watts_total, 90.0, delta=3.0)
        self.assertEqual(by_name["light.living_lamp"].dominant_phases, ["unmonitored_L1"])
        self.assertAlmostEqual(by_name["light.bedroom_lamp"].watts_total, 45.0, delta=3.0)
        self.assertEqual(by_name["light.bedroom_lamp"].dominant_phases, ["unmonitored_L2"])

        # Live inference WITH dumb 1200 W kettle boiling on monitored kitchen circuit:
        # R_k = max(0, 1285 - 60) = 1225 W credited to Kitchen, zero double-counting!
        model = {
            "total_sensor": "sensor.panel_total",
            "monitored_circuits": ["sensor.circuit_kitchen"],
            "circuit_areas": {"sensor.circuit_kitchen": "Kitchen"},
            "baseline_by_phase": fit["baseline_by_phase"],
            "baseline_total": fit["baseline_total"],
            "features": [
                {
                    "name": g.name,
                    "members": g.members,
                    "area": g.area,
                    "watts_total": g.watts_total,
                    "watts_by_phase": g.watts_by_phase,
                    "brightness_members": [],
                }
                for g in groups
            ],
            "metered_consumers": [],
        }
        live_boil = pnf.estimate_current_room_power(
            model,
            {
                "sensor.panel_total": {"state": "1600.0", "attributes": {"unit_of_measurement": "W"}},
                "sensor.circuit_kitchen": {"state": "1285.0", "attributes": {"unit_of_measurement": "W", "friendly_name": "Kitchen Circuit"}},
                "light.kitchen_pendants": {"state": "on", "attributes": {"friendly_name": "Kitchen Pendants"}},
                "light.living_lamp": {"state": "on", "attributes": {"friendly_name": "Living Lamp"}},
                "light.bedroom_lamp": {"state": "on", "attributes": {"friendly_name": "Bedroom Lamp"}},
            },
        )
        self.assertAlmostEqual(live_boil["rooms"]["Kitchen"], 1285.0, delta=3.0)
        self.assertAlmostEqual(live_boil["rooms"]["Living Room"], 90.0, delta=3.0)
        self.assertAlmostEqual(live_boil["rooms"]["Bedroom"], 45.0, delta=3.0)
        self.assertAlmostEqual(live_boil["baseline_w"], 180.0, delta=8.0)
        self.assertAlmostEqual(live_boil["unaccounted_w"], 0.0, delta=10.0)
        top_names = [c["name"] for c in live_boil["active_consumers"]]
        self.assertIn("Kitchen Circuit (other)", top_names)

    def test_tukey_biweight_does_not_collapse_variable_power_load_to_zero(self) -> None:
        """A variable-power AC (200 W low / 600 W high, mean 400 W) alongside many small
        lights (global MAD scale ~25 W) must NOT be collapsed to 0 W by Tukey biweight."""
        rng = np.random.default_rng(2026)
        n_light = 300
        n_ac = 10
        X = np.zeros((n_light + n_ac, 2), dtype=float)
        y = np.zeros(n_light + n_ac, dtype=float)
        # 300 clean 20 W light transitions (sets global MAD scale = 25 W -> Tukey cutoff 117 W)
        X[:n_light, 0] = rng.choice([-1.0, 1.0], size=n_light)
        y[:n_light] = 20.0 * X[:n_light, 0] + rng.normal(0.0, 1.0, n_light)
        # 10 AC transitions alternating 200 W and 600 W (residual +/-200 W > 117 W on every row!)
        X[n_light:, 1] = 1.0
        y[n_light:] = np.array([200.0, 600.0] * (n_ac // 2), dtype=float)

        w = pnf.solve_nnls(X, y, ridge=0.01, has_intercept=False, robust=True)
        self.assertAlmostEqual(float(w[0]), 20.0, delta=1.5)
        self.assertAlmostEqual(float(w[1]), 400.0, delta=30.0)

    def test_build_features_does_not_merge_anti_correlated_devices(self) -> None:
        """Mutually exclusive devices (corr == -1.0, e.g. day/night switches) must stay
        separate instead of being merged into a constant 1.0 column."""
        n = 60
        day = np.array([1.0 if (i % 10) < 5 else 0.0 for i in range(n)], dtype=float)
        night = 1.0 - day
        X = np.column_stack([day, night])
        X_feat, groups, unobserved = pnf.build_features(
            X,
            ["switch.day_mode", "switch.night_mode"],
            {"switch.day_mode": "Hallway", "switch.night_mode": "Hallway"},
            colinearity_threshold=0.95,
        )
        self.assertEqual(unobserved, [])
        self.assertEqual(len(groups), 2)
        self.assertEqual(X_feat.shape, (n, 2))
        self.assertEqual({g.name for g in groups}, {"switch.day_mode", "switch.night_mode"})

    def test_metered_smart_plug_on_monitored_circuit_not_double_counted(self) -> None:
        """A metered smart plug routed onto a monitored circuit must be deducted from that
        circuit's live residual R_k so it is never counted twice."""
        model = {
            "total_sensor": "sensor.panel_total",
            "monitored_circuits": ["sensor.circuit_kitchen"],
            "circuit_areas": {"sensor.circuit_kitchen": "Kitchen"},
            "baseline_by_phase": {"virtual:unmonitored": 100.0},
            "baseline_total": 100.0,
            "features": [
                {
                    "name": "light.kitchen_pendants",
                    "members": ["light.kitchen_pendants"],
                    "area": "Kitchen",
                    "watts_total": 60.0,
                    "watts_by_phase": {"sensor.circuit_kitchen": 60.0},
                    "brightness_members": [],
                }
            ],
            "metered_consumers": [
                {
                    "entity_id": "sensor.fridge_plug_power",
                    "area": "Kitchen",
                    "phase_splits": {"sensor.circuit_kitchen": 1.0},
                }
            ],
        }
        # Circuit total = 300 W = 60 W light + 150 W metered fridge + 90 W dumb toaster
        live = pnf.estimate_current_room_power(
            model,
            {
                "sensor.panel_total": {"state": "400.0", "attributes": {"unit_of_measurement": "W"}},
                "sensor.circuit_kitchen": {"state": "300.0", "attributes": {"unit_of_measurement": "W", "friendly_name": "Kitchen Circuit"}},
                "sensor.fridge_plug_power": {"state": "150.0", "attributes": {"unit_of_measurement": "W", "friendly_name": "Fridge Plug"}},
                "light.kitchen_pendants": {"state": "on", "attributes": {"friendly_name": "Kitchen Pendants"}},
            },
        )
        self.assertAlmostEqual(live["rooms"]["Kitchen"], 300.0, places=1)
        self.assertAlmostEqual(live["estimated_total_w"], 400.0, places=1)
        self.assertAlmostEqual(live["unaccounted_w"], 0.0, places=1)
        by_kind = {c["kind"]: c["watts"] for c in live["active_consumers"]}
        self.assertAlmostEqual(by_kind["metered"], 150.0, places=1)
        self.assertAlmostEqual(by_kind["estimated"], 60.0, places=1)
        self.assertAlmostEqual(by_kind["circuit_residual"], 90.0, places=1)

    def test_dimmer_gamma_training_parity_and_fixed_dim_not_unrecorded(self) -> None:
        """1. Training with dimmer_gamma=2.0 applies b^2 to features so full-scale wattage
        matches live b^2 inference.
        2. A dimmable light kept at a constant recorded 20% level must NOT be misclassified
        as unrecorded_brightness=True."""
        # 1. Gamma=2.0 dimmer: true power = 100 * b^2 across b in {0, 0.5, 1.0}
        b_seq = np.array([0.0, 0.5, 1.0, 0.5, 0.0, 1.0, 0.5, 0.0] * 10, dtype=float)
        X_dim = b_seq.reshape(-1, 1)
        X_feat, groups, _ = pnf.build_features(
            X_dim, ["light.dimmer"], {"light.dimmer": "Living"}, dimmer_gamma=2.0
        )
        # At b=0.5, transformed feature is 0.25 (not 0.5)
        self.assertAlmostEqual(float(X_feat[1, 0]), 0.25, places=4)
        y = 50.0 + 100.0 * (b_seq ** 2)
        fit = pnf.fit_nnls_model(X_feat, groups, {}, y, [], ridge=1e-4, regression="level")
        self.assertAlmostEqual(groups[0].watts_total, 100.0, delta=1.0)
        live_half = pnf.estimate_current_room_power(
            {
                "dimmer_gamma": 2.0,
                "baseline_total": fit["baseline_total"],
                "features": [{
                    "name": "light.dimmer",
                    "members": ["light.dimmer"],
                    "area": "Living",
                    "watts_total": groups[0].watts_total,
                    "brightness_members": ["light.dimmer"],
                }],
            },
            {"light.dimmer": {"state": "on", "attributes": {"brightness": 127.5}}},
        )
        self.assertAlmostEqual(live_half["rooms"]["Living"], 25.0, delta=1.0)

        # 2. Fixed-dim light stuck at recorded 0.20 alongside companion binary switch (1.0)
        on_mask = np.array([0.0, 1.0, 1.0, 0.0] * 15, dtype=float)
        X_fixed = np.column_stack([0.20 * on_mask, on_mask])
        _, f_groups, _ = pnf.build_features(
            X_fixed,
            ["light.fixed_dim", "switch.companion"],
            {"light.fixed_dim": "Hall", "switch.companion": "Hall"},
            dimmable_ids={"light.fixed_dim"},
        )
        self.assertEqual(len(f_groups), 1)
        self.assertFalse(f_groups[0].unrecorded_brightness)
        self.assertEqual(f_groups[0].brightness_members, [])

    def test_level_mode_centered_variance_and_dimmer_upper_tail_se_scaling(self) -> None:
        """1. In level mode with an intercept, an almost-always-on device (few off samples)
        must have much larger variance than a 50%-duty device with the same N.
        2. When unrecorded-brightness upper-tail recovery scales watts_total up,
        watts_se must scale proportionally rather than staying at the unscaled SE."""
        rng = np.random.default_rng(7)
        n = 200
        # Device A: 50% duty cycle; Device B: 98% duty cycle (only 4 off samples)
        x_half = np.zeros(n, dtype=float)
        x_half[::2] = 1.0
        x_high = np.ones(n, dtype=float)
        x_high[:4] = 0.0
        X = np.column_stack([x_half, x_high])
        y = 100.0 + 50.0 * x_half + 50.0 * x_high + rng.normal(0.0, 25.0, size=n)
        groups = [
            pnf.FeatureGroup(name="light.half", members=["light.half"], area="A"),
            pnf.FeatureGroup(name="light.high_duty", members=["light.high_duty"], area="A"),
        ]
        pnf.fit_nnls_model(X, groups, {}, y, [], ridge=1e-3, regression="level")
        # With centered design matrix, Var(high_duty) / Var(half) ≈ (0.25)/(0.02*0.98) ≈ 12.7x
        # Uncentered gave Var(high_duty) < Var(half)!
        self.assertGreater(groups[1].watts_var or 0.0, 5.0 * (groups[0].watts_var or 0.0))

        # 2. Unrecorded-brightness dimmer upper-tail SE scaling:
        # Compare identical data with unrecorded_brightness=False vs True
        x_dim = np.tile([0.0, 1.0], 40).astype(float)
        # True draws vary between 30 W (dimmed) and 100 W (full), mean ~50 W
        draws = np.tile([30.0, 30.0, 30.0, 100.0], 10)
        y_dim = np.full(80, 100.0, dtype=float)
        y_dim[1::2] += draws
        g_plain = [pnf.FeatureGroup(name="light.d", members=["light.d"], area="A", unrecorded_brightness=False)]
        g_dim = [pnf.FeatureGroup(name="light.d", members=["light.d"], area="A", unrecorded_brightness=True)]
        pnf.fit_nnls_model(x_dim.reshape(-1, 1), g_plain, {}, y_dim, [], ridge=1e-3, regression="delta", dimmer_upper_sigma=1.5)
        pnf.fit_nnls_model(x_dim.reshape(-1, 1), g_dim, {}, y_dim, [], ridge=1e-3, regression="delta", dimmer_upper_sigma=1.5)
        self.assertGreater(g_dim[0].watts_total, g_plain[0].watts_total * 1.2)
        self.assertGreater(g_dim[0].watts_se or 0.0, (g_plain[0].watts_se or 0.0) * 1.15)

    def test_kalman_warm_start_phase_inheritance_bounds_and_exclusion(self) -> None:
        """1. When a newly fitted device collapses to 0 W while its prior was > 0 W on
        compatible phases, Kalman merge inherits prior phase proportions & dominant_phases.
        2. Overlapping window refits must not grow transition_count unboundedly.
        3. Carry-forward must NOT resurrect clamped or excluded (non-unobserved) entities."""
        prev_model = {
            "features": [
                {
                    "name": "light.hall",
                    "members": ["light.hall"],
                    "area": "Hall",
                    "watts_total": 100.0,
                    "watts_by_phase": {"sensor.p_a": 100.0, "sensor.p_b": 0.0},
                    "dominant_phases": ["A"],
                    "watts_var": 16.0,
                    "watts_se": 4.0,
                    "transition_count": 20,
                },
                {
                    "name": "switch.clamped_zero",
                    "members": ["switch.clamped_zero"],
                    "area": "Office",
                    "watts_total": 45.0,
                    "watts_by_phase": {"sensor.p_a": 45.0, "sensor.p_b": 0.0},
                    "dominant_phases": ["A"],
                    "watts_var": 25.0,
                    "watts_se": 5.0,
                    "transition_count": 10,
                },
                {
                    "name": "switch.excluded_domain",
                    "members": ["switch.excluded_domain"],
                    "area": "Office",
                    "watts_total": 35.0,
                    "watts_by_phase": {"sensor.p_b": 35.0},
                    "dominant_phases": ["B"],
                    "watts_var": 25.0,
                    "watts_se": 5.0,
                    "transition_count": 6,
                },
            ]
        }
        # New window: light.hall collapsed to 0 W (noisy fit), transition_count=15
        new_groups = [
            pnf.FeatureGroup(
                name="light.hall",
                members=["light.hall"],
                area="Hall",
                watts_total=0.0,
                watts_by_phase={"sensor.p_a": 0.0, "sensor.p_b": 0.0},
                dominant_phases=[],
                watts_var=900.0,
                watts_se=30.0,
                transition_count=15,
            )
        ]
        states_by_id = {
            "light.hall": {"entity_id": "light.hall", "state": "off", "attributes": {}},
            "switch.clamped_zero": {"entity_id": "switch.clamped_zero", "state": "off", "attributes": {}},
            "switch.excluded_domain": {"entity_id": "switch.excluded_domain", "state": "off", "attributes": {}},
        }
        # Note: switch.excluded_domain is NOT in `unobserved` (user excluded switch domain);
        # switch.clamped_zero IS in `clamped_keys` (user clamped it to 0 W).
        from custom_components.wattology.core.model import apply_incremental_warm_start

        merged, _ = apply_incremental_warm_start(
            new_groups,
            ["switch.clamped_zero"],
            prev_model,
            states_by_id,
            ["sensor.p_a", "sensor.p_b"],
            clamped_keys={"switch.clamped_zero"},
        )
        by_name = {g.name: g for g in merged}
        hall = by_name["light.hall"]
        self.assertGreater(hall.watts_total, 70.0)
        self.assertAlmostEqual(hall.watts_by_phase["sensor.p_a"], hall.watts_total, delta=0.1)
        self.assertEqual(hall.dominant_phases, ["A"])
        self.assertEqual(hall.transition_count, 20)  # max(15, 20), not 35
        self.assertNotIn("switch.clamped_zero", by_name)
        self.assertNotIn("switch.excluded_domain", by_name)

    def test_compact_series_unit_scaling_and_vectorized_alignment(self) -> None:
        """1. CompactSeries with unit='kW' must be scaled by 1000x to watts in
        _extract_watts_arrays, build_event_dataset, synthesize_virtual_total_series,
        and detect_momentary_power_triggers.
        2. Vectorized build_event_dataset preserves exact guard_seconds, blackout,
        missing-phase, virtual residual, and metered ZOH semantics."""
        from custom_components.wattology.core.model import (
            CompactSeries,
            build_event_dataset,
            detect_momentary_power_triggers,
            synthesize_virtual_total_series,
        )

        # Build 20 samples every 10s (t = 1000 .. 1190) in kW (0.5 kW base + 0.2 kW light + 1.5 kW kettle pulse)
        base_t = 1_700_000_000.0
        ts = base_t + np.arange(20, dtype=np.float64) * 10.0
        # Total in kW: 0.50 kW normally; +0.20 kW when light on (t>=1050); +1.50 kW spike after button pulse at t=1120
        tot_kw = np.full(20, 0.50, dtype=np.float64)
        tot_kw[5:] += 0.20
        tot_kw[12:15] += 1.50
        ph_a_kw = tot_kw * 0.6
        ph_b_kw = tot_kw * 0.4
        plug_kw = np.full(20, 0.10, dtype=np.float64)

        def _iso(t_sec: float) -> str:
            return dt.datetime.fromtimestamp(t_sec, tz=dt.timezone.utc).isoformat()

        history: dict[str, Any] = {
            "sensor.tot": CompactSeries(ts, tot_kw, unit="kW"),
            "sensor.pa": CompactSeries(ts, ph_a_kw, unit="kW"),
            "sensor.pb": CompactSeries(ts, ph_b_kw, unit="kW"),
            "sensor.plug": CompactSeries(ts, plug_kw, unit="kW"),
            "light.lamp": [
                {"state": "off", "last_updated": _iso(base_t)},
                {"state": "on", "last_updated": _iso(base_t + 50.0)},
            ],
            "button.kettle": [
                {"state": _iso(base_t + 120.0), "last_updated": _iso(base_t + 120.0)},
            ],
        }

        # 1. detect_momentary_power_triggers on CompactSeries(unit="kW") detects the 1500 W jump
        triggers, blackouts = detect_momentary_power_triggers(
            history, ["button.kettle"], "sensor.tot", min_power_jump_w=500.0, blackout_seconds=25.0
        )
        self.assertEqual(len(triggers), 1)
        self.assertGreater(triggers[0]["median_power_jump_w"], 1000.0)
        self.assertEqual(len(blackouts), 1)

        # 2. synthesize_virtual_total_series scales kW phases to W
        synth = synthesize_virtual_total_series(history, ["sensor.pa", "sensor.pb"])
        self.assertAlmostEqual(float(synth.vals[0]), 500.0, places=2)
        self.assertAlmostEqual(float(synth.vals[6]), 700.0, places=2)

        # 3. build_event_dataset scales kW to W, drops transient [1050, 1060) and blackout [1120, 1145]
        kept_t, X, y_ph, y_tot, stats, y_met = build_event_dataset(
            history,
            ["light.lamp"],
            "sensor.tot",
            ["sensor.pa", "virtual:unmonitored"],
            guard_seconds=10.0,
            metered_sensors=["sensor.plug"],
            blackout_windows=blackouts,
        )
        # t=base_t+50 dropped by guard_seconds (1 row); t=base_t+120,130,140 dropped by blackout (3 rows)
        self.assertEqual(stats["dropped_transient"], 1)
        self.assertEqual(stats["dropped_blackout"], 3)
        self.assertEqual(stats["kept_rows"], 16)
        self.assertAlmostEqual(float(y_tot[0]), 500.0, places=2)
        self.assertAlmostEqual(float(y_ph["sensor.pa"][0]), 300.0, places=2)
        self.assertAlmostEqual(float(y_ph["virtual:unmonitored"][0]), 200.0, places=2)
        self.assertAlmostEqual(float(y_met["sensor.plug"][0]), 100.0, places=2)
        # Light is off before t+50 (rows 0..4) and on from t+60 onward (rows 5..)
        self.assertEqual(float(X[4, 0]), 0.0)
        self.assertEqual(float(X[5, 0]), 1.0)
        self.assertAlmostEqual(float(y_tot[5]), 700.0, places=2)

    def test_extract_watts_arrays_filters_non_finite_and_sorts_compact_series(self) -> None:
        """CompactSeries with NaN/inf values or unsorted timestamps must be sanitized
        identically to state-dict rows so downstream NNLS cannot be poisoned."""
        from custom_components.wattology.core.model import CompactSeries, _extract_watts_arrays

        cs = CompactSeries(
            np.array([300.0, 100.0, 200.0, np.nan, 400.0], dtype=np.float64),
            np.array([0.3, 0.1, np.nan, 0.5, np.inf], dtype=np.float64),
            unit="kW",
        )
        t_arr, v_arr = _extract_watts_arrays(cs)
        self.assertEqual(t_arr.tolist(), [100.0, 300.0])
        self.assertEqual(v_arr.tolist(), [100.0, 300.0])

    def test_build_event_dataset_vectorized_matches_edge_cases(self) -> None:
        """Green-refactor-green: verify vectorized build_event_dataset across unsorted inputs,
        skew boundaries, sub-1e-3 jitter, overlapping blackout/transient/missing-phase priority,
        hybrid virtual_phase_residuals, virtual:sum_of_phases, downsampling, and empty edges."""
        from custom_components.wattology.core.model import CompactSeries, build_event_dataset

        base_t = 1_700_100_000.0
        _iso = lambda dt_s: dt.datetime.fromtimestamp(base_t + dt_s, tz=dt.timezone.utc).isoformat()

        # 12 samples at t = 0, 10, 20, ..., 110 (deliberately unsorted in CompactSeries!)
        offsets = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110], dtype=np.float64)
        perm = np.array([5, 0, 11, 2, 7, 1, 9, 4, 8, 3, 10, 6])
        tot_vals = np.array([500, 500, 600, 600, 600, 600, 700, 700, 700, 800, 800, 800], dtype=np.float64)
        pa_vals = tot_vals * 0.6
        # Circuit c1 starts at t=10.4 (within +0.5s skew of t=10, NOT seen at t=0 -> t=0 dropped missing phase!)
        # At t=100, c1=1200 > pa=480 so hybrid residual must clamp at 0.0!
        c1_ts = base_t + np.array([10.4, 30.0, 60.0, 100.0], dtype=np.float64)
        c1_vals = np.array([100.0, 100.0, 200.0, 1200.0], dtype=np.float64)

        history: dict[str, Any] = {
            "sensor.tot": CompactSeries(base_t + offsets[perm], tot_vals[perm], unit="W"),
            "sensor.pa": CompactSeries(base_t + offsets, pa_vals, unit="W"),
            "sensor.pb": CompactSeries(base_t + offsets, tot_vals * 0.4, unit="W"),
            "sensor.c1": CompactSeries(c1_ts, c1_vals, unit="W"),
            "sensor.plug": [
                {"state": "80.0", "last_updated": _iso(50.0), "attributes": {"unit_of_measurement": "W"}},
                {"state": "40.0", "last_updated": _iso(20.0), "attributes": {"unit_of_measurement": "W"}},
            ],
            "light.d1": [
                # Initial state at t=0; real toggle at t=20 (t=20 dropped by guard=10s, t=30 kept!);
                # sub-1e-3 jitter at t=40 (0.5000 -> 0.5005) must NOT trigger transient drop!
                {"state": "on", "last_updated": _iso(40.0), "attributes": {"brightness": 128}},
                {"state": "off", "last_updated": _iso(0.0)},
                {"state": "on", "last_updated": _iso(20.0), "attributes": {"brightness": 128}},
            ],
            "switch.d2": [
                # Duplicate timestamp at t=60: off -> on -> must end at 1.0 and trigger transient at t=60
                {"state": "off", "last_updated": _iso(0.0)},
                {"state": "off", "last_updated": _iso(60.0)},
                {"state": "on", "last_updated": _iso(60.0)},
            ],
        }
        # Blackout [55, 65] overlaps transient at t=60 -> must be counted as blackout, NOT transient!
        kept_t, X, y_ph, y_tot, stats, y_met = build_event_dataset(
            history,
            ["light.d1", "switch.d2"],
            "sensor.tot",
            ["sensor.c1", "virtual:unmonitored_A", "sensor.pb"],
            guard_seconds=10.0,
            metered_sensors=["sensor.plug"],
            blackout_windows=[(base_t + 55.0, base_t + 65.0)],
            virtual_phase_residuals={
                "virtual:unmonitored_A": {
                    "parent": "sensor.pa",
                    "subtract": {"sensor.c1": 0.5},
                }
            },
        )
        # Breakdown of 12 rows:
        # t=0: missing phase (c1 starts at 10.4) -> dropped_missing_phase=1
        # t=10: c1=10.4 <= 10+0.5 (seen!) -> KEPT
        # t=20: light.d1 toggled at 20 -> dropped_transient=1
        # t=30: dt=10 == guard_seconds -> KEPT
        # t=40: identical brightness -> KEPT
        # t=50: KEPT
        # t=60: blackout [55,65] overlaps d2 toggle -> dropped_blackout=1 (NOT transient)
        # t=70, 80, 90, 100, 110: KEPT
        self.assertEqual(stats["dropped_missing_phase"], 1)
        self.assertEqual(stats["dropped_transient"], 1)
        self.assertEqual(stats["dropped_blackout"], 1)
        self.assertEqual(stats["kept_rows"], 9)
        self.assertEqual((kept_t - base_t).tolist(), [10.0, 30.0, 40.0, 50.0, 70.0, 80.0, 90.0, 100.0, 110.0])
        # At t=10 (idx 0): pa=300, c1=100, weight=0.5 -> virtual:unmonitored_A = 250.0; plug unseen -> 0.0
        self.assertAlmostEqual(float(y_ph["virtual:unmonitored_A"][0]), 250.0, places=2)
        self.assertAlmostEqual(float(y_met["sensor.plug"][0]), 0.0, places=2)
        # At t=30 (idx 1): plug=40.0; at t=50 (idx 3): plug=80.0
        self.assertAlmostEqual(float(y_met["sensor.plug"][1]), 40.0, places=2)
        self.assertAlmostEqual(float(y_met["sensor.plug"][3]), 80.0, places=2)
        # At t=70 (idx 4): switch.d2 is 1.0 after duplicate-timestamp transition at t=60
        self.assertEqual(float(X[4, 1]), 1.0)
        # At t=100 (idx 7): pa=480, 0.5*c1=600 -> clamped at 0.0
        self.assertAlmostEqual(float(y_ph["virtual:unmonitored_A"][7]), 0.0, places=2)

        # Edge cases: virtual:sum_of_phases total + max_rows downsampling + device_ids=[] + kept_n==0
        _, X_empty_dev, _, y_synth, st_ds, _ = build_event_dataset(
            history,
            [],
            "virtual:sum_of_phases",
            ["sensor.pa", "sensor.pb"],
            guard_seconds=0.0,
            max_rows=4,
        )
        self.assertEqual(X_empty_dev.shape, (st_ds["kept_rows"], 0))
        self.assertGreater(st_ds["downsample_stride"], 1)
        self.assertEqual(st_ds["raw_meter_events"], 12)
        self.assertAlmostEqual(float(y_synth[0]), 500.0, places=2)

        kept_none, X_none, y_ph_none, y_tot_none, st_none, _ = build_event_dataset(
            history,
            ["light.d1"],
            "sensor.tot",
            ["sensor.pa"],
            blackout_windows=[(base_t - 10.0, base_t + 200.0)],
        )
        self.assertEqual(len(kept_none), 0)
        self.assertEqual(X_none.shape, (0, 1))
        self.assertEqual(len(y_ph_none["sensor.pa"]), 0)
        self.assertEqual(len(y_tot_none), 0)
        self.assertEqual(st_none["dropped_blackout"], 12)

    def test_detect_momentary_power_triggers_switch_pulses_and_window_merge(self) -> None:
        """Green-refactor-green: short-ON switches trigger blackout windows (merged when
        overlapping), while long-ON switches (>max_pulse_s) are ignored."""
        from custom_components.wattology.core.model import CompactSeries, detect_momentary_power_triggers

        base_t = 1_700_200_000.0
        _iso = lambda dt_s: dt.datetime.fromtimestamp(base_t + dt_s, tz=dt.timezone.utc).isoformat()
        ts = base_t + np.arange(0, 400, 5, dtype=np.float64)
        watts = np.full(len(ts), 300.0, dtype=np.float64)
        # Espresso spikes after pulses at t=60 and t=120 (within 60s of each other -> blackouts merge)
        watts[(ts >= base_t + 65) & (ts <= base_t + 85)] = 1600.0
        watts[(ts >= base_t + 125) & (ts <= base_t + 145)] = 1600.0
        # Space heater stays ON for 120s (t=200..320) -> long ON, NOT momentary!
        watts[(ts >= base_t + 200) & (ts <= base_t + 320)] = 1800.0

        history: dict[str, Any] = {
            "sensor.tot": CompactSeries(ts, watts, unit="W"),
            "switch.espresso_relay": [
                {"state": "on", "last_updated": _iso(60)},
                {"state": "off", "last_updated": _iso(63)},
                {"state": "on", "last_updated": _iso(120)},
                {"state": "off", "last_updated": _iso(124)},
            ],
            "switch.space_heater": [
                {"state": "on", "last_updated": _iso(200)},
                {"state": "off", "last_updated": _iso(320)},
            ],
        }
        triggers, blackouts = detect_momentary_power_triggers(
            history,
            ["switch.espresso_relay", "switch.space_heater"],
            "sensor.tot",
            max_pulse_s=15.0,
            min_power_jump_w=500.0,
            blackout_seconds=100.0,
        )
        self.assertEqual([t["entity_id"] for t in triggers], ["switch.espresso_relay"])
        # [60, 160] and [120, 220] merge into single window [60, 220]
        self.assertEqual(len(blackouts), 1)
        self.assertAlmostEqual(blackouts[0][0] - base_t, 60.0, places=1)
        self.assertAlmostEqual(blackouts[0][1] - base_t, 220.0, places=1)

    def test_group_mode_dimmer_gamma_solo_fixed_dim_and_level_partial_residuals(self) -> None:
        """1. Multi-device mode='group' applies dimmer_gamma=2.0 to both solo dimmers and
        colinear dimmer+switch groups.
        2. Solo fixed-dim light (constant 0.30) is NOT marked unrecorded_brightness=True.
        3. Level-mode upper-tail recovery divides partial residuals by X_final[on_rows, j]."""
        n = 80
        b_dim = np.tile([0.0, 0.5, 1.0, 0.5, 0.0], n // 5).astype(float)
        sw_comp = (b_dim > 0.0).astype(float)
        other_sw = np.tile([0.0, 0.0, 1.0, 1.0], n // 4).astype(float)
        # Colinear group: light.dim_a (varying brightness) + switch.dim_a_relay (binary companion),
        # alongside independent switch.other so build_features takes the multi-device group branch.
        X_grp = np.column_stack([b_dim, sw_comp, other_sw])
        X_feat, groups, _ = pnf.build_features(
            X_grp,
            ["light.dim_a", "switch.dim_a_relay", "switch.other"],
            {"light.dim_a": "Living", "switch.dim_a_relay": "Living", "switch.other": "Kitchen"},
            colinearity_threshold=0.80,
            dimmable_ids={"light.dim_a"},
            dimmer_gamma=2.0,
        )
        dim_idx = next(i for i, g in enumerate(groups) if "light.dim_a" in g.members)
        # At b=0.5 (row 1), gamma=2.0 produces 0.25 (not 0.5 or 1.0 from companion switch)
        self.assertAlmostEqual(float(X_feat[1, dim_idx]), 0.25, places=4)
        y_grp = 100.0 + 100.0 * (b_dim ** 2) + 60.0 * other_sw
        pnf.fit_nnls_model(X_feat, groups, {}, y_grp, [], ridge=1e-4, regression="level")
        self.assertAlmostEqual(groups[dim_idx].watts_total, 100.0, delta=2.0)

        # 2. Solo fixed-dim light (constant recorded 0.30) must NOT be unrecorded_brightness
        x_solo_fixed = np.tile([0.0, 0.30, 0.30, 0.0], 10).reshape(-1, 1)
        _, solo_groups, _ = pnf.build_features(
            x_solo_fixed,
            ["light.nightlight"],
            {"light.nightlight": "Hall"},
            dimmable_ids={"light.nightlight"},
        )
        self.assertEqual(len(solo_groups), 1)
        self.assertFalse(solo_groups[0].unrecorded_brightness)

        # 3. Level-mode partial residuals divide by X_final (e.g. X=0.5 -> full-scale residual=200 W, not 100 W)
        x_half = np.tile([0.0, 0.5], 40).astype(float)
        # On rows (x=0.5), actual draw varies between 40 W (20 W @0.5? no: 0.5*80=40 W) and 0.5*200=100 W
        draws_at_half = np.tile([40.0, 40.0, 40.0, 100.0], 10)
        y_lvl = np.full(80, 50.0, dtype=float)
        y_lvl[1::2] += draws_at_half
        g_lvl = [pnf.FeatureGroup(name="light.u", members=["light.u"], area="A", unrecorded_brightness=True)]
        pnf.fit_nnls_model(x_half.reshape(-1, 1), g_lvl, {}, y_lvl, [], ridge=1e-4, regression="level", dimmer_upper_sigma=1.5)
        # Average slope is ~110 W (55 W / 0.5); upper tail at 100 W / 0.5 = 200 W -> recovered > 150 W
        self.assertGreater(g_lvl[0].watts_total, 150.0)

    def test_kalman_warm_start_topology_change_zero_fit_and_group_member_clamped(self) -> None:
        """Green-refactor-green:
        1. When topology changed AND new fit collapsed to 0 W, incompatible prior phase keys
           are NOT copied into watts_by_phase.
        2. A colinear group with ANY member in clamped_keys skips Kalman blending.
        3. Compatible-topology carry-forward preserves phase split and ages variance by 1.15x."""
        from custom_components.wattology.core.model import apply_incremental_warm_start

        prev_model = {
            "features": [
                {
                    "name": "light.porch",
                    "members": ["light.porch"],
                    "area": "Porch",
                    "watts_total": 90.0,
                    "watts_by_phase": {"sensor.old_a": 90.0},
                    "dominant_phases": ["A"],
                    "watts_var": 25.0,
                    "transition_count": 12,
                },
                {
                    "name": "light.g1+light.g2",
                    "members": ["light.g1", "light.g2"],
                    "area": "Den",
                    "watts_total": 120.0,
                    "watts_by_phase": {"sensor.new_a": 120.0},
                    "dominant_phases": ["A"],
                    "watts_var": 16.0,
                    "transition_count": 10,
                },
                {
                    "name": "light.attic",
                    "members": ["light.attic"],
                    "area": "Attic",
                    "watts_total": 60.0,
                    "watts_by_phase": {"sensor.new_a": 60.0, "sensor.new_b": 0.0},
                    "dominant_phases": ["A"],
                    "watts_var": 100.0,
                    "transition_count": 5,
                },
            ]
        }
        new_groups = [
            pnf.FeatureGroup(
                name="light.porch",
                members=["light.porch"],
                area="Porch",
                watts_total=0.0,
                watts_by_phase={"sensor.new_a": 0.0, "sensor.new_b": 0.0},
                watts_var=900.0,
                transition_count=2,
            ),
            pnf.FeatureGroup(
                name="light.g1+light.g2",
                members=["light.g1", "light.g2"],
                area="Den",
                watts_total=50.0,
                watts_by_phase={"sensor.new_a": 50.0, "sensor.new_b": 0.0},
                watts_var=4.0,
                transition_count=10,
            ),
        ]
        states_by_id = {
            e: {"entity_id": e, "state": "off", "attributes": {}}
            for e in ("light.porch", "light.g1", "light.g2", "light.attic")
        }
        merged, rem = apply_incremental_warm_start(
            new_groups,
            ["light.attic"],
            prev_model,
            states_by_id,
            ["sensor.new_a", "sensor.new_b"],
            clamped_keys={"light.g2"},
        )
        by_name = {g.name: g for g in merged}
        # 1. Porch merged total > 0, but old_a is NOT in new phases -> no stale phase keys leaked
        self.assertGreater(by_name["light.porch"].watts_total, 60.0)
        self.assertNotIn("sensor.old_a", by_name["light.porch"].watts_by_phase)
        # 2. Group with clamped member light.g2 kept exact 50.0 W without Kalman pull toward 120 W
        self.assertAlmostEqual(by_name["light.g1+light.g2"].watts_total, 50.0, places=2)
        # 3. Attic carried forward on compatible topology with 1.15x aged variance
        attic = by_name["light.attic"]
        self.assertTrue(attic.carried_forward)
        self.assertEqual(attic.watts_by_phase, {"sensor.new_a": 60.0, "sensor.new_b": 0.0})
        self.assertEqual(attic.dominant_phases, ["A"])
        self.assertAlmostEqual(attic.watts_var or 0.0, 115.0, places=2)
        self.assertEqual(rem, [])

    def test_group_details_omitted_when_all_member_names_in_label(self) -> None:
        """2-device and 3-device groups that already display every member's full name must
        NOT populate group_details (no redundant expand button), while 'Group of N' groups must."""
        model = {
            "baseline_total": 50.0,
            "features": [
                {
                    "name": "light.bw1+light.bw2",
                    "members": ["light.bw1", "light.bw2"],
                    "area": "Bathroom West",
                    "watts_total": 77.0,
                    "brightness_members": [],
                },
                {
                    "name": "light.t1+light.t2+light.t3",
                    "members": ["light.t1", "light.t2", "light.t3"],
                    "area": "Hall",
                    "watts_total": 45.0,
                    "brightness_members": [],
                },
                {
                    "name": "light.p1+light.p2+light.p3+light.p4",
                    "members": ["light.p1", "light.p2", "light.p3", "light.p4"],
                    "area": "Living Room",
                    "watts_total": 120.0,
                    "brightness_members": [],
                },
            ],
        }
        states = {
            "light.bw1": {"state": "on", "attributes": {"friendly_name": "Bathroom West Lights"}},
            "light.bw2": {"state": "on", "attributes": {"friendly_name": "Bathroom West Strip Light"}},
            "light.t1": {"state": "on", "attributes": {"friendly_name": "Hall North"}},
            "light.t2": {"state": "on", "attributes": {"friendly_name": "Hall Center"}},
            "light.t3": {"state": "on", "attributes": {"friendly_name": "Hall South"}},
            "light.p1": {"state": "on", "attributes": {"friendly_name": "Planet Jupiter"}},
            "light.p2": {"state": "on", "attributes": {"friendly_name": "Planet Mars"}},
            "light.p3": {"state": "on", "attributes": {"friendly_name": "Planet Saturn"}},
            "light.p4": {"state": "on", "attributes": {"friendly_name": "Planet Uranus"}},
        }
        live = pnf.estimate_current_room_power(model, states)
        by_area = {c["area"]: c for c in live["active_consumers"]}
        self.assertEqual(by_area["Bathroom West"]["name"], "Bathroom West Lights & Bathroom West Strip Light")
        self.assertEqual(by_area["Bathroom West"]["group_details"], "")
        self.assertEqual(by_area["Hall"]["name"], "Hall North, Hall Center, & Hall South")
        self.assertEqual(by_area["Hall"]["group_details"], "")
        self.assertEqual(by_area["Living Room"]["name"], "Group of 4 lights")
        self.assertEqual(
            by_area["Living Room"]["group_details"],
            "Planet Jupiter, Planet Mars, Planet Saturn, Planet Uranus",
        )

    def test_ai_group_naming_prompt_parser_and_live_display_with_fallback(self) -> None:
        """1. build_group_naming_prompt puts all groups into ONE prompt with an explicit
        character limit.
        2. parse_group_naming_response parses fenced/prose JSON, enforces max_chars,
        rejects generic 'Group of N' echoes, and prevents duplicate names.
        3. estimate_current_room_power displays AI names (while keeping group_details
        expandable) and falls back cleanly when _ai_group_names is missing."""
        from custom_components.wattology.core.model import (
            build_group_naming_prompt,
            group_members_signature,
            parse_group_naming_response,
        )

        g1_members = ["light.p1", "light.p2", "light.p3", "light.p4"]
        g2_members = ["light.e1", "light.e2", "light.e3", "light.e4"]
        g3_members = ["light.x1", "light.x2", "light.x3", "light.x4"]
        sig1 = group_members_signature(g1_members)
        sig2 = group_members_signature(g2_members)
        sig3 = group_members_signature(g3_members)

        prompt = build_group_naming_prompt(
            [
                {"id": "G1", "area": "Living Room", "kind": "lights", "member_names": ["Planet Jupiter", "Planet Mars", "Window East", "Window West"]},
                {"id": "G2", "area": "Entrance", "kind": "lights", "member_names": ["Ceiling 1", "Ceiling 2", "Felt Tape 1", "Felt Tape 2"]},
            ],
            max_chars=28,
            existing_names=["Kitchen Track"],
        )
        self.assertIn("maximum 28 characters", prompt)
        self.assertIn("G1", prompt)
        self.assertIn("G2", prompt)
        self.assertIn("Kitchen Track", prompt)

        # Fenced JSON with one overlong name, one trailing count, and one 'Group of 4' echo
        raw_resp = {
            "data": (
                "Here are your concise labels:\n"
                "```json\n"
                '{"G1": "Planets & Window Chandeliers Extra Long Name", '
                '"G2": "Ceiling & Felt Tape (4)", '
                '"G3": "Group of 4 lights"}\n'
                "```"
            )
        }
        parsed = parse_group_naming_response(
            raw_resp,
            {"G1": sig1, "G2": sig2, "G3": sig3},
            max_chars=26,
        )
        self.assertIn(sig1, parsed)
        self.assertLessEqual(len(parsed[sig1]), 26)
        self.assertEqual(parsed[sig2], "Ceiling & Felt Tape")  # trailing '(4)' stripped before appending
        self.assertNotIn(sig3, parsed)  # generic "Group of 4 lights" rejected

        # Duplicate proposal rejected
        dup_parsed = parse_group_naming_response(
            {"G1": "Main Lights", "G2": "main lights"},
            {"G1": sig1, "G2": sig2},
            max_chars=26,
        )
        self.assertEqual(dup_parsed, {sig1: "Main Lights"})

        # Live display appends deterministic count '(4)' to AI name while keeping group_details expandable
        model = {
            "baseline_total": 50.0,
            "_ai_group_names": {sig1: "Planets, Windows & Art"},
            "features": [
                {"name": "g1", "members": g1_members, "area": "Living Room", "watts_total": 120.0, "brightness_members": []},
                {"name": "g2", "members": g2_members, "area": "Entrance", "watts_total": 80.0, "brightness_members": []},
            ],
        }
        states = {
            "light.p1": {"state": "on", "attributes": {"friendly_name": "Planet Jupiter"}},
            "light.p2": {"state": "on", "attributes": {"friendly_name": "Planet Mars"}},
            "light.p3": {"state": "on", "attributes": {"friendly_name": "Window East"}},
            "light.p4": {"state": "on", "attributes": {"friendly_name": "Window West"}},
            "light.e1": {"state": "on", "attributes": {"friendly_name": "Ceiling 1"}},
            "light.e2": {"state": "on", "attributes": {"friendly_name": "Ceiling 2"}},
            "light.e3": {"state": "on", "attributes": {"friendly_name": "Felt Tape 1"}},
            "light.e4": {"state": "on", "attributes": {"friendly_name": "Felt Tape 2"}},
        }
        live = pnf.estimate_current_room_power(model, states)
        by_area = {c["area"]: c for c in live["active_consumers"]}
        self.assertEqual(by_area["Living Room"]["name"], "Planets, Windows & Art (4)")
        self.assertIn("Planet Jupiter", by_area["Living Room"]["group_details"])
        # Unnamed group falls back to "Group of 4 lights"
        self.assertEqual(by_area["Entrance"]["name"], "Group of 4 lights")

        # Group with 5 entity IDs but only 3 unique friendly names renders directly (non-expandable)
        model_dup = {
            "baseline_total": 10.0,
            "features": [{
                "name": "g_kitchen",
                "members": ["light.bar", "switch.bar", "light.ilism", "switch.ilism", "light.pop"],
                "area": "Kitchen",
                "watts_total": 30.0,
                "brightness_members": [],
            }],
        }
        states_dup = {
            "light.bar": {"state": "on", "attributes": {"friendly_name": "Bar Light"}},
            "switch.bar": {"state": "on", "attributes": {"friendly_name": "Bar Light"}},
            "light.ilism": {"state": "on", "attributes": {"friendly_name": "ILISM"}},
            "switch.ilism": {"state": "on", "attributes": {"friendly_name": "ILISM"}},
            "light.pop": {"state": "on", "attributes": {"friendly_name": "Pop Remix"}},
        }
        live_dup = pnf.estimate_current_room_power(model_dup, states_dup)
        self.assertEqual(live_dup["active_consumers"][0]["name"], "Bar Light, ILISM, & Pop Remix")
        self.assertEqual(live_dup["active_consumers"][0]["group_details"], "")

    def test_thermostatic_switch_detection_and_episode_averaging(self) -> None:
        """Internally thermostated switches (e.g. coffee machine: 1400W peak heat-up,
        ~30% duty cycle -> ~420W avg) are detected via ON/OFF asymmetry and averaged
        with local per-episode baselines + dt weighting, while steady loads stay untouched."""
        # Build 6 days of 3-phase timestamps (1-minute grid = 8640 rows)
        # Coffee machine (Phase A): 6 morning 2h episodes (7:00-9:00),
        #   first 12 min heating (1400 W), then cycling 3 min ON / 9 min OFF (overall 30% duty = 420 W).
        #   On 1 of 6 episodes, heating happens to be active at turn-OFF; on 5 of 6 it is idle at turn-OFF.
        #   Diurnal background rises +250 W during daytime (proving local pre/post baseline works!).
        #   Episode 3 also has an unmonitored 2200 W oven for 20 min (proving outlier robustness!).
        # Steady water pump (Phase B): 800 W whenever ON (6 episodes of 30 min).
        # Steady garage light (Phase C): 120 W whenever ON (10 episodes of 45 min).
        n_mins = 6 * 24 * 60
        ts = np.arange(n_mins, dtype=float) * 60.0
        n = len(ts)
        x_coffee = np.zeros(n, dtype=float)
        p_coffee_actual = np.zeros(n, dtype=float)
        x_pump = np.zeros(n, dtype=float)
        x_light = np.zeros(n, dtype=float)

        for day in range(6):
            d0 = day * 1440
            # Coffee machine ON 07:00-09:00 (120 min)
            c_start = d0 + 7 * 60
            c_end = c_start + 120
            x_coffee[c_start:c_end] = 1.0
            for m in range(120):
                # First 12 min heat-up, then 12 min idle / 3 min reheat -> 36/120 = 30% duty (idle at turn-OFF!)
                if m < 12 or (m >= 24 and ((m - 24) % 15) < 3 and m < 114):
                    p_coffee_actual[c_start + m] = 1400.0
            if day == 5:
                # One episode happens to be heating right at turn-OFF
                p_coffee_actual[c_end - 3 : c_end] = 1400.0

            # Steady water pump ON 13:00-13:30 (30 min, 800 W continuously)
            p_start = d0 + 13 * 60
            x_pump[p_start : p_start + 30] = 1.0

            # Steady garage light ON 19:00-19:45 and 21:00-21:45 (120 W continuously)
            x_light[d0 + 19 * 60 : d0 + 19 * 60 + 45] = 1.0
            x_light[d0 + 21 * 60 : d0 + 21 * 60 + 45] = 1.0

        # Smooth diurnal baseline on Phase A: 150 W at night, +250 W during morning/daytime
        hour_of_day = (ts / 3600.0) % 24.0
        bg_a = 150.0 + 250.0 * np.clip(np.sin(np.pi * (hour_of_day - 4.0) / 16.0), 0.0, 1.0)
        bg_b = np.full(n, 120.0)
        bg_c = np.full(n, 130.0)

        # Unmonitored 2200 W oven on Phase A during episode 3 (day=2, 07:40-08:00)
        oven = np.zeros(n, dtype=float)
        oven[2 * 1440 + 7 * 60 + 40 : 2 * 1440 + 8 * 60] = 2200.0

        y_pa = bg_a + p_coffee_actual + oven
        y_pb = bg_b + 800.0 * x_pump
        y_pc = bg_c + 120.0 * x_light
        y_tot = y_pa + y_pb + y_pc

        X_feat = np.column_stack([x_coffee, x_pump, x_light])
        groups = [
            pnf.FeatureGroup(name="switch.coffee_machine", members=["switch.coffee_machine"], area="Kitchen"),
            pnf.FeatureGroup(name="switch.water_pump", members=["switch.water_pump"], area="Garden"),
            pnf.FeatureGroup(name="light.garage", members=["light.garage"], area="Garage"),
        ]
        fit = pnf.fit_nnls_model(
            X_feat,
            groups,
            {"sensor.pa": y_pa, "sensor.pb": y_pb, "sensor.pc": y_pc},
            y_tot,
            ["sensor.pa", "sensor.pb", "sensor.pc"],
            timestamps=ts,
            regression="delta",
            test_fraction=0.2,
        )
        by_name = {g.name: g for g in groups}

        # Coffee machine: detected as thermostatic, peak ~1400 W, averaged ~350 W (true duty 30/120 = 25%)
        coffee = by_name["switch.coffee_machine"]
        self.assertTrue(coffee.thermostatic)
        self.assertEqual(coffee.model_type, "thermostatic")
        self.assertIsNotNone(coffee.peak_watts)
        self.assertAlmostEqual(coffee.peak_watts, 1400.0, delta=60.0)
        self.assertAlmostEqual(coffee.watts_total, 350.0, delta=25.0)
        self.assertAlmostEqual(coffee.duty_cycle, 0.25, delta=0.03)
        self.assertAlmostEqual(coffee.watts_by_phase["sensor.pa"], coffee.watts_total, delta=5.0)

        # Case B: Even if the coffee machine is ALWAYS turned off right after a brew (so turn-OFF
        # drop == 1400 W on 100% of episodes!), sustained intra-episode cycling still detects it!
        p_coffee_brew_off = p_coffee_actual.copy()
        for day in range(6):
            c_end = day * 1440 + 7 * 60 + 120
            p_coffee_brew_off[c_end - 3 : c_end] = 1400.0  # 33/120 = 27.5% -> 385 W
        y_pa_b = bg_a + p_coffee_brew_off
        groups_b = [
            pnf.FeatureGroup(name="switch.coffee_machine", members=["switch.coffee_machine"], area="Kitchen"),
            pnf.FeatureGroup(name="switch.water_pump", members=["switch.water_pump"], area="Garden"),
            pnf.FeatureGroup(name="light.garage", members=["light.garage"], area="Garage"),
        ]
        pnf.fit_nnls_model(
            X_feat,
            groups_b,
            {"sensor.pa": y_pa_b, "sensor.pb": y_pb, "sensor.pc": y_pc},
            y_pa_b + y_pb + y_pc,
            ["sensor.pa", "sensor.pb", "sensor.pc"],
            timestamps=ts,
            regression="delta",
            test_fraction=0.2,
        )
        coffee_b = {g.name: g for g in groups_b}["switch.coffee_machine"]
        self.assertTrue(coffee_b.thermostatic)
        self.assertAlmostEqual(coffee_b.watts_total, 385.0, delta=30.0)

        # Steady water pump and garage light: untouched, NOT flagged as thermostatic
        pump = by_name["switch.water_pump"]
        self.assertFalse(pump.thermostatic)
        self.assertEqual(pump.model_type, "binary")
        self.assertAlmostEqual(pump.watts_total, 800.0, delta=15.0)

        garage = by_name["light.garage"]
        self.assertFalse(garage.thermostatic)
        self.assertEqual(garage.model_type, "binary")
        self.assertAlmostEqual(garage.watts_total, 120.0, delta=10.0)

        # Single-meter mode + report-on-change irregular sampling (dense during heating, sparse during idle)
        # 4 episodes of 60 min each: 12 min heating (1400 W, sampled every 10s = 72 pts),
        # 48 min idle (0 W, sampled every 600s = 5 pts) -> true dt-weighted avg = 280 W!
        t_irreg: list[float] = []
        x_irreg: list[float] = []
        y_irreg: list[float] = []
        for ep in range(4):
            base_t = ep * 7200.0
            # Pre-ON baseline (10 min at 300 W)
            for dt_s in range(0, 600, 60):
                t_irreg.append(base_t + dt_s)
                x_irreg.append(0.0)
                y_irreg.append(300.0)
            # 12 min heating (dense: every 10s)
            on_t = base_t + 600.0
            for dt_s in range(0, 720, 10):
                t_irreg.append(on_t + dt_s)
                x_irreg.append(1.0)
                y_irreg.append(300.0 + 1400.0)
            # 48 min idle (sparse: every 600s)
            for dt_s in range(720, 3600, 600):
                t_irreg.append(on_t + dt_s)
                x_irreg.append(1.0)
                y_irreg.append(300.0)
            # Post-OFF baseline (10 min at 300 W)
            off_t = on_t + 3600.0
            for dt_s in range(0, 600, 60):
                t_irreg.append(off_t + dt_s)
                x_irreg.append(0.0)
                y_irreg.append(300.0)

        groups_sm = [
            pnf.FeatureGroup(name="switch.espresso", members=["switch.espresso"], area="Kitchen"),
        ]
        pnf.fit_nnls_model(
            np.asarray(x_irreg, dtype=float)[:, None],
            groups_sm,
            {},
            np.asarray(y_irreg, dtype=float),
            [],
            timestamps=np.asarray(t_irreg, dtype=float),
            regression="delta",
            test_fraction=0.0,
        )
        esp = groups_sm[0]
        self.assertTrue(esp.thermostatic)
        self.assertAlmostEqual(esp.peak_watts, 1400.0, delta=30.0)
        # Unweighted sample average would be >1300 W; dt-weighted must be ~280 W (12/60 * 1400)
        self.assertAlmostEqual(esp.watts_total, 280.0, delta=25.0)

        # Case C: Stage 1 Tukey IRLS collapses w_delta to ~0 W because 100% of turn-OFFs are
        # rock-steady idle (0 W, low variance) while turn-ONs have boiler ramp-up noise (+1400 W).
        # Must STILL detect thermostatic and recover ~350 W on Phase A (NOT leave it at 0 W!).
        from unittest.mock import patch as _patch
        from custom_components.wattology.core import model as _model_mod
        p_noisy_on = np.zeros(n, dtype=float)
        for day in range(6):
            c_start = day * 1440 + 7 * 60
            for m in range(120):
                if m < 12 or (m >= 24 and ((m - 24) % 15) < 3 and m < 114):
                    p_noisy_on[c_start + m] = 1400.0
            # Inject ramp-up jitter right after turn-ON (raises post-ON plateau variance so
            # inverse-variance weighting favors the rock-steady 0 W turn-OFFs in Stage 1!)
            p_noisy_on[c_start] = 1150.0
            p_noisy_on[c_start + 1] = 1650.0
            p_noisy_on[c_start + 2] = 1400.0
        y_pa_c = np.full(n, 150.0) + p_noisy_on
        groups_c_raw = [
            pnf.FeatureGroup(name="switch.coffee_machine", members=["switch.coffee_machine"], area="Kitchen"),
            pnf.FeatureGroup(name="switch.water_pump", members=["switch.water_pump"], area="Garden"),
            pnf.FeatureGroup(name="light.garage", members=["light.garage"], area="Garage"),
        ]
        with _patch.object(_model_mod, "_refine_thermostatic_loads", return_value={}):
            pnf.fit_nnls_model(
                X_feat, groups_c_raw, {"sensor.pa": y_pa_c, "sensor.pb": y_pb, "sensor.pc": y_pc},
                y_pa_c + y_pb + y_pc, ["sensor.pa", "sensor.pb", "sensor.pc"],
                timestamps=ts, regression="delta", test_fraction=0.0,
            )
        # Confirm Stage 1 alone actually collapsed to <100 W!
        self.assertLess(groups_c_raw[0].watts_total, 100.0)

        groups_c_fixed = [
            pnf.FeatureGroup(name="switch.coffee_machine", members=["switch.coffee_machine"], area="Kitchen"),
            pnf.FeatureGroup(name="switch.water_pump", members=["switch.water_pump"], area="Garden"),
            pnf.FeatureGroup(name="light.garage", members=["light.garage"], area="Garage"),
        ]
        pnf.fit_nnls_model(
            X_feat, groups_c_fixed, {"sensor.pa": y_pa_c, "sensor.pb": y_pb, "sensor.pc": y_pc},
            y_pa_c + y_pb + y_pc, ["sensor.pa", "sensor.pb", "sensor.pc"],
            timestamps=ts, regression="delta", test_fraction=0.0,
        )
        coffee_c = groups_c_fixed[0]
        self.assertTrue(coffee_c.thermostatic)
        self.assertAlmostEqual(coffee_c.peak_watts, 1400.0, delta=80.0)
        self.assertAlmostEqual(coffee_c.watts_total, 350.0, delta=30.0)
        self.assertAlmostEqual(coffee_c.watts_by_phase["sensor.pa"], coffee_c.watts_total, delta=5.0)
        self.assertAlmostEqual(coffee_c.watts_by_phase["sensor.pb"], 0.0, delta=1.0)

        # Case D: Quiet rolling window (<6 transitions) in apply_incremental_warm_start preserves
        # previously learned thermostatic average instead of blending in a raw peak step.
        prev_model = {
            "features": [{
                "name": "switch.coffee_machine",
                "members": ["switch.coffee_machine"],
                "area": "Kitchen",
                "watts_total": 350.0,
                "watts_by_phase": {"sensor.pa": 350.0, "sensor.pb": 0.0, "sensor.pc": 0.0},
                "dominant_phases": ["A"],
                "watts_var": 225.0,
                "transition_count": 12,
                "thermostatic": True,
                "peak_watts": 1400.0,
                "duty_cycle": 0.25,
                "model_type": "thermostatic",
            }]
        }
        new_quiet = [pnf.FeatureGroup(
            name="switch.coffee_machine",
            members=["switch.coffee_machine"],
            area="Kitchen",
            watts_total=1380.0,
            watts_by_phase={"sensor.pa": 1380.0, "sensor.pb": 0.0, "sensor.pc": 0.0},
            watts_var=100.0,
            transition_count=2,
        )]
        merged, _ = _model_mod.apply_incremental_warm_start(
            new_quiet, [], prev_model,
            states_by_id={"switch.coffee_machine": {"entity_id": "switch.coffee_machine"}},
            phase_sensors=["sensor.pa", "sensor.pb", "sensor.pc"],
        )
        self.assertTrue(merged[0].thermostatic)
        self.assertAlmostEqual(merged[0].watts_total, 350.0, delta=1.0)
        self.assertEqual(merged[0].peak_watts, 1400.0)

    def test_post_fit_dark_load_test_evaluation_improves_r2_without_altering_ha_weights(self) -> None:
        """Configured Unmetered Appliances (dark_loads) improve held-out test R² & MAE
        via post-fit residual matching while leaving HA device weights and baseline bit-for-bit identical."""
        n = 2000
        ts = np.arange(n, dtype=float) * 60.0
        x_light = np.zeros(n, dtype=float)
        p_micro = np.zeros(n, dtype=float)

        for i in range(0, n, 120):
            x_light[i + 10 : min(n, i + 55)] = 1.0
        for i in range(0, n, 100):
            p_micro[i + 60 : min(n, i + 75)] = 1800.0

        y_pa = 120.0 + 100.0 * x_light
        y_pb = 80.0 + p_micro
        y_tot = y_pa + y_pb
        X_feat = x_light[:, None]

        g_ha_only = [pnf.FeatureGroup(name="light.kitchen", members=["light.kitchen"], area="Kitchen")]
        fit_ha = pnf.fit_nnls_model(
            X_feat, g_ha_only, {"sensor.pa": y_pa, "sensor.pb": y_pb}, y_tot,
            ["sensor.pa", "sensor.pb"], timestamps=ts, regression="delta", test_fraction=0.2,
        )

        g_with_dark = [pnf.FeatureGroup(name="light.kitchen", members=["light.kitchen"], area="Kitchen")]
        dark_cfg = [{"name": "Microwave", "area": "Kitchen", "watts_total": 1800.0, "phases": ["sensor.pb"]}]
        fit_dark = pnf.fit_nnls_model(
            X_feat, g_with_dark, {"sensor.pa": y_pa, "sensor.pb": y_pb}, y_tot,
            ["sensor.pa", "sensor.pb"], timestamps=ts, regression="delta", test_fraction=0.2,
            dark_loads=dark_cfg,
        )

        # HA device weights and baseline must be bit-for-bit identical (zero side effects!)
        self.assertEqual(g_with_dark[0].watts_total, g_ha_only[0].watts_total)
        self.assertAlmostEqual(g_with_dark[0].watts_total, 100.0, delta=2.0)
        self.assertEqual(fit_dark["baseline_total"], fit_ha["baseline_total"])

        # HA-only test metrics preserved transparently under `test_ha_only`
        ha_test = fit_ha["total_metrics_sum_of_phases"]["test"]
        dark_test = fit_dark["total_metrics_sum_of_phases"]["test"]
        self.assertEqual(fit_dark["total_metrics_sum_of_phases"]["test_ha_only"], ha_test)

        # Post-fit dark-load evaluation dramatically improves R² and MAE
        self.assertLess(ha_test["r2"], 0.20)
        self.assertGreater(dark_test["r2"], 0.98)
        self.assertLess(dark_test["mae_w"], 5.0)
        self.assertEqual(fit_dark["dark_loads_evaluated"], 1)
        self.assertGreater(fit_dark["dark_test_active_fraction"], 0.05)

    def test_estimate_sensor_period_distinguishes_fast_and_slow_meters(self) -> None:
        """25th-percentile cadence estimator separates fast deadband-thinned meters from 15s/60s meters."""
        from custom_components.wattology.core import model as _model_mod

        # Fast 1-2s local clamp with occasional 5-min quiet heartbeats
        t_fast = []
        t = 0.0
        for burst in range(5):
            for _ in range(10):
                t += 2.0
                t_fast.append(t)
            t += 300.0
            t_fast.append(t)
        p_fast = _model_mod.estimate_sensor_period_s(np.array(t_fast, dtype=float))
        self.assertAlmostEqual(p_fast, 2.0, delta=0.5)

        # 15s P1 meter
        t_15 = np.arange(0.0, 15.0 * 40, 15.0)
        self.assertAlmostEqual(_model_mod.estimate_sensor_period_s(t_15), 15.0, delta=0.5)

        # 60s Emporia Vue 1MIN meter
        t_60 = np.arange(0.0, 60.0 * 40, 60.0)
        self.assertAlmostEqual(_model_mod.estimate_sensor_period_s(t_60), 60.0, delta=0.5)

    def test_build_event_dataset_and_transition_dataset_adapt_to_60s_meter(self) -> None:
        """A 60s-reporting meter scales guard_seconds and look_window_s automatically."""
        from custom_components.wattology.core import model as _model_mod

        base_dt = dt.datetime(2026, 6, 1, 12, 0, 0, tzinfo=dt.timezone.utc)

        def _iso(sec: float) -> str:
            return (base_dt + dt.timedelta(seconds=sec)).isoformat()

        # Light toggles ON at t=140, 740, 1340, 1940 (20s after a 60s meter tick)
        # and OFF at t=440, 1040, 1640, 2240. Meter reports 1-minute averages at
        # t=0, 60, 120, ... (like Emporia Vue 1MIN), so the tick immediately after
        # a mid-minute toggle (at t=180, 40s after toggle) is a partial average!
        light_rows = [{"entity_id": "light.hall", "state": "off", "last_changed": _iso(0.0)}]
        on_intervals = [(140.0, 440.0), (740.0, 1040.0), (1340.0, 1640.0), (1940.0, 2240.0)]
        for t_on, t_off in on_intervals:
            light_rows.append({"entity_id": "light.hall", "state": "on", "last_changed": _iso(t_on)})
            light_rows.append({"entity_id": "light.hall", "state": "off", "last_changed": _iso(t_off)})

        tot_rows = []
        for s in range(0, 2641, 60):
            ov = sum(max(0.0, min(float(s), b) - max(s - 60.0, a)) for a, b in on_intervals)
            w = 300.0 + 120.0 * (ov / 60.0)
            tot_rows.append({
                "entity_id": "sensor.total_1min",
                "state": f"{w:.2f}",
                "last_changed": _iso(float(s)),
                "attributes": {"unit_of_measurement": "W"},
            })

        history = {"sensor.total_1min": tot_rows, "light.hall": light_rows}
        ts, X, y_ph, y_tot, stats, metered_p = _model_mod.build_event_dataset(
            history, ["light.hall"], "sensor.total_1min", [], guard_seconds=15.0
        )
        # Every retained sample must be self-consistent (partial-average bucket at +40s dropped!)
        expected = 300.0 + 120.0 * X[:, 0]
        self.assertLess(float(np.max(np.abs(y_tot - expected))), 1.0)
        self.assertGreaterEqual(stats["meter_period_s"], 55.0)
        self.assertGreaterEqual(stats["effective_guard_s"], 45.0)

        # Transition dataset automatically adapts group/look windows from `ts` cadence and recovers +120 W cleanly
        dX, dy_ph, dy_tot, _d_metered, d_ts = _model_mod.build_transition_dataset(
            ts, X, y_ph, y_tot, metered_p, [], return_timestamps=True
        )
        self.assertGreaterEqual(len(d_ts), 4)
        g = [pnf.FeatureGroup(name="light.hall", members=["light.hall"], area="Hall")]
        pnf.fit_nnls_model(
            X, g, y_ph, y_tot, [], timestamps=ts, regression="delta", test_fraction=0.0
        )
        self.assertAlmostEqual(g[0].watts_total, 120.0, delta=5.0)

    def test_adaptive_timing_measures_period_before_downsampling(self) -> None:
        """Issue #1: 1s meters that trigger downsampling must keep raw 1s cadence, guard, and 0.5s phase skew."""
        from custom_components.wattology.core import model as _model_mod

        base_dt = dt.datetime(2026, 6, 1, 12, 0, 0, tzinfo=dt.timezone.utc)

        def _iso(sec: float) -> str:
            return (base_dt + dt.timedelta(seconds=sec)).isoformat()

        # 1s meter with 1,200 samples; max_rows=50 forces downsample_stride=24.
        # Phase value equals exact timestamp index so any future lookahead >0.5s is immediately visible.
        tot_rows = []
        ph_rows = []
        for s in range(1200):
            ts_str = _iso(float(s))
            tot_rows.append({
                "entity_id": "sensor.total_1s",
                "state": str(100 + s),
                "last_changed": ts_str,
                "attributes": {"unit_of_measurement": "W"},
            })
            ph_rows.append({
                "entity_id": "sensor.phase_a_1s",
                "state": str(100 + s),
                "last_changed": ts_str,
                "attributes": {"unit_of_measurement": "W"},
            })
        # Light toggles at t=240 (one stride boundary); t=240..243 should be guarded (4s),
        # while t=264 (24s later) is kept and must align to phase reading at t=264 (not t=266).
        light_rows = [
            {"entity_id": "light.hall", "state": "off", "last_changed": _iso(0.0)},
            {"entity_id": "light.hall", "state": "on", "last_changed": _iso(240.0)},
            {"entity_id": "light.hall", "state": "off", "last_changed": _iso(480.0)},
        ]
        history = {
            "sensor.total_1s": tot_rows,
            "sensor.phase_a_1s": ph_rows,
            "light.hall": light_rows,
        }
        ts, _X, y_ph, y_tot, stats, _m = _model_mod.build_event_dataset(
            history,
            ["light.hall"],
            "sensor.total_1s",
            ["sensor.phase_a_1s"],
            guard_seconds=4.0,
            max_rows=50,
        )
        self.assertEqual(stats["downsample_stride"], 24)
        self.assertAlmostEqual(stats["meter_period_s"], 1.0, delta=0.1)
        self.assertAlmostEqual(stats["effective_guard_s"], 4.0, delta=0.1)
        self.assertAlmostEqual(stats["phase_skew_s"], 0.5, delta=0.01)
        # Every aligned phase sample must match its exact same-second total sample (no +2s skew!)
        np.testing.assert_allclose(y_ph["sensor.phase_a_1s"], y_tot, atol=1e-9)
        self.assertGreater(len(ts), 40)

    def test_delayed_start_and_ramping_compressor_recovered_on_quiet_phase(self) -> None:
        """A ramping inverter A/C with 25-55s compressor lag is recovered on its true phase despite noisy sibling phases."""
        rng = np.random.default_rng(123)
        dt_s = 2.0
        n = 1200  # 40 minutes at 2s cadence
        ts = np.arange(n, dtype=float) * dt_s

        x_ac = np.zeros(n, dtype=float)
        p_ac = np.zeros(n, dtype=float)
        # 5 cycles: 3 min ON / 3 min OFF, with 25-55s compressor startup & shutdown lag + 60s half-power ramp
        t_cur = 240.0
        for _ in range(5):
            t_on, t_off = t_cur, t_cur + 180.0
            x_ac[(ts >= t_on) & (ts < t_off)] = 1.0
            start = t_on + float(rng.uniform(25.0, 55.0))
            end = t_off + float(rng.uniform(25.0, 55.0))
            p_ac[(ts >= start) & (ts < min(start + 60.0, end))] += 170.0
            p_ac[(ts >= start + 60.0) & (ts < end)] += 340.0
            t_cur += 360.0

        y_a = 1400.0 + rng.normal(0.0, 25.0, n)
        y_b = 150.0 + rng.normal(0.0, 4.0, n) + p_ac
        y_c = 1200.0 + rng.normal(0.0, 25.0, n)
        # Unrelated heavy 300-1500W loads on phases A and C
        for _ in range(12):
            s_a = float(rng.uniform(0.0, ts[-1] - 180.0))
            y_a[(ts >= s_a) & (ts < s_a + float(rng.uniform(60.0, 180.0)))] += float(rng.uniform(300.0, 1500.0))
            s_c = float(rng.uniform(0.0, ts[-1] - 180.0))
            y_c[(ts >= s_c) & (ts < s_c + float(rng.uniform(60.0, 180.0)))] += float(rng.uniform(300.0, 1500.0))

        y_ph = {"sensor.phase_a": y_a, "sensor.phase_b": y_b, "sensor.phase_c": y_c}
        y_tot = y_a + y_b + y_c
        g = [pnf.FeatureGroup(name="switch.office_air_conditioner", members=["switch.office_air_conditioner"], area="Office")]
        pnf.fit_nnls_model(
            x_ac[:, None], g, y_ph, y_tot, ["sensor.phase_a", "sensor.phase_b", "sensor.phase_c"],
            timestamps=ts, regression="delta", test_fraction=0.0,
        )
        # Settled running average across the ramp is ~280-320 W; Phase B only!
        self.assertGreaterEqual(g[0].watts_total, 240.0)
        self.assertLessEqual(g[0].watts_total, 360.0)
        self.assertEqual(g[0].dominant_phases, ["B"])

    def test_delayed_start_switch_ignores_dummy_switches_and_preserves_instant_switches(self) -> None:
        """Delayed-start pass recovers a 50s-delayed compressor while leaving instant switches exact and dummy switches at 0 W."""
        rng = np.random.default_rng(42)
        dt_s = 10.0
        n = 720  # 2 hours at 10s cadence
        ts = np.arange(n, dtype=float) * dt_s

        x_inst = np.zeros(n, dtype=float)
        x_delay = np.zeros(n, dtype=float)
        x_dummy = np.zeros(n, dtype=float)
        p_delay = np.zeros(n, dtype=float)

        for k in range(5):
            # Instant 1000W heater: 4 min ON
            t0 = 300.0 + k * 1300.0
            x_inst[(ts >= t0) & (ts < t0 + 240.0)] = 1.0
            # Delayed 800W compressor: starts 50s after switch ON, stops 30s after OFF
            t1 = 700.0 + k * 1300.0
            x_delay[(ts >= t1) & (ts < t1 + 240.0)] = 1.0
            p_delay[(ts >= t1 + 50.0) & (ts < t1 + 270.0)] = 800.0
            # Dummy 0W switch: toggles 5 times with no real load
            t2 = 1050.0 + k * 1300.0
            x_dummy[(ts >= t2) & (ts < t2 + 180.0)] = 1.0

        y_pa = 200.0 + 1000.0 * x_inst + p_delay + rng.normal(0.0, 3.0, n)
        y_pb = 150.0 + rng.normal(0.0, 3.0, n)
        # Inject one random unmonitored 600W burst overlapping dummy episode 0 only (should NOT trigger dummy!)
        y_pb[(ts >= 1100.0) & (ts < 1200.0)] += 600.0

        X = np.column_stack([x_inst, x_delay, x_dummy])
        groups = [
            pnf.FeatureGroup(name="switch.instant_heater", members=["switch.instant_heater"], area="Garage"),
            pnf.FeatureGroup(name="switch.garage_compressor", members=["switch.garage_compressor"], area="Garage"),
            pnf.FeatureGroup(name="switch.dummy_flag", members=["switch.dummy_flag"], area="Office"),
        ]
        pnf.fit_nnls_model(
            X, groups, {"sensor.phase_a": y_pa, "sensor.phase_b": y_pb}, y_pa + y_pb,
            ["sensor.phase_a", "sensor.phase_b"], timestamps=ts, regression="delta", test_fraction=0.0,
        )
        self.assertAlmostEqual(groups[0].watts_total, 1000.0, delta=15.0)
        self.assertGreaterEqual(groups[1].watts_total, 740.0)
        self.assertLessEqual(groups[1].watts_total, 850.0)
        self.assertEqual(groups[1].dominant_phases, ["A"])
        self.assertLess(groups[2].watts_total, 25.0)

    def test_climate_hvac_action_training_and_live_evaluation(self) -> None:
        """climate.* thermostats must track active hvac_action (heating/cooling) in training, ha_native trimming, and live eval."""
        from custom_components.wattology.core import model as _model_mod
        from custom_components.wattology.ha_native import _trim_control_row

        # 1. _trim_control_row preserves hvac_action for climate.* and strips unrelated attrs
        trimmed = _trim_control_row(
            {
                "state": "heat",
                "last_updated": "2026-06-01T12:00:00+00:00",
                "attributes": {"hvac_action": "heating", "current_temperature": 20.5},
            },
            keep_brightness=False,
            keep_hvac_action=True,
        )
        self.assertEqual(trimmed["attributes"], {"hvac_action": "heating"})

        # 2. _state_to_feature uses hvac_action when present, and falls back to mode != off/idle when absent
        self.assertEqual(_model_mod._state_to_feature("climate.furnace", {"state": "heat", "attributes": {"hvac_action": "heating"}}), 1.0)
        self.assertEqual(_model_mod._state_to_feature("climate.furnace", {"state": "heat", "attributes": {"hvac_action": "idle"}}), 0.0)
        self.assertEqual(_model_mod._state_to_feature("climate.simple", {"state": "heat"}), 1.0)
        self.assertEqual(_model_mod._state_to_feature("climate.simple", {"state": "off"}), 0.0)

        # 3. Full training + live evaluation recovers 4500 W HVAC load while state stays 'heat'
        base_dt = dt.datetime(2026, 6, 1, 12, 0, 0, tzinfo=dt.timezone.utc)

        def _iso(sec: float) -> str:
            return (base_dt + dt.timedelta(seconds=sec)).isoformat()

        hvac_on = [(60, 240), (420, 600), (780, 960), (1140, 1320)]
        clim_rows = [{"entity_id": "climate.main", "state": "heat", "last_changed": _iso(0), "attributes": {"hvac_action": "idle"}}]
        for a, b in hvac_on:
            clim_rows.append({"entity_id": "climate.main", "state": "heat", "last_changed": _iso(a), "attributes": {"hvac_action": "heating"}})
            clim_rows.append({"entity_id": "climate.main", "state": "heat", "last_changed": _iso(b), "attributes": {"hvac_action": "idle"}})

        tot_rows = []
        for s in range(0, 1500, 10):
            active = any(a <= s < b for a, b in hvac_on)
            w = 500.0 + (4500.0 if active else 0.0)
            tot_rows.append({"entity_id": "sensor.tot", "state": f"{w:.1f}", "last_changed": _iso(s), "attributes": {"unit_of_measurement": "W"}})

        ts, X, y_ph, y_tot, _stats, _m = _model_mod.build_event_dataset(
            {"sensor.tot": tot_rows, "climate.main": clim_rows},
            ["climate.main"],
            "sensor.tot",
            [],
            guard_seconds=5.0,
        )
        g = [pnf.FeatureGroup(name="climate.main", members=["climate.main"], area="Hall")]
        pnf.fit_nnls_model(X, g, y_ph, y_tot, [], timestamps=ts, regression="delta", test_fraction=0.0)
        self.assertAlmostEqual(g[0].watts_total, 4500.0, delta=50.0)

        model = {
            "total_sensor": "sensor.tot",
            "phase_sensors": [],
            "baseline_total": 500.0,
            "baseline_by_phase": {},
            "features": [{"name": "climate.main", "members": ["climate.main"], "area": "Hall", "watts_total": 4500.0, "watts_by_phase": {}}],
            "metered_consumers": [],
        }
        live_heat = _model_mod.estimate_current_room_power(
            model,
            {
                "sensor.tot": {"state": "5000", "attributes": {"unit_of_measurement": "W"}},
                "climate.main": {"state": "heat", "attributes": {"hvac_action": "heating"}},
            },
        )
        live_idle = _model_mod.estimate_current_room_power(
            model,
            {
                "sensor.tot": {"state": "500", "attributes": {"unit_of_measurement": "W"}},
                "climate.main": {"state": "heat", "attributes": {"hvac_action": "idle"}},
            },
        )
        self.assertAlmostEqual(live_heat["rooms"]["Hall"], 4500.0, delta=1.0)
        self.assertAlmostEqual(live_idle["rooms"].get("Hall", 0.0), 0.0, delta=1.0)

    def test_single_sample_plateau_noise_scales_with_channel_spread_and_60s_guard_cap(self) -> None:
        """Single-sample plateaus must not get tiny hardcoded 15 W spread on noisy meters, and 120s-polled meters cap guard at 60s."""
        from custom_components.wattology.core import model as _model_mod

        base_dt = dt.datetime(2026, 6, 1, 12, 0, 0, tzinfo=dt.timezone.utc)

        def _iso(sec: float) -> str:
            return (base_dt + dt.timedelta(seconds=sec)).isoformat()

        # 120s-polled 1-minute average meter (e.g., Vue Utility Connect) -> effective_guard_s stays capped at 60s
        tot_rows = [
            {"entity_id": "sensor.vue_2min", "state": "1000.0", "last_changed": _iso(float(s)), "attributes": {"unit_of_measurement": "W"}}
            for s in range(0, 120 * 30, 120)
        ]
        sw_rows = [
            {"entity_id": "switch.a", "state": "off", "last_changed": _iso(0.0)},
            {"entity_id": "switch.a", "state": "on", "last_changed": _iso(300.0)},
        ]
        _, _, _, _, stats, _ = _model_mod.build_event_dataset(
            {"sensor.vue_2min": tot_rows, "switch.a": sw_rows},
            ["switch.a"],
            "sensor.vue_2min",
            [],
            guard_seconds=4.0,
        )
        self.assertAlmostEqual(stats["meter_period_s"], 120.0, delta=1.0)
        self.assertAlmostEqual(stats["effective_guard_s"], 60.0, delta=1.0)

        # Noisy multi-sample plateaus (spread ~200 W) vs a 1-sample plateau: 1-sample noise_var must be >= multi-sample median!
        t = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=float)
        X = np.array([[0], [0], [0], [1], [1], [1], [1], [0], [1], [1], [1]], dtype=float)
        y = np.array([1000, 1200, 800, 2000, 2250, 1750, 2000, 900, 2100, 1900, 2300], dtype=float)
        _dX, _dph, _dtot, _dm, _nph, ntot = _model_mod.build_transition_dataset(
            t, X, {}, y, {}, [], look_window_s=35.0, group_window_s=5.0, return_noise=True
        )
        self.assertGreaterEqual(len(ntot), 3)
        self.assertGreater(float(np.max(ntot)), 40000.0)


if __name__ == "__main__":
    unittest.main()

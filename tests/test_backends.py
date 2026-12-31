#!/usr/bin/env python3
"""Unit tests for wattology.backends (HAInterface, ModelStore, PowerEstimator)."""

from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

import numpy as np

import wattology as pe


class FakeHAInterface(pe.HAInterface):
    """Pure in-memory HA backend for offline testing of PowerEstimator."""

    def __init__(
        self,
        states: list[dict[str, Any]],
        area_map: dict[str, str],
        device_map: dict[str, str],
        history: dict[str, list[dict[str, Any]]],
    ):
        self._states = states
        self._area_map = area_map
        self._device_map = device_map
        self._history = history
        self.synced_models: list[dict[str, Any]] = []
        self.history_calls: list[list[str]] = []

    def get_states(self) -> list[dict[str, Any]]:
        return self._states

    def get_area_map(self) -> dict[str, str]:
        return self._area_map

    def get_device_map(self) -> dict[str, str]:
        return self._device_map

    def get_history(
        self,
        entity_ids: list[str],
        start: dt.datetime,
        end: dt.datetime,
        progress_cb: Callable[[int, int, bool], None] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        self.history_calls.append(list(entity_ids))
        return {eid: self._history.get(eid, []) for eid in entity_ids}

    def sync_sensors(self, model: dict[str, Any], dry_run: bool = False) -> dict[str, list[str]]:
        self.synced_models.append(model)
        return {"created": ["sensor.kitchen_estimated_power"], "updated": []}


class TestBackends(unittest.TestCase):
    def test_json_file_and_memory_model_stores(self) -> None:
        mem = pe.MemoryModelStore()
        self.assertIsNone(mem.load())
        sample = {"baseline_total": 42.5, "features": []}
        mem.save(sample)
        self.assertEqual(mem.load(), sample)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nested" / "model.json"
            js = pe.JsonFileModelStore(p)
            self.assertIsNone(js.load())
            js.save(sample)
            self.assertTrue(p.exists())
            self.assertEqual(js.load(), sample)

    def test_wattology_end_to_end_with_fake_backend(self) -> None:
        rng = np.random.default_rng(7)
        n = 240
        t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        ts_iso = [(t0 + dt.timedelta(seconds=20 * i)).isoformat() for i in range(n)]

        x_k = np.zeros(n, dtype=float)
        x_l = np.zeros(n, dtype=float)
        for s in range(20, n - 20, 40):
            x_k[s : s + 18] = 1.0
        for s in range(10, n - 20, 50):
            x_l[s : s + 22] = 1.0

        y_a = 30.0 + 60.0 * x_k + rng.normal(0.0, 0.5, n)
        y_b = 40.0 + rng.normal(0.0, 0.5, n)
        y_c = 100.0 + 120.0 * x_l + rng.normal(0.0, 0.5, n)
        y_tot = y_a + y_b + y_c

        def _rows(eid: str, vals, is_dev: bool = False):
            return [
                {
                    "entity_id": eid,
                    "state": ("on" if v > 0.5 else "off") if is_dev else f"{float(v):.2f}",
                    "last_changed": ts_iso[i],
                    "attributes": {} if is_dev else {"unit_of_measurement": "W"},
                }
                for i, v in enumerate(vals)
            ]

        # Live states at the end: kitchen light ON, living room light OFF
        states = [
            {"entity_id": "sensor.meter_total", "state": "230.0", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.meter_a", "state": "90.0", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.meter_b", "state": "40.0", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.meter_c", "state": "100.0", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "light.kitchen_main", "state": "on", "attributes": {"friendly_name": "Kitchen Main", "supported_color_modes": ["onoff"]}},
            {"entity_id": "light.living_lamp", "state": "off", "attributes": {"friendly_name": "Living Lamp", "supported_color_modes": ["onoff"]}},
        ]
        area_map = {"light.kitchen_main": "Kitchen", "light.living_lamp": "Living Room"}
        device_map = {
            "sensor.meter_total": "dev_meter",
            "sensor.meter_a": "dev_meter",
            "sensor.meter_b": "dev_meter",
            "sensor.meter_c": "dev_meter",
        }
        history = {
            "sensor.meter_total": _rows("sensor.meter_total", y_tot),
            "sensor.meter_a": _rows("sensor.meter_a", y_a),
            "sensor.meter_b": _rows("sensor.meter_b", y_b),
            "sensor.meter_c": _rows("sensor.meter_c", y_c),
            "light.kitchen_main": _rows("light.kitchen_main", x_k, is_dev=True),
            "light.living_lamp": _rows("light.living_lamp", x_l, is_dev=True),
        }

        ha = FakeHAInterface(states, area_map, device_map, history)
        store = pe.MemoryModelStore()
        est = pe.PowerEstimator(ha=ha, store=store)

        # Empty store raises FileNotFoundError before fit
        with self.assertRaises(FileNotFoundError):
            est.estimate_current_rooms()

        model = est.fit(pe.FitConfig(hours=2.0, guard_seconds=0.0, no_auto_blackout=True), now=t0 + dt.timedelta(hours=2))
        self.assertEqual(model["meter_topology"]["topology"], "3-phase")
        self.assertIsNotNone(store.load())

        by_name = {f["name"]: f for f in model["features"]}
        self.assertAlmostEqual(by_name["light.kitchen_main"]["watts_total"], 60.0, delta=3.0)
        self.assertAlmostEqual(by_name["light.living_lamp"]["watts_total"], 120.0, delta=3.0)

        # Live room inference loads persisted model from store
        rooms = est.estimate_current_rooms()
        self.assertAlmostEqual(rooms["rooms"]["Kitchen"], 60.0, delta=3.0)
        self.assertAlmostEqual(rooms["rooms"]["Living Room"], 0.0, delta=0.5)

        # Sensor sync delegates cleanly to HAInterface
        sync_res = est.sync_sensors()
        self.assertEqual(sync_res["created"], ["sensor.kitchen_estimated_power"])
        self.assertEqual(len(ha.synced_models), 1)

    def test_short_history_channel_auto_skip_and_phase_mismatch_warning(self) -> None:
        rng = np.random.default_rng(19)
        n = 200
        t0 = dt.datetime(2026, 2, 1, tzinfo=dt.timezone.utc)
        ts_iso = [(t0 + dt.timedelta(minutes=5 * i)).isoformat() for i in range(n)]
        x_k = np.zeros(n)
        for s in range(10, n - 10, 20):
            x_k[s : s + 8] = 1.0

        y_tot = 300.0 + 100.0 * x_k + rng.normal(0, 1.0, n)
        # Case A (#5): phase_b only starts at index 170 (drops 85% > 70% -> auto-skipped!)
        # phase_a starts at index 80 (drops 40% -> kept with warning!)
        def _rows(vals: np.ndarray, start_idx: int = 0, is_dev: bool = False) -> list[dict[str, Any]]:
            return [
                {
                    "state": ("on" if vals[i] > 0.5 else "off") if is_dev else f"{float(vals[i]):.1f}",
                    "last_changed": ts_iso[i],
                    "attributes": {} if is_dev else {"unit_of_measurement": "W"},
                }
                for i in range(start_idx, len(vals))
            ]

        states = [
            {"entity_id": "sensor.tot", "state": "300", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.ph_a", "state": "150", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.ph_b", "state": "150", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "light.k", "state": "off", "attributes": {}},
        ]
        hist_short = {
            "sensor.tot": _rows(y_tot, 0),
            "sensor.ph_a": _rows(y_tot * 0.5, 80),   # 40% loss -> kept with warning
            "sensor.ph_b": _rows(y_tot * 0.5, 170),  # 85% loss -> auto-skipped
            "light.k": _rows(x_k, 0, is_dev=True),
        }
        ha1 = FakeHAInterface(states, {"light.k": "Kitchen"}, {}, hist_short)
        m1 = pe.PowerEstimator(ha=ha1, store=pe.MemoryModelStore()).fit(
            pe.FitConfig(
                total_sensor="sensor.tot",
                phase_sensors="sensor.ph_a,sensor.ph_b",
                metered_sensors="none",
                hours=24.0,
                guard_seconds=0.0,
                no_auto_blackout=True,
                fresh_start=True,
            ),
            now=t0 + dt.timedelta(minutes=5 * n),
        )
        self.assertNotIn("sensor.ph_b", m1["phase_sensors"])
        self.assertIn("sensor.ph_a", m1["phase_sensors"])
        self.assertTrue(any("Skipped sensor.ph_b" in w for w in m1["warnings"]))
        self.assertTrue(any("sensor.ph_a has shorter history" in w for w in m1["warnings"]))

        # Case B (#6): configured grid phases go negative with PV and don't add up to total_sensor
        pv = np.where(np.arange(n) % 20 < 10, 1500.0, 0.0)
        grid_a = (y_tot - pv) * 0.5
        grid_b = (y_tot - pv) * 0.5
        hist_mismatch = {
            "sensor.tot": _rows(y_tot, 0),
            "sensor.ph_a": _rows(grid_a, 0),
            "sensor.ph_b": _rows(grid_b, 0),
            "light.k": _rows(x_k, 0, is_dev=True),
        }
        ha2 = FakeHAInterface(states, {"light.k": "Kitchen"}, {}, hist_mismatch)
        m2 = pe.PowerEstimator(ha=ha2, store=pe.MemoryModelStore()).fit(
            pe.FitConfig(
                total_sensor="sensor.tot",
                phase_sensors="sensor.ph_a,sensor.ph_b",
                metered_sensors="none",
                hours=24.0,
                guard_seconds=0.0,
                no_auto_blackout=True,
                fresh_start=True,
            ),
            now=t0 + dt.timedelta(minutes=5 * n),
        )
        self.assertTrue(any("do not add up to sensor.tot" in w and "negative" in w for w in m2["warnings"]))

    def test_virtual_sum_of_phases_hybrid_total_live_and_audit(self) -> None:
        """Hybrid topology with virtual:sum_of_phases must sum parent_phase_sensors
        (not drop virtual:unmonitored_*), track them in coordinator, and compute
        non-zero whole-house energy audits."""
        t0 = dt.datetime(2026, 2, 1, tzinfo=dt.timezone.utc)
        n = 48
        ts_iso = [(t0 + dt.timedelta(hours=i)).isoformat() for i in range(n)]

        def _rows(val: float) -> list[dict[str, Any]]:
            return [
                {"state": f"{val:.1f}", "last_changed": ts_iso[i], "attributes": {"unit_of_measurement": "W"}}
                for i in range(n)
            ]

        hist = {
            "sensor.phase_a": _rows(500.0),
            "sensor.phase_b": _rows(300.0),
            "sensor.circuit_1": _rows(100.0),
            "light.k": [{"state": "off", "last_changed": ts_iso[0], "attributes": {}}],
        }
        v_recipes = {
            "virtual:unmonitored_phase_a": {
                "parent": "sensor.phase_a",
                "subtract": {"sensor.circuit_1": 1.0},
            }
        }
        phase_sensors = ["sensor.circuit_1", "virtual:unmonitored_phase_a", "sensor.phase_b"]
        _ts, _X, _yph, y_tot, _st, _mp = pe.build_event_dataset(
            hist, ["light.k"], "virtual:sum_of_phases", phase_sensors,
            guard_seconds=0.0, virtual_phase_residuals=v_recipes,
        )
        # True house total is phase_a (500) + phase_b (300) = 800 W (NOT circuit_1 + phase_b = 400 W!)
        self.assertAlmostEqual(float(np.median(y_tot)), 800.0, delta=1.0)

        model = {
            "total_sensor": "virtual:sum_of_phases",
            "phase_sensors": phase_sensors,
            "parent_phase_sensors": ["sensor.phase_a", "sensor.phase_b"],
            "monitored_circuits": ["sensor.circuit_1"],
            "circuit_areas": {"sensor.circuit_1": "Kitchen"},
            "virtual_phase_residuals": v_recipes,
            "baseline_total": 700.0,
            "baseline_by_phase": {"virtual:unmonitored_phase_a": 400.0, "sensor.phase_b": 300.0},
            "features": [],
            "metered_consumers": [],
        }
        live = pe.estimate_current_room_power(
            model,
            {
                "sensor.phase_a": {"state": "500.0", "attributes": {"unit_of_measurement": "W"}},
                "sensor.phase_b": {"state": "300.0", "attributes": {"unit_of_measurement": "W"}},
                "sensor.circuit_1": {"state": "100.0", "attributes": {"unit_of_measurement": "W"}},
            },
        )
        self.assertAlmostEqual(live["actual_total_w"], 800.0, places=1)
        self.assertAlmostEqual(live["unaccounted_w"], 0.0, places=1)

        # Audit fetches parent phases and computes real whole-house kWh/month (~576 kWh/mo at 800 W)
        states = [
            {"entity_id": "sensor.phase_a", "state": "500.0", "attributes": {"unit_of_measurement": "W"}},
            {"entity_id": "sensor.phase_b", "state": "300.0", "attributes": {"unit_of_measurement": "W"}},
            {"entity_id": "sensor.circuit_1", "state": "100.0", "attributes": {"unit_of_measurement": "W"}},
        ]
        ha = FakeHAInterface(states, {}, {}, hist)
        est = pe.PowerEstimator(ha=ha, store=pe.MemoryModelStore())
        audit = est.run_audit(model=model, hours=48.0, kwh_rate=0.20, now=t0 + dt.timedelta(hours=n))
        self.assertGreater(audit["summary"]["total_kwh_month"], 500.0)

    def test_short_history_hybrid_circuit_pruning_restores_parent_phase(self) -> None:
        """When a short-history sub-circuit on a hybrid panel is pruned, its parent AC
        phase must be restored to phase_sensors (not silently deleted)."""
        t0 = dt.datetime(2026, 2, 1, tzinfo=dt.timezone.utc)
        n = 120
        ts_iso = [(t0 + dt.timedelta(minutes=10 * i)).isoformat() for i in range(n)]
        x_k = np.array([1.0 if (i % 10) < 4 else 0.0 for i in range(n)], dtype=float)
        ph_a = 200.0 + 100.0 * x_k
        ph_b = np.full(n, 150.0)
        tot = ph_a + ph_b
        circ_short = np.full(n, 50.0)

        def _rows(vals: np.ndarray, start_idx: int = 0, is_dev: bool = False) -> list[dict[str, Any]]:
            return [
                {
                    "state": ("on" if vals[i] > 0.5 else "off") if is_dev else f"{float(vals[i]):.1f}",
                    "last_changed": ts_iso[i],
                    "attributes": {} if is_dev else {"unit_of_measurement": "W"},
                }
                for i in range(start_idx, len(vals))
            ]

        states = [
            {"entity_id": "sensor.tot", "state": "350", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.ph_a", "state": "200", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.ph_b", "state": "150", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.circ_new", "state": "50", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "light.k", "state": "off", "attributes": {}},
        ]
        hist = {
            "sensor.tot": _rows(tot, 0),
            "sensor.ph_a": _rows(ph_a, 0),
            "sensor.ph_b": _rows(ph_b, 0),
            "sensor.circ_new": _rows(circ_short, 105),  # >85% loss -> pruned!
            "light.k": _rows(x_k, 0, is_dev=True),
        }
        ha = FakeHAInterface(states, {"light.k": "Kitchen"}, {}, hist)
        m = pe.PowerEstimator(ha=ha, store=pe.MemoryModelStore()).fit(
            pe.FitConfig(
                total_sensor="sensor.tot",
                phase_sensors="sensor.ph_a,sensor.ph_b",
                circuit_sensors={"sensor.circ_new": ["sensor.ph_a"]},
                metered_sensors="none",
                hours=24.0,
                guard_seconds=0.0,
                no_auto_blackout=True,
                fresh_start=True,
            ),
            now=t0 + dt.timedelta(minutes=10 * n),
        )
        self.assertNotIn("sensor.circ_new", m["phase_sensors"])
        self.assertIn("sensor.ph_a", m["phase_sensors"])
        self.assertIn("sensor.ph_b", m["phase_sensors"])
        self.assertEqual(m["meter_topology"]["phase_sensors"], m["phase_sensors"])

    def test_short_history_parent_phase_and_all_channels_pruning_fallback(self) -> None:
        """1. Pruning a short-history parent phase removes its dependent virtual residual
        while keeping healthy phases/circuits intact.
        2. Pruning all real phase channels falls back cleanly to single-meter topology."""
        t0 = dt.datetime(2026, 2, 1, tzinfo=dt.timezone.utc)
        n = 120
        ts_iso = [(t0 + dt.timedelta(minutes=10 * i)).isoformat() for i in range(n)]
        x_k = np.array([1.0 if (i % 10) < 4 else 0.0 for i in range(n)], dtype=float)
        ph_a = 200.0 + 100.0 * x_k
        ph_b = np.full(n, 150.0)
        tot = ph_a + ph_b
        circ_a = 50.0 + 20.0 * x_k

        def _rows(vals: np.ndarray, start_idx: int = 0, is_dev: bool = False) -> list[dict[str, Any]]:
            return [
                {
                    "state": ("on" if vals[i] > 0.5 else "off") if is_dev else f"{float(vals[i]):.1f}",
                    "last_changed": ts_iso[i],
                    "attributes": {} if is_dev else {"unit_of_measurement": "W"},
                }
                for i in range(start_idx, len(vals))
            ]

        states = [
            {"entity_id": "sensor.tot", "state": "350", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.ph_a", "state": "200", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.ph_b", "state": "150", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.circ_a", "state": "50", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "light.k", "state": "off", "attributes": {}},
        ]

        # Case 1: parent phase sensor.ph_a is short-history -> drops virtual residual on ph_a, keeps healthy circ_a & ph_b
        hist_short_parent = {
            "sensor.tot": _rows(tot, 0),
            "sensor.ph_a": _rows(ph_a, 108),  # >90% loss -> pruned
            "sensor.ph_b": _rows(ph_b, 0),
            "sensor.circ_a": _rows(circ_a, 0),
            "light.k": _rows(x_k, 0, is_dev=True),
        }
        m1 = pe.PowerEstimator(
            ha=FakeHAInterface(states, {"light.k": "Kitchen"}, {}, hist_short_parent),
            store=pe.MemoryModelStore(),
        ).fit(
            pe.FitConfig(
                total_sensor="sensor.tot",
                phase_sensors="sensor.ph_a,sensor.ph_b",
                circuit_sensors={"sensor.circ_a": ["sensor.ph_a"]},
                metered_sensors="none",
                hours=24.0,
                guard_seconds=0.0,
                no_auto_blackout=True,
                fresh_start=True,
            ),
            now=t0 + dt.timedelta(minutes=10 * n),
        )
        self.assertNotIn("sensor.ph_a", m1["parent_phase_sensors"])
        self.assertEqual(m1["virtual_phase_residuals"], {})
        self.assertIn("sensor.ph_b", m1["phase_sensors"])
        self.assertIn("sensor.circ_a", m1["phase_sensors"])

        # Case 2: all phase channels are short-history -> falls back cleanly to single topology
        hist_all_short = {
            "sensor.tot": _rows(tot, 0),
            "sensor.ph_a": _rows(ph_a, 108),
            "sensor.ph_b": _rows(ph_b, 108),
            "light.k": _rows(x_k, 0, is_dev=True),
        }
        m2 = pe.PowerEstimator(
            ha=FakeHAInterface(states[:3] + [states[-1]], {"light.k": "Kitchen"}, {}, hist_all_short),
            store=pe.MemoryModelStore(),
        ).fit(
            pe.FitConfig(
                total_sensor="sensor.tot",
                phase_sensors="sensor.ph_a,sensor.ph_b",
                metered_sensors="none",
                hours=24.0,
                guard_seconds=0.0,
                no_auto_blackout=True,
                fresh_start=True,
            ),
            now=t0 + dt.timedelta(minutes=10 * n),
        )
        self.assertEqual(m2["phase_sensors"], [])
        self.assertEqual(m2["meter_topology"]["topology"], "single")
        self.assertEqual(m2["meter_topology"]["phase_sensors"], [])
        self.assertNotIn("virtual_phase_residuals", m2["meter_topology"])

    def test_manual_total_with_auto_phases_rewrites_virtual_residual_parent_and_dimmer_gamma(self) -> None:
        """1. Manual total_sensor with phase_sensors='auto' rewrites virtual_phase_residuals
        parent references from auto-detected total to the manual total_sensor.
        2. FitConfig.dimmer_gamma is plumbed end-to-end into build_features during fit()."""
        rng = np.random.default_rng(505)
        t0 = dt.datetime(2026, 2, 1, tzinfo=dt.timezone.utc)
        n = 150
        ts_iso = [(t0 + dt.timedelta(minutes=10 * i)).isoformat() for i in range(n)]
        b_seq = np.tile([0.0, 0.5, 1.0, 0.5, 0.0], n // 5).astype(float)
        c1 = 100.0 + 100.0 * (b_seq ** 2)  # gamma=2.0 dimmer on circuit 1
        c2 = 120.0 + 200.0 * (rng.random(n) < 0.4)
        c3 = 110.0 + 180.0 * (rng.random(n) < 0.35)
        c4 = 130.0 + 210.0 * (rng.random(n) < 0.45)
        unmon = 200.0 + 80.0 * (rng.random(n) < 0.5)
        tot = c1 + c2 + c3 + c4 + unmon
        # Mirror total sensor on the same panel device: auto-detect keeps sensor.a_auto_tot
        # (with partial-panel virtual:unmonitored), while the user manually picks sensor.z_manual_tot.
        tot_manual = tot + 0.5

        def _p_rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.1f}", "last_changed": ts_iso[i], "attributes": {"unit_of_measurement": "W"}}
                for i, v in enumerate(arr)
            ]

        light_rows = [
            {
                "state": "on" if b_seq[i] > 0 else "off",
                "last_changed": ts_iso[i],
                "attributes": {"brightness": int(round(b_seq[i] * 255))} if b_seq[i] > 0 else {},
            }
            for i in range(n)
        ]

        p_eids = ["sensor.a_auto_tot", "sensor.z_manual_tot", "sensor.c1", "sensor.c2", "sensor.c3", "sensor.c4"]
        states = [
            {"entity_id": e, "state": "200", "attributes": {"device_class": "power", "unit_of_measurement": "W"}}
            for e in p_eids
        ] + [
            {"entity_id": "light.dim_lamp", "state": "off", "attributes": {"supported_color_modes": ["brightness"]}},
        ]
        dev_map = {e: "dev_panel" for e in p_eids}
        hist = {
            "sensor.a_auto_tot": _p_rows(tot),
            "sensor.z_manual_tot": _p_rows(tot_manual),
            "sensor.c1": _p_rows(c1),
            "sensor.c2": _p_rows(c2),
            "sensor.c3": _p_rows(c3),
            "sensor.c4": _p_rows(c4),
            "light.dim_lamp": light_rows,
        }
        ha = FakeHAInterface(states, {"light.dim_lamp": "Living"}, dev_map, hist)
        m = pe.PowerEstimator(ha=ha, store=pe.MemoryModelStore()).fit(
            pe.FitConfig(
                total_sensor="sensor.z_manual_tot",
                phase_sensors="auto",
                metered_sensors="none",
                hours=25.0,
                guard_seconds=0.0,
                dimmer_gamma=2.0,
                no_auto_blackout=True,
                fresh_start=True,
            ),
            now=t0 + dt.timedelta(minutes=10 * n),
        )
        self.assertEqual(m["total_sensor"], "sensor.z_manual_tot")
        vpr = m.get("virtual_phase_residuals") or {}
        self.assertIn("virtual:unmonitored", vpr)
        # Virtual residual parent was rewritten to manual total_sensor (never orphaned on sensor.a_auto_tot)
        self.assertEqual(vpr["virtual:unmonitored"]["parent"], "sensor.z_manual_tot")
        # Dimmer with true P = 100 * b^2 on clean circuit c1 recovers ~100 W with dimmer_gamma=2.0
        dim_feat = [f for f in m["features"] if "light.dim_lamp" in f["members"]][0]
        self.assertAlmostEqual(dim_feat["watts_total"], 100.0, delta=5.0)

    def test_fit_prefetches_probe_devices_to_disambiguate_unlabeled_solar_sensor(self) -> None:
        """PowerEstimator.fit() with total_sensor='auto' prefetches probe device histories
        so an unlabeled 4 kW non-responsive sensor ('Power Now') does not beat the real house load."""
        t0 = dt.datetime(2026, 6, 15, 0, 0, tzinfo=dt.timezone.utc)
        n = 180
        ts_iso = [(t0 + dt.timedelta(minutes=5 * i)).isoformat() for i in range(n)]
        lamp = np.array([1.0 if (i % 10) in (2, 3, 4, 5) else 0.0 for i in range(n)], dtype=float)
        hours = np.arange(n, dtype=float) * (5.0 / 60.0)
        power_now = np.maximum(0.0, 4200.0 * np.sin(np.pi * (hours - 2.0) / 12.0))
        home_load = 400.0 + 110.0 * lamp

        def _p_rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.1f}", "last_changed": ts_iso[i], "attributes": {"unit_of_measurement": "W"}}
                for i, v in enumerate(arr)
            ]

        states = [
            {"entity_id": "sensor.power_now", "state": "3500", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Power Now"}},
            {"entity_id": "sensor.home_load", "state": "400", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Home Load"}},
            {"entity_id": "light.living_lamp", "state": "off", "attributes": {}},
        ]
        hist = {
            "sensor.power_now": _p_rows(power_now),
            "sensor.home_load": _p_rows(home_load),
            "light.living_lamp": [
                {"state": "on" if lamp[i] > 0.5 else "off", "last_changed": ts_iso[i], "attributes": {}}
                for i in range(n)
            ],
        }
        ha = FakeHAInterface(states, {"light.living_lamp": "Living"}, {}, hist)
        m = pe.PowerEstimator(ha=ha, store=pe.MemoryModelStore()).fit(
            pe.FitConfig(
                total_sensor="auto",
                phase_sensors="auto",
                metered_sensors="none",
                hours=24.0,
                guard_seconds=0.0,
                no_auto_blackout=True,
                fresh_start=True,
            ),
            now=t0 + dt.timedelta(minutes=5 * n),
        )
        self.assertEqual(m["total_sensor"], "sensor.home_load")
        lamp_feat = [f for f in m["features"] if "light.living_lamp" in f["members"]][0]
        self.assertAlmostEqual(lamp_feat["watts_total"], 110.0, delta=5.0)

    def test_recorder_short_history_and_low_r2_warnings(self) -> None:
        """Surface actionable UI warnings for recorder exclusions/retention, short (<48h) history, and low held-out R²."""
        from types import SimpleNamespace
        from custom_components.wattology.core.topology import check_recorder_config_warnings
        from custom_components.wattology.ha_native import get_recorder_info_sync

        # 1. get_recorder_info_sync + check_recorder_config_warnings
        fake_rec = SimpleNamespace(
            keep_days=3,
            entity_filter=lambda eid: eid not in ("sensor.home_tot", "light.a", "light.b"),
        )
        fake_hass = SimpleNamespace(
            data={"recorder_instance": fake_rec},
            states=SimpleNamespace(
                async_all=lambda: [
                    {"entity_id": "sensor.home_tot", "state": "500", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
                    {"entity_id": "light.a", "state": "on", "attributes": {}},
                    {"entity_id": "light.b", "state": "off", "attributes": {}},
                    {"entity_id": "sensor.temp", "state": "21", "attributes": {"device_class": "temperature"}},
                ]
            ),
        )
        rinfo = get_recorder_info_sync(fake_hass)
        self.assertEqual(rinfo["keep_days"], 3)
        self.assertEqual(rinfo["excluded_entities"], ["light.a", "light.b", "sensor.home_tot"])

        r_warns = check_recorder_config_warnings(
            rinfo, "sensor.home_tot", ["sensor.ph_a"], ["light.a", "light.b"]
        )
        joined_r = " | ".join(r_warns)
        self.assertIn("sensor.home_tot is excluded from Home Assistant's recorder", joined_r)
        self.assertIn("2 of 2 tracked controllable devices are excluded", joined_r)
        self.assertIn("purge_keep_days=3", joined_r)

        # Healthy recorder (keep_days=10, nothing excluded) emits zero warnings
        self.assertEqual(
            check_recorder_config_warnings(
                {"available": True, "keep_days": 10, "excluded_entities": []},
                "sensor.home_tot",
                [],
                ["light.a", "light.b"],
            ),
            [],
        )

        # 2. PowerEstimator.fit() surfaces short history (<48h when >=48h requested), recorder warning, and low R² (<0.30)
        class RecorderFakeHA(FakeHAInterface):
            def get_recorder_info(self) -> dict[str, Any]:
                return {"available": True, "keep_days": 2, "excluded_entities": []}

        rng = np.random.default_rng(7)
        t0 = dt.datetime(2026, 6, 15, 0, 0, tzinfo=dt.timezone.utc)
        n = 150  # 12.5 hours at 5-minute intervals
        ts_iso = [(t0 + dt.timedelta(minutes=5 * i)).isoformat() for i in range(n)]
        lamp = np.array([1.0 if (i % 10) < 4 else 0.0 for i in range(n)], dtype=float)
        # Huge unmonitored random swings -> held-out test R² < 0.30
        noisy_tot = np.maximum(50.0, 1500.0 + 10.0 * lamp + rng.normal(0.0, 900.0, n))
        states = [
            {"entity_id": "sensor.home_tot", "state": "1500", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "light.k", "state": "off", "attributes": {}},
        ]
        hist = {
            "sensor.home_tot": [
                {"state": f"{float(v):.1f}", "last_changed": ts_iso[i], "attributes": {"unit_of_measurement": "W"}}
                for i, v in enumerate(noisy_tot)
            ],
            "light.k": [
                {"state": "on" if lamp[i] > 0.5 else "off", "last_changed": ts_iso[i], "attributes": {}}
                for i in range(n)
            ],
        }
        m = pe.PowerEstimator(
            ha=RecorderFakeHA(states, {"light.k": "Kitchen"}, {}, hist),
            store=pe.MemoryModelStore(),
        ).fit(
            pe.FitConfig(
                total_sensor="sensor.home_tot",
                phase_sensors="none",
                metered_sensors="none",
                hours=720.0,
                guard_seconds=0.0,
                no_auto_blackout=True,
                fresh_start=True,
            ),
            now=t0 + dt.timedelta(minutes=5 * n),
        )
        warns_txt = " | ".join(m["warnings"])
        self.assertIn("purge_keep_days=2", warns_txt)
        self.assertIn("meter history is available so far", warns_txt)
        self.assertIn("Low model fit", warns_txt)


if __name__ == "__main__":
    unittest.main()

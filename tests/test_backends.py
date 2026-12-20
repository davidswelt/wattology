#!/usr/bin/env python3
"""Unit tests for power_estimator.backends (HAInterface, ModelStore, PowerEstimator)."""

from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

import numpy as np

import power_estimator as pe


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

    def test_power_estimator_end_to_end_with_fake_backend(self) -> None:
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


if __name__ == "__main__":
    unittest.main()

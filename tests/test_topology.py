#!/usr/bin/env python3
"""Unit tests for wattology.topology."""

from __future__ import annotations

import datetime as dt
import unittest
import numpy as np

import wattology as pnf


class TestPowerTopology(unittest.TestCase):
    def test_discover_metered_power_sensors(self) -> None:
        states = [
            {"entity_id": "sensor.power_clamp_meter_power", "state": "500", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.power_clamp_meter_power_a", "state": "100", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.fridge_watts", "state": "28", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.oven_kw", "state": "1.2", "attributes": {"device_class": "power", "unit_of_measurement": "kW"}},
            {"entity_id": "sensor.plug1_power", "state": "5.0", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.plug1_instantaneous_demand", "state": "5.0", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.oven_offline", "state": "unavailable", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.plug_energy", "state": "57.3", "attributes": {"device_class": "energy", "unit_of_measurement": "kWh"}},
            {"entity_id": "sensor.plug_pf", "state": "0.95", "attributes": {"device_class": "power_factor", "unit_of_measurement": "%"}},
            {"entity_id": "sensor.kitchen_estimated_power", "state": "120", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.estimated_total_power", "state": "500", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
        ]
        found = pnf.discover_metered_power_sensors(
            states,
            "sensor.power_clamp_meter_power",
            ["sensor.power_clamp_meter_power_a"],
        )
        self.assertEqual(found, ["sensor.fridge_watts", "sensor.oven_kw", "sensor.plug1_power"])

    def test_extract_leaf_light_groups_keeps_lagged_planet_together(self) -> None:
        states = [
            {"entity_id": "light.planets", "attributes": {"entity_id": ["light.planet_mars", "light.planet_neptune"]}},
            {"entity_id": "light.living_room_lights", "attributes": {"entity_id": ["light.planets", "light.other"]}},
        ]
        leaf = pnf.extract_leaf_light_groups(states)
        self.assertEqual(leaf, [["light.planet_mars", "light.planet_neptune"]])

        # Neptune lags Mars by 1 meter tick on transitions -> dX corr drops, level corr stays > 0.9
        n = 100
        t = np.arange(n, dtype=float) * 8.0
        mars = np.zeros(n)
        neptune = np.zeros(n)
        for s_on, s_off in [(10, 40), (60, 90)]:
            mars[s_on:s_off] = 1.0
            neptune[s_on + 1 : s_off] = 1.0  # 1-sample lag
        X = np.column_stack([mars, neptune])
        _, groups, _ = pnf.build_features(
            X, ["light.planet_mars", "light.planet_neptune"],
            {"light.planet_mars": "Living Room", "light.planet_neptune": "Living Room"},
            mode="group", colinearity_threshold=0.95, timestamps=t, cluster_on="delta",
            ha_groups=leaf, ha_group_min_corr=0.80,
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].members, ["light.planet_mars", "light.planet_neptune"])

    def test_discover_dimmable_entities_and_unrecorded_brightness_flags(self) -> None:
        states = [
            {"entity_id": "light.pendant", "state": "off", "attributes": {"supported_color_modes": ["brightness"]}},
            {"entity_id": "light.planet_mars", "state": "on", "attributes": {"supported_color_modes": ["color_temp", "xy"], "brightness": 254}},
            {"entity_id": "light.wled", "state": "on", "attributes": {"supported_color_modes": ["rgb"]}},
            {"entity_id": "light.legacy_dim", "state": "on", "attributes": {"brightness": 120}},
            {"entity_id": "light.hallway", "state": "off", "attributes": {"supported_color_modes": ["onoff"]}},
            {"entity_id": "light.unknown_mode", "state": "off", "attributes": {"supported_color_modes": ["unknown"]}},
            {"entity_id": "switch.fan", "state": "on", "attributes": {"supported_color_modes": ["brightness"]}},
        ]
        dimmable = pnf.discover_dimmable_entities(states)
        self.assertEqual(dimmable, {"light.pendant", "light.planet_mars", "light.wled", "light.legacy_dim"})

        # Binary 0/1 history (HA >= 2024.8 omitted brightness) + live dimmable_ids
        sw = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
        hall = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        X = np.column_stack([sw, sw, hall])
        eids = ["light.pendant", "light.pendant_switch", "light.hallway"]
        areas = {"light.pendant": "Living Room", "light.pendant_switch": "Living Room", "light.hallway": "Hallway"}
        _, groups, _ = pnf.build_features(
            X, eids, areas, mode="group", colinearity_threshold=0.95, dimmable_ids=dimmable
        )
        by_area = {g.area: g for g in groups}
        self.assertEqual(by_area["Living Room"].brightness_members, ["light.pendant"])
        self.assertTrue(by_area["Living Room"].unrecorded_brightness)
        self.assertEqual(by_area["Hallway"].brightness_members, [])
        self.assertFalse(by_area["Hallway"].unrecorded_brightness)

        # When history DOES contain varying brightness, unrecorded_brightness stays False
        dim_hist = np.array([0.0, 0.0, 0.25, 0.6, 1.0, 0.4, 0.0])
        X_rec = np.column_stack([dim_hist, hall])
        _, groups_rec, _ = pnf.build_features(
            X_rec, ["light.pendant", "light.hallway"], areas, mode="group", dimmable_ids=dimmable
        )
        pendant_rec = [g for g in groups_rec if g.name == "light.pendant"][0]
        self.assertEqual(pendant_rec.brightness_members, ["light.pendant"])
        self.assertFalse(pendant_rec.unrecorded_brightness)

    def test_zha_group_entities_extracted_and_excluded_from_leaf_discovery(self) -> None:
        states = [
            {
                "entity_id": "light.felt_tape",
                "state": "on",
                "attributes": {
                    "group_entities": [
                        "light.entrance_area_felt_light_tape_1",
                        "light.felt_light_tape_2",
                        "light.felt_light_tape_3",
                    ]
                },
            },
            {"entity_id": "light.entrance_area_felt_light_tape_1", "state": "on", "attributes": {}},
            {"entity_id": "light.felt_light_tape_2", "state": "on", "attributes": {}},
            {"entity_id": "light.felt_light_tape_3", "state": "on", "attributes": {}},
        ]
        leaf_groups = pnf.extract_leaf_light_groups(states)
        self.assertEqual(
            leaf_groups,
            [["light.entrance_area_felt_light_tape_1", "light.felt_light_tape_2", "light.felt_light_tape_3"]],
        )
        discovered = pnf.discover_entity_ids(states)
        self.assertNotIn("light.felt_tape", discovered)
        self.assertEqual(
            discovered,
            ["light.entrance_area_felt_light_tape_1", "light.felt_light_tape_2", "light.felt_light_tape_3"],
        )

    def test_discover_power_meter_topology_all_four_layouts(self) -> None:
        def _pwr(eid: str, w: str = "100.0") -> dict:
            return {
                "entity_id": eid,
                "state": w,
                "attributes": {"device_class": "power", "unit_of_measurement": "W"},
            }

        # 1. Single whole-house meter
        t_single = pnf.discover_power_meter_topology([
            _pwr("sensor.fridge_power", "50"),
            _pwr("sensor.whole_house_grid_power", "600"),
        ])
        self.assertEqual(t_single["topology"], "single")
        self.assertEqual(t_single["total_sensor"], "sensor.whole_house_grid_power")
        self.assertEqual(t_single["phase_sensors"], [])

        # 2. 2-phase split-phase (US 120/240V)
        t_2ph = pnf.discover_power_meter_topology([
            _pwr("sensor.shelly_em_power", "900"),
            _pwr("sensor.shelly_em_power_a", "400"),
            _pwr("sensor.shelly_em_power_b", "500"),
            _pwr("sensor.fridge_power", "60"),
        ])
        self.assertEqual(t_2ph["topology"], "2-phase")
        self.assertEqual(t_2ph["total_sensor"], "sensor.shelly_em_power")
        self.assertEqual(t_2ph["phase_sensors"], ["sensor.shelly_em_power_a", "sensor.shelly_em_power_b"])

        # 3. 3-phase (commercial 208V) — matches user's real house incl. unrelated smart_* plugs
        t_3ph = pnf.discover_power_meter_topology([
            _pwr("sensor.power_clamp_meter_power", "800"),
            _pwr("sensor.power_clamp_meter_power_a", "100"),
            _pwr("sensor.power_clamp_meter_power_b", "200"),
            _pwr("sensor.power_clamp_meter_power_c", "500"),
            _pwr("sensor.fridge_watts", "55"),
            _pwr("sensor.kitchen_oven_contactor_power", "24"),
            _pwr("sensor.smart_outdoor_plug_in_dimmer_power", "0"),
            _pwr("sensor.smart_plug_4_zigbee_router_power", "2"),
            _pwr("sensor.smart_plug_zigbee_router_third_reality_power", "0"),
            _pwr("sensor.smart_wi_fi_plug_power", "0"),
        ])
        self.assertEqual(t_3ph["topology"], "3-phase")
        self.assertEqual(t_3ph["total_sensor"], "sensor.power_clamp_meter_power")
        self.assertEqual(
            t_3ph["phase_sensors"],
            [
                "sensor.power_clamp_meter_power_a",
                "sensor.power_clamp_meter_power_b",
                "sensor.power_clamp_meter_power_c",
            ],
        )

        # 4. Per-circuit monitor (>=4 circuits sharing prefix)
        circuits = [_pwr(f"sensor.emporia_vue_c{i}_power", "40") for i in range(1, 7)]
        circuits.append(_pwr("sensor.emporia_vue_total_power", "240"))
        circuits.append(_pwr("sensor.fridge_watts", "55"))
        t_circ = pnf.discover_power_meter_topology(circuits)
        self.assertEqual(t_circ["topology"], "per-circuit")
        self.assertEqual(t_circ["total_sensor"], "sensor.emporia_vue_total_power")
        self.assertEqual(len(t_circ["phase_sensors"]), 6)
        self.assertNotIn("sensor.emporia_vue_total_power", t_circ["phase_sensors"])
        self.assertNotIn("sensor.fridge_watts", t_circ["phase_sensors"])

        # No power sensors raises a clear ValueError
        with self.assertRaises(ValueError):
            pnf.discover_power_meter_topology([{"entity_id": "light.hall", "state": "on", "attributes": {}}])

    def test_discover_power_meter_topology_from_history_and_device_map(self) -> None:
        rng = np.random.default_rng(123)
        n = 120
        t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        ts_iso = [(t0 + dt.timedelta(minutes=i)).isoformat() for i in range(n)]

        def _make(series_dict: dict[str, np.ndarray]):
            states, hist = [], {}
            for eid, arr in series_dict.items():
                states.append({
                    "entity_id": eid,
                    "state": f"{float(arr[-1]):.2f}",
                    "attributes": {"device_class": "power", "unit_of_measurement": "W"},
                })
                hist[eid] = [
                    {
                        "entity_id": eid,
                        "state": f"{float(v):.2f}",
                        "last_changed": ts_iso[i],
                        "attributes": {"unit_of_measurement": "W"},
                    }
                    for i, v in enumerate(arr)
                ]
            return states, hist

        # 1. Per-circuit monitor with ZERO shared prefix + nested sub-panel + small constant rack + noise
        c_hvac = 50.0 + 1200.0 * (rng.random(n) < 0.35)
        c_kitchen = 80.0 + 400.0 * (rng.random(n) < 0.25)
        c_lights = 30.0 + 200.0 * (rng.random(n) < 0.5)
        c_rack = 35.0 + rng.normal(0.0, 0.5, n)
        c_garage = 15.0 + 150.0 * (rng.random(n) < 0.2)
        subpanel = c_hvac + c_kitchen + c_lights + c_rack
        total = subpanel + c_garage + rng.normal(0.0, 2.0, n)
        s1, h1 = _make({
            "sensor.grid_import_watts": total,
            "sensor.main_subpanel_watts": subpanel,
            "sensor.hvac_compressor": c_hvac,
            "sensor.kitchen_outlets": c_kitchen,
            "sensor.upstairs_lighting": c_lights,
            "sensor.network_rack_ups": c_rack,
            "sensor.detached_garage": c_garage,
        })
        t1 = pnf.discover_power_meter_topology(s1, history_by_entity=h1)
        self.assertEqual(t1["topology"], "per-circuit")
        self.assertEqual(t1["total_sensor"], "sensor.grid_import_watts")
        self.assertEqual(
            t1["phase_sensors"],
            [
                "sensor.detached_garage",
                "sensor.hvac_compressor",
                "sensor.kitchen_outlets",
                "sensor.network_rack_ups",
                "sensor.upstairs_lighting",
            ],
        )
        self.assertGreater(t1["verification"]["r2"], 0.99)

        # 2. 3-phase with arbitrary names + smart plugs + duplicate instantaneous_demand on same device
        pa = 100.0 + 300.0 * (rng.random(n) < 0.4)
        pb = 80.0 + 250.0 * (rng.random(n) < 0.3)
        pc = 150.0 + 500.0 * (rng.random(n) < 0.5)
        plug_fridge = 5.0 + 95.0 * (rng.random(n) < 0.4)
        s2, h2 = _make({
            "sensor.house_mains": pa + pb + pc,
            "sensor.red_line": pa,
            "sensor.black_line": pb,
            "sensor.blue_line": pc,
            "sensor.smart_plug_fridge_power": plug_fridge,
            "sensor.smart_plug_fridge_instantaneous_demand": plug_fridge + rng.normal(0.0, 0.2, n),
        })
        dev2 = {
            "sensor.house_mains": "dev_meter",
            "sensor.red_line": "dev_meter",
            "sensor.black_line": "dev_meter",
            "sensor.blue_line": "dev_meter",
            "sensor.smart_plug_fridge_power": "dev_fridge",
            "sensor.smart_plug_fridge_instantaneous_demand": "dev_fridge",
        }
        t2 = pnf.discover_power_meter_topology(s2, history_by_entity=h2, device_map=dev2)
        self.assertEqual(t2["topology"], "3-phase")
        self.assertEqual(t2["total_sensor"], "sensor.house_mains")
        self.assertEqual(t2["phase_sensors"], ["sensor.black_line", "sensor.blue_line", "sensor.red_line"])

        # 3. 2-phase split-phase WITHOUT a separate total sensor (grouped by device_id)
        l1 = 120.0 + 400.0 * (rng.random(n) < 0.4)
        l2 = 150.0 + 350.0 * (rng.random(n) < 0.4)
        s3, h3 = _make({
            "sensor.panel_leg_left": l1,
            "sensor.panel_leg_right": l2,
            "sensor.fridge_plug": plug_fridge,
        })
        dev3 = {
            "sensor.panel_leg_left": "dev_em",
            "sensor.panel_leg_right": "dev_em",
            "sensor.fridge_plug": "dev_fridge",
        }
        t3 = pnf.discover_power_meter_topology(s3, history_by_entity=h3, device_map=dev3)
        self.assertEqual(t3["topology"], "2-phase")
        self.assertEqual(t3["phase_sensors"], ["sensor.panel_leg_left", "sensor.panel_leg_right"])
        self.assertEqual(t3["verification"]["method"], "history_device_group")

        # 4. Single whole-house meter + sub-meters
        s4, h4 = _make({
            "sensor.utility_smart_meter": pa + pb + pc,
            "sensor.fridge_plug": plug_fridge,
            "sensor.tv_plug": 5.0 + 120.0 * (rng.random(n) < 0.3),
        })
        t4 = pnf.discover_power_meter_topology(s4, history_by_entity=h4)
        self.assertEqual(t4["topology"], "single")
        self.assertEqual(t4["total_sensor"], "sensor.utility_smart_meter")
        self.assertEqual(t4["phase_sensors"], [])

        # 5. Negative: only independent smart plugs (no whole-house meter) -> ValueError
        s5, h5 = _make({
            "sensor.fridge_plug": 5.0 + 100.0 * (rng.random(n) < 0.4),
            "sensor.dishwasher_plug": 1400.0 * (rng.random(n) < 0.15),
            "sensor.tv_plug": 120.0 * (rng.random(n) < 0.3),
        })
        with self.assertRaises(ValueError):
            pnf.discover_power_meter_topology(s5, history_by_entity=h5)

        # 6. Negative: lone intermittent appliance (off > 50% of time) -> ValueError
        s6, h6 = _make({
            "sensor.aircon_power": 900.0 * (rng.random(n) < 0.2),
        })
        with self.assertRaises(ValueError):
            pnf.discover_power_meter_topology(s6, history_by_entity=h6)

        # 7. Partial-panel per-circuit monitor (5 clamped circuits covering ~80% of T,
        #    no Balance sensor) -> per-circuit with synthesized virtual:unmonitored channel
        unmon = 120.0 + 180.0 * (rng.random(n) < 0.3)
        c1 = 60.0 + 900.0 * (rng.random(n) < 0.35)
        c2 = 80.0 + 400.0 * (rng.random(n) < 0.3)
        c3 = 50.0 + 300.0 * (rng.random(n) < 0.4)
        c4 = 40.0 + 250.0 * (rng.random(n) < 0.35)
        c5 = 30.0 + 200.0 * (rng.random(n) < 0.45)
        tot_part = c1 + c2 + c3 + c4 + c5 + unmon
        s7, h7 = _make({
            "sensor.mains_total": tot_part,
            "sensor.breaker_hvac": c1,
            "sensor.breaker_kitchen": c2,
            "sensor.breaker_living": c3,
            "sensor.breaker_office": c4,
            "sensor.breaker_laundry": c5,
        })
        t7 = pnf.discover_power_meter_topology(s7, history_by_entity=h7)
        self.assertEqual(t7["topology"], "per-circuit")
        self.assertEqual(t7["total_sensor"], "sensor.mains_total")
        self.assertIn(pnf.VIRTUAL_UNMONITORED_CHANNEL, t7["phase_sensors"])
        self.assertEqual(t7["verification"]["method"], "history_partial_panel")
        self.assertEqual(len(t7["phase_sensors"]), 6)

        # 8. Asynchronous staggered-timestamp 3-phase clamp meter (Total and A/B/C
        #    report 0.5-1.5s apart during 3000W jumps) -> still detected as 3-phase!
        n8 = 120
        pa8 = np.full(n8, 120.0)
        pb8 = np.full(n8, 180.0)
        pc8 = np.full(n8, 220.0)
        # 4 large 3000W oven pulses across phases A+B
        for start in (20, 50, 80, 100):
            pa8[start : start + 8] += 1500.0
            pb8[start : start + 8] += 1500.0
        tot8 = pa8 + pb8 + pc8

        def _staggered(eid: str, vals: np.ndarray, offset_s: float) -> list[dict]:
            return [
                {
                    "entity_id": eid,
                    "state": f"{float(v):.1f}",
                    "last_changed": (t0 + dt.timedelta(seconds=30 * i + offset_s)).isoformat(),
                    "attributes": {"unit_of_measurement": "W"},
                }
                for i, v in enumerate(vals)
            ]

        s8 = [
            {"entity_id": eid, "state": "100", "attributes": {"device_class": "power", "unit_of_measurement": "W"}}
            for eid in (
                "sensor.clamp_power",
                "sensor.clamp_power_a",
                "sensor.clamp_power_b",
                "sensor.clamp_power_c",
            )
        ]
        h8 = {
            "sensor.clamp_power": _staggered("sensor.clamp_power", tot8, 0.0),
            "sensor.clamp_power_a": _staggered("sensor.clamp_power_a", pa8, 0.6),
            "sensor.clamp_power_b": _staggered("sensor.clamp_power_b", pb8, 1.1),
            "sensor.clamp_power_c": _staggered("sensor.clamp_power_c", pc8, 1.6),
        }
        dev8 = {eid["entity_id"]: "dev_clamp_async" for eid in s8}
        t8 = pnf.discover_power_meter_topology(s8, history_by_entity=h8, device_map=dev8)
        self.assertEqual(t8["topology"], "3-phase")
        self.assertEqual(t8["total_sensor"], "sensor.clamp_power")
        self.assertEqual(len(t8["phase_sensors"]), 3)

        # 9. Hybrid 2-phase + 3 monitored panel circuits (1 on L1, 1 on L2, 1 240V across L1+L2)
        #    plus an unrelated standalone smart plug (different device_id) -> topology='hybrid'
        c_kit = 40.0 + 60.0 * (rng.random(n) < 0.4) + 1200.0 * (rng.random(n) < 0.08)  # L1
        c_off = 30.0 + 180.0 * (rng.random(n) < 0.4)                                  # L2
        c_hvac = 2000.0 * (rng.random(n) < 0.25)                                      # 240V (50/50 L1+L2)
        unmon_l1 = 120.0 + 90.0 * (rng.random(n) < 0.4)
        unmon_l2 = 100.0 + 70.0 * (rng.random(n) < 0.4)
        l1_h = c_kit + 0.5 * c_hvac + unmon_l1
        l2_h = c_off + 0.5 * c_hvac + unmon_l2
        tot_h = l1_h + l2_h
        s9, h9 = _make({
            "sensor.vue_total": tot_h,
            "sensor.vue_l1": l1_h,
            "sensor.vue_l2": l2_h,
            "sensor.vue_kitchen_ct": c_kit,
            "sensor.vue_office_ct": c_off,
            "sensor.vue_hvac_ct": c_hvac,
            "sensor.standalone_plug": 5.0 + 80.0 * (rng.random(n) < 0.3),
        })
        dev9 = {
            "sensor.vue_total": "dev_vue",
            "sensor.vue_l1": "dev_vue",
            "sensor.vue_l2": "dev_vue",
            "sensor.vue_kitchen_ct": "dev_vue",
            "sensor.vue_office_ct": "dev_vue",
            "sensor.vue_hvac_ct": "dev_vue",
            "sensor.standalone_plug": "dev_other_plug",
        }
        t9 = pnf.discover_power_meter_topology(s9, history_by_entity=h9, device_map=dev9)
        self.assertEqual(t9["topology"], "hybrid")
        self.assertEqual(t9["total_sensor"], "sensor.vue_total")
        self.assertEqual(sorted(t9["monitored_circuits"]), ["sensor.vue_hvac_ct", "sensor.vue_kitchen_ct", "sensor.vue_office_ct"])
        self.assertNotIn("sensor.standalone_plug", t9["monitored_circuits"])
        v_res = t9["virtual_phase_residuals"]
        self.assertEqual(len(v_res), 2)
        # Verify kitchen routed to L1, office to L2, and HVAC split across both
        self.assertIn("sensor.vue_kitchen_ct", v_res["virtual:unmonitored_L1"]["subtract"])
        self.assertIn("sensor.vue_office_ct", v_res["virtual:unmonitored_L2"]["subtract"])
        self.assertIn("sensor.vue_hvac_ct", v_res["virtual:unmonitored_L1"]["subtract"])
        self.assertIn("sensor.vue_hvac_ct", v_res["virtual:unmonitored_L2"]["subtract"])

    def test_fluvius_homewizard_p1_excludes_peak_and_average_demand(self) -> None:
        """Fluvius/HomeWizard P1 peak_demand_current_month & average_demand must never be
        selected as the whole-house total meter or counted as metered consumers."""
        rng = np.random.default_rng(123)
        n = 120
        p1 = 80.0 + 120.0 * (rng.random(n) < 0.35)
        p2 = 60.0 + 90.0 * (rng.random(n) < 0.25)
        p3 = 95.0 + 150.0 * (rng.random(n) < 0.30)
        tot = p1 + p2 + p3
        peak_month = np.full(n, 6040.0)
        avg_demand = np.full(n, 227.0)
        fridge = 35.0 + 60.0 * (rng.random(n) < 0.4)

        def _mk_states() -> list[dict[str, Any]]:
            return [
                {"entity_id": "sensor.p1_meter_power", "state": "235.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "P1 Meter Power"}},
                {"entity_id": "sensor.p1_meter_power_phase_1", "state": "80.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "P1 Meter Power phase 1"}},
                {"entity_id": "sensor.p1_meter_power_phase_2", "state": "60.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "P1 Meter Power phase 2"}},
                {"entity_id": "sensor.p1_meter_power_phase_3", "state": "95.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "P1 Meter Power phase 3"}},
                {"entity_id": "sensor.p1_meter_peak_demand_current_month", "state": "6040.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "P1 Meter peak demand current month"}},
                {"entity_id": "sensor.p1_meter_average_demand", "state": "227.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "P1 Meter average demand"}},
                {"entity_id": "sensor.fridge_power", "state": "35.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Fridge Power"}},
            ]

        t0 = dt.datetime(2026, 12, 24, 0, 0, tzinfo=dt.timezone.utc)
        def _rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.1f}", "last_changed": (t0 + dt.timedelta(seconds=30 * i)).isoformat()}
                for i, v in enumerate(arr)
            ]

        states = _mk_states()
        hist = {
            "sensor.p1_meter_power": _rows(tot),
            "sensor.p1_meter_power_phase_1": _rows(p1),
            "sensor.p1_meter_power_phase_2": _rows(p2),
            "sensor.p1_meter_power_phase_3": _rows(p3),
            "sensor.p1_meter_peak_demand_current_month": _rows(peak_month),
            "sensor.p1_meter_average_demand": _rows(avg_demand),
            "sensor.fridge_power": _rows(fridge),
        }
        dev_map = {
            "sensor.p1_meter_power": "dev_p1",
            "sensor.p1_meter_power_phase_1": "dev_p1",
            "sensor.p1_meter_power_phase_2": "dev_p1",
            "sensor.p1_meter_power_phase_3": "dev_p1",
            "sensor.p1_meter_peak_demand_current_month": "dev_p1",
            "sensor.p1_meter_average_demand": "dev_p1",
            "sensor.fridge_power": "dev_fridge",
        }
        topo = pnf.discover_power_meter_topology(states, history_by_entity=hist, device_map=dev_map)
        self.assertEqual(topo["topology"], "3-phase")
        self.assertEqual(topo["total_sensor"], "sensor.p1_meter_power")
        self.assertEqual(
            sorted(topo["phase_sensors"]),
            ["sensor.p1_meter_power_phase_1", "sensor.p1_meter_power_phase_2", "sensor.p1_meter_power_phase_3"],
        )

        metered = pnf.discover_metered_power_sensors(
            states, topo["total_sensor"], topo["phase_sensors"], device_map=dev_map
        )
        self.assertEqual(metered, ["sensor.fridge_power"])

    def test_language_independent_dutch_p1_peak_and_avg_excluded_by_physics_and_device_id(self) -> None:
        """Non-English (Dutch) peak & rolling-average P1 sensors must be excluded purely
        via physics (flat/monotonic filter) and shared meter device_id — no English keywords."""
        rng = np.random.default_rng(77)
        n = 120
        p1 = 80.0 + 120.0 * (rng.random(n) < 0.35)
        p2 = 60.0 + 90.0 * (rng.random(n) < 0.25)
        p3 = 95.0 + 150.0 * (rng.random(n) < 0.30)
        tot = p1 + p2 + p3
        # Monotonically non-decreasing monthly peak (starts 5500W, jumps once to 6040W)
        piek = np.where(np.arange(n) < 40, 5500.0, 6040.0)
        gemiddeld = np.full(n, 227.0) + rng.normal(0.0, 5.0, n)
        koelkast = 35.0 + 60.0 * (rng.random(n) < 0.4)

        states = [
            {"entity_id": "sensor.p1_vermogen", "state": "235.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "P1 Vermogen"}},
            {"entity_id": "sensor.p1_vermogen_fase_1", "state": "80.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "P1 Fase 1"}},
            {"entity_id": "sensor.p1_vermogen_fase_2", "state": "60.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "P1 Fase 2"}},
            {"entity_id": "sensor.p1_vermogen_fase_3", "state": "95.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "P1 Fase 3"}},
            {"entity_id": "sensor.p1_piekvermogen_maand", "state": "6040.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "P1 Piekvermogen deze maand"}},
            {"entity_id": "sensor.p1_gemiddeld_kwartier", "state": "227.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "P1 Gemiddeld kwartiervermogen"}},
            {"entity_id": "sensor.koelkast_vermogen", "state": "35.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Koelkast"}},
        ]
        t0 = dt.datetime(2026, 12, 24, 0, 0, tzinfo=dt.timezone.utc)
        def _rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.1f}", "last_changed": (t0 + dt.timedelta(seconds=30 * i)).isoformat()}
                for i, v in enumerate(arr)
            ]

        hist = {
            "sensor.p1_vermogen": _rows(tot),
            "sensor.p1_vermogen_fase_1": _rows(p1),
            "sensor.p1_vermogen_fase_2": _rows(p2),
            "sensor.p1_vermogen_fase_3": _rows(p3),
            "sensor.p1_piekvermogen_maand": _rows(piek),
            "sensor.p1_gemiddeld_kwartier": _rows(gemiddeld),
            "sensor.koelkast_vermogen": _rows(koelkast),
        }
        dev_map = {
            "sensor.p1_vermogen": "dev_fluvius",
            "sensor.p1_vermogen_fase_1": "dev_fluvius",
            "sensor.p1_vermogen_fase_2": "dev_fluvius",
            "sensor.p1_vermogen_fase_3": "dev_fluvius",
            "sensor.p1_piekvermogen_maand": "dev_fluvius",
            "sensor.p1_gemiddeld_kwartier": "dev_fluvius",
            "sensor.koelkast_vermogen": "dev_koelkast",
        }
        topo = pnf.discover_power_meter_topology(states, history_by_entity=hist, device_map=dev_map)
        self.assertEqual(topo["topology"], "3-phase")
        self.assertEqual(topo["total_sensor"], "sensor.p1_vermogen")
        metered = pnf.discover_metered_power_sensors(
            states, topo["total_sensor"], topo["phase_sensors"], device_map=dev_map
        )
        self.assertEqual(metered, ["sensor.koelkast_vermogen"])

    def test_filter_metered_consumers_from_history_excludes_suppliers_and_derivatives(self) -> None:
        """Language-independent physics filter drops solar suppliers (negatively correlated
        with grid total), negative export sensors, static peaks, and oversized sensors,
        while keeping real appliance consumers."""
        rng = np.random.default_rng(99)
        n = 90
        t0 = dt.datetime(2026, 12, 24, 8, 0, tzinfo=dt.timezone.utc)
        fridge = 30.0 + 70.0 * (rng.random(n) < 0.45)
        # Solar supplier (non-English name!) goes up -> net grid total goes down
        pv = 1200.0 * (rng.random(n) < 0.4)
        base_house = 1800.0 + fridge + rng.normal(0.0, 5.0, n)
        net_grid = base_house - pv
        # Static monthly peak (non-English name)
        stat_peak = np.full(n, 4500.0)
        # Negative bidirectional sensor
        neg_export = -300.0 * (rng.random(n) < 0.6)

        def _rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.1f}", "last_changed": (t0 + dt.timedelta(seconds=60 * i)).isoformat()}
                for i, v in enumerate(arr)
            ]

        cands = [
            "sensor.koelkast_w",
            "sensor.dak_eenheid_w",       # solar supplier (opaque name)
            "sensor.maand_top_w",         # static peak (opaque name)
            "sensor.terug_stroom_w",      # negative export (opaque name)
        ]
        states_by_id = {
            eid: {"entity_id": eid, "state": "100", "attributes": {"unit_of_measurement": "W"}}
            for eid in ["sensor.grid_tot", *cands]
        }
        hist = {
            "sensor.grid_tot": _rows(net_grid),
            "sensor.koelkast_w": _rows(fridge),
            "sensor.dak_eenheid_w": _rows(pv),
            "sensor.maand_top_w": _rows(stat_peak),
            "sensor.terug_stroom_w": _rows(neg_export),
        }
        kept, dropped = pnf.filter_metered_consumers_from_history(cands, hist, states_by_id, "sensor.grid_tot")
        self.assertEqual(kept, ["sensor.koelkast_w"])
        dropped_ids = {eid for eid, _ in dropped}
        self.assertEqual(dropped_ids, {"sensor.dak_eenheid_w", "sensor.maand_top_w", "sensor.terug_stroom_w"})

    def test_pv_and_battery_supply_balance_not_treated_as_circuits(self) -> None:
        """Supply-side balance (evcc_home_power = PV + Battery + Grid L1..L3) must NOT
        be partitioned into circuits under evcc_home_power; it should fall back cleanly
        to a single-meter topology while still allowing real CT circuits with minor -3W noise."""
        rng = np.random.default_rng(2026)
        n = 120
        t0 = dt.datetime(2026, 12, 24, 8, 0, tzinfo=dt.timezone.utc)

        # True house consumption (always >= 200 W)
        home_power = 400.0 + 1200.0 * (rng.random(n) < 0.35) + rng.normal(0.0, 5.0, n)
        # PV generation (0 to 3000 W)
        pv = np.where(np.arange(n) % 24 < 12, 2000.0 * rng.random(n), 0.0)
        # Bidirectional battery: charges (-1000 W) when PV > home, discharges (+500 W) at night
        battery = np.where(pv > home_power, -(pv - home_power) * 0.6, 300.0)
        # Net grid across 3 phases completes the exact conservation identity:
        # home_power = pv + battery + grid_l1 + grid_l2 + grid_l3
        grid_tot = home_power - pv - battery
        grid_l1 = grid_tot * 0.4
        grid_l2 = grid_tot * 0.35
        grid_l3 = grid_tot - grid_l1 - grid_l2

        def _rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.1f}", "last_changed": (t0 + dt.timedelta(seconds=60 * i)).isoformat()}
                for i, v in enumerate(arr)
            ]

        states = [
            {"entity_id": "sensor.evcc_home_power", "state": "400", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "EVCC Home Power"}},
            {"entity_id": "sensor.evcc_pv_power", "state": "1200", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "EVCC PV Power"}},
            {"entity_id": "sensor.evcc_battery_power", "state": "-500", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "EVCC Battery Power"}},
            {"entity_id": "sensor.grid_l1_power", "state": "100", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Grid L1"}},
            {"entity_id": "sensor.grid_l2_power", "state": "100", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Grid L2"}},
            {"entity_id": "sensor.grid_l3_power", "state": "100", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Grid L3"}},
        ]
        dev_map = {
            "sensor.evcc_home_power": "dev_evcc",
            "sensor.evcc_pv_power": "dev_pv",
            "sensor.evcc_battery_power": "dev_bat",
            "sensor.grid_l1_power": "dev_grid",
            "sensor.grid_l2_power": "dev_grid",
            "sensor.grid_l3_power": "dev_grid",
        }
        hist = {
            "sensor.evcc_home_power": _rows(home_power),
            "sensor.evcc_pv_power": _rows(pv),
            "sensor.evcc_battery_power": _rows(battery),
            "sensor.grid_l1_power": _rows(grid_l1),
            "sensor.grid_l2_power": _rows(grid_l2),
            "sensor.grid_l3_power": _rows(grid_l3),
        }
        topo = pnf.discover_power_meter_topology(states, history_by_entity=hist, device_map=dev_map)
        self.assertEqual(topo["total_sensor"], "sensor.evcc_home_power")
        self.assertEqual(topo["topology"], "single")
        self.assertEqual(topo["phase_sensors"], [])

        # Bidirectional battery is also excluded if evaluated as a metered consumer
        states_by_id = {s["entity_id"]: s for s in states}
        kept, dropped = pnf.filter_metered_consumers_from_history(
            ["sensor.evcc_battery_power"], hist, states_by_id, "sensor.evcc_home_power"
        )
        self.assertEqual(kept, [])
        self.assertEqual(dropped[0][0], "sensor.evcc_battery_power")

    def test_deduplicate_cross_integration_metered_consumers_preserves_grouped_lamps(self) -> None:
        """Duplicate sensors from two integrations reporting the same wallbox or washing
        machine are deduplicated to one each, while two identical 45 W grouped floor-lamp
        smart plugs switched together are both preserved."""
        rng = np.random.default_rng(77)
        n = 120
        t0 = dt.datetime(2026, 12, 24, 8, 0, tzinfo=dt.timezone.utc)

        # Wallbox charging at 7360 W for 30 minutes
        wb = np.zeros(n)
        wb[20:50] = 7360.0 + rng.normal(0.0, 10.0, 30)
        wb_dup = wb * 1.01 + rng.normal(0.0, 8.0, n)
        wb_dup = np.clip(wb_dup, 0.0, None)

        # Washing machine with varying wash/heat/spin cycle (200 W - 2100 W)
        wm = np.zeros(n)
        wm[60:70] = 200.0
        wm[70:85] = 2050.0
        wm[85:95] = 450.0
        wm_dup = wm + rng.normal(0.0, 5.0, n)
        wm_dup = np.clip(wm_dup, 0.0, None)

        # Two identical 45 W floor lamps on separate smart plugs, switched on/off together
        lamp = np.where((np.arange(n) >= 10) & (np.arange(n) < 100), 45.0, 0.0)
        total = 500.0 + wb + wm + 2.0 * lamp

        def _rows(arr: np.ndarray, stride: int = 1) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(arr[i]):.1f}", "last_changed": (t0 + dt.timedelta(seconds=60 * i)).isoformat()}
                for i in range(0, n, stride)
            ]

        cands = [
            "sensor.evcc_wallbox_power",
            "sensor.native_wallbox_power",
            "sensor.plug_washing_machine_power",
            "sensor.bosch_washing_machine_power",
            "sensor.plug_lamp_left_power",
            "sensor.plug_lamp_right_power",
        ]
        states_by_id = {
            eid: {"entity_id": eid, "state": "0", "attributes": {"unit_of_measurement": "W"}}
            for eid in ["sensor.total_power", *cands]
        }
        hist = {
            "sensor.total_power": _rows(total),
            "sensor.evcc_wallbox_power": _rows(wb, stride=2),         # lower frequency
            "sensor.native_wallbox_power": _rows(wb_dup, stride=1),   # higher frequency -> preferred
            "sensor.plug_washing_machine_power": _rows(wm),
            "sensor.bosch_washing_machine_power": _rows(wm_dup),
            "sensor.plug_lamp_left_power": _rows(lamp),
            "sensor.plug_lamp_right_power": _rows(lamp),
        }
        kept, dropped = pnf.filter_metered_consumers_from_history(cands, hist, states_by_id, "sensor.total_power")
        # Exactly one wallbox (higher-frequency native), one washing machine, and BOTH 45 W lamps
        self.assertIn("sensor.native_wallbox_power", kept)
        self.assertNotIn("sensor.evcc_wallbox_power", kept)
        self.assertIn("sensor.plug_washing_machine_power", kept)
        self.assertNotIn("sensor.bosch_washing_machine_power", kept)
        self.assertIn("sensor.plug_lamp_left_power", kept)
        self.assertIn("sensor.plug_lamp_right_power", kept)
        self.assertEqual(len(dropped), 2)
        self.assertTrue(all("duplicate of" in reason for _, reason in dropped))

    def test_discover_entity_ids_skips_config_and_diagnostic_categories(self) -> None:
        states = [
            {"entity_id": "switch.coffee_maker", "state": "off", "attributes": {"friendly_name": "Coffee Maker"}},
            {"entity_id": "switch.camera_front_notifications", "state": "on", "attributes": {"friendly_name": "Camera Notifications"}},
            {"entity_id": "switch.plug_led_indicator", "state": "on", "attributes": {"friendly_name": "LED Indicator"}},
            {"entity_id": "light.kitchen_ceiling", "state": "off", "attributes": {"friendly_name": "Kitchen Ceiling"}},
        ]
        cat_map = {
            "switch.camera_front_notifications": "config",
            "switch.plug_led_indicator": "diagnostic",
        }
        discovered = pnf.discover_entity_ids(states, entity_category_map=cat_map)
        self.assertEqual(discovered, ["light.kitchen_ceiling", "switch.coffee_maker"])

    def test_mirror_dedup_keeps_unrelated_low_duty_panel_circuits(self) -> None:
        """Two low-duty circuits (<2.5% active each) on the same panel device_id must NOT
        be falsely dropped as identical mirrors during topology discovery."""
        n = 400
        t0 = dt.datetime(2026, 12, 24, 0, 0, tzinfo=dt.timezone.utc)
        c_base = np.full(n, 250.0)
        c_hvac = np.where((np.arange(n) % 40) < 15, 1200.0, 20.0)
        # Microwave active only 6/400 samples (1.5%), kettle active 6/400 different samples (1.5%)
        c_micro = np.zeros(n)
        c_micro[50:56] = 1100.0
        c_kettle = np.zeros(n)
        c_kettle[200:206] = 1500.0
        tot = c_base + c_hvac + c_micro + c_kettle

        def _rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.1f}", "last_changed": (t0 + dt.timedelta(minutes=5 * i)).isoformat()}
                for i, v in enumerate(arr)
            ]

        eids = ["sensor.panel_total", "sensor.panel_base", "sensor.panel_hvac", "sensor.panel_micro", "sensor.panel_kettle"]
        states = [
            {"entity_id": e, "state": "100", "attributes": {"device_class": "power", "unit_of_measurement": "W"}}
            for e in eids
        ]
        dev_map = {e: "dev_panel" for e in eids}
        hist = {
            "sensor.panel_total": _rows(tot),
            "sensor.panel_base": _rows(c_base),
            "sensor.panel_hvac": _rows(c_hvac),
            "sensor.panel_micro": _rows(c_micro),
            "sensor.panel_kettle": _rows(c_kettle),
        }
        topo = pnf.discover_power_meter_topology(states, history_by_entity=hist, device_map=dev_map)
        self.assertEqual(topo["topology"], "per-circuit")
        self.assertEqual(
            set(topo["phase_sensors"]),
            {"sensor.panel_base", "sensor.panel_hvac", "sensor.panel_micro", "sensor.panel_kettle"},
        )

    def test_step4_no_total_device_group_excludes_peak_and_solar(self) -> None:
        """Multi-phase device without a separate total sensor must exclude static monthly
        peak demand and solar PV generation sensors from both the group and dominance."""
        rng = np.random.default_rng(101)
        n = 90
        t0 = dt.datetime(2026, 12, 24, 8, 0, tzinfo=dt.timezone.utc)
        l1 = 300.0 + 400.0 * (rng.random(n) < 0.4)
        l2 = 250.0 + 300.0 * (rng.random(n) < 0.3)
        l3 = 200.0 + 200.0 * (rng.random(n) < 0.3)
        peak_month = np.full(n, 6040.0)
        pv = 3500.0 * (rng.random(n) < 0.5)

        def _rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.1f}", "last_changed": (t0 + dt.timedelta(minutes=5 * i)).isoformat()}
                for i, v in enumerate(arr)
            ]

        states = [
            {"entity_id": "sensor.p1_l1_w", "state": "300", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.p1_l2_w", "state": "250", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.p1_l3_w", "state": "200", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.p1_maand_piek", "state": "6040", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.pv_power", "state": "3500", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
        ]
        dev_map = {
            "sensor.p1_l1_w": "dev_p1",
            "sensor.p1_l2_w": "dev_p1",
            "sensor.p1_l3_w": "dev_p1",
            "sensor.p1_maand_piek": "dev_p1",
            "sensor.pv_power": "dev_pv",
        }
        hist = {
            "sensor.p1_l1_w": _rows(l1),
            "sensor.p1_l2_w": _rows(l2),
            "sensor.p1_l3_w": _rows(l3),
            "sensor.p1_maand_piek": _rows(peak_month),
            "sensor.pv_power": _rows(pv),
        }
        topo = pnf.discover_power_meter_topology(states, history_by_entity=hist, device_map=dev_map)
        self.assertEqual(topo["topology"], "3-phase")
        self.assertEqual(topo["total_sensor"], "virtual:sum_of_phases")
        self.assertEqual(topo["phase_sensors"], ["sensor.p1_l1_w", "sensor.p1_l2_w", "sensor.p1_l3_w"])

    def test_mirror_dedup_drops_true_instantaneous_demand_mirror_keeps_uncorrelated(self) -> None:
        """Green-refactor-green: true same-device mirrors still deduplicate (preferring
        *_power over *_instantaneous_demand), while similar-scale uncorrelated circuits stay."""
        rng = np.random.default_rng(202)
        n = 120
        t0 = dt.datetime(2026, 12, 24, 0, 0, tzinfo=dt.timezone.utc)
        c1 = 200.0 + 300.0 * (rng.random(n) < 0.5)
        c2 = 200.0 + 300.0 * (rng.random(n) < 0.5)  # same scale, uncorrelated
        c1_mirror = c1 + rng.normal(0.0, 0.2, size=n)  # within 2% & corr > 0.999
        tot = c1 + c2

        def _rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.2f}", "last_changed": (t0 + dt.timedelta(minutes=5 * i)).isoformat()}
                for i, v in enumerate(arr)
            ]

        eids = [
            "sensor.panel_total",
            "sensor.panel_ch1_instantaneous_demand",
            "sensor.panel_ch1_power",
            "sensor.panel_ch2_power",
        ]
        states = [
            {"entity_id": e, "state": "200", "attributes": {"device_class": "power", "unit_of_measurement": "W"}}
            for e in eids
        ]
        dev_map = {e: "dev_panel" for e in eids}
        hist = {
            "sensor.panel_total": _rows(tot),
            "sensor.panel_ch1_instantaneous_demand": _rows(c1_mirror),
            "sensor.panel_ch1_power": _rows(c1),
            "sensor.panel_ch2_power": _rows(c2),
        }
        topo = pnf.discover_power_meter_topology(states, history_by_entity=hist, device_map=dev_map)
        self.assertEqual(topo["topology"], "2-phase")
        self.assertEqual(set(topo["phase_sensors"]), {"sensor.panel_ch1_power", "sensor.panel_ch2_power"})
        self.assertNotIn("sensor.panel_ch1_instantaneous_demand", topo["phase_sensors"])

    def test_hybrid_colliding_phase_short_labels_and_raw_unmonitored_phase(self) -> None:
        """Hybrid topology must use full slugs when phase short labels collide (e.g.
        main_a & sub_a both ending in '_a') and emit phases with no sub-circuits raw."""
        rng = np.random.default_rng(303)
        n = 150
        t0 = dt.datetime(2026, 12, 24, 0, 0, tzinfo=dt.timezone.utc)
        c_main = 150.0 * (rng.random(n) < 0.45)
        c_sub = 220.0 * (rng.random(n) < 0.40)
        rem_main_a = 200.0 + 180.0 * (rng.random(n) < 0.35)
        rem_sub_a = 180.0 + 140.0 * (rng.random(n) < 0.35)
        ph_main_a = rem_main_a + c_main
        ph_sub_a = rem_sub_a + c_sub
        ph_b = 300.0 + 250.0 * (rng.random(n) < 0.40)  # no sub-circuits on B
        tot = ph_main_a + ph_sub_a + ph_b

        def _rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.1f}", "last_changed": (t0 + dt.timedelta(minutes=5 * i)).isoformat()}
                for i, v in enumerate(arr)
            ]

        eids = [
            "sensor.panel_total",
            "sensor.main_a",
            "sensor.sub_a",
            "sensor.main_b",
            "sensor.circuit_oven",
            "sensor.circuit_dryer",
        ]
        states = [
            {"entity_id": e, "state": "200", "attributes": {"device_class": "power", "unit_of_measurement": "W"}}
            for e in eids
        ]
        dev_map = {e: "dev_panel" for e in eids}
        hist = {
            "sensor.panel_total": _rows(tot),
            "sensor.main_a": _rows(ph_main_a),
            "sensor.sub_a": _rows(ph_sub_a),
            "sensor.main_b": _rows(ph_b),
            "sensor.circuit_oven": _rows(c_main),
            "sensor.circuit_dryer": _rows(c_sub),
        }
        topo = pnf.discover_power_meter_topology(states, history_by_entity=hist, device_map=dev_map)
        self.assertEqual(topo["topology"], "hybrid")
        vpr = topo["virtual_phase_residuals"]
        # Both colliding 'A' phases get distinct full-slug keys (no overwrite)
        self.assertIn("virtual:unmonitored_main_a", vpr)
        self.assertIn("virtual:unmonitored_sub_a", vpr)
        # Phase B has no sub-circuits -> emitted raw (not as a no-op virtual residual)
        self.assertIn("sensor.main_b", topo["phase_sensors"])
        self.assertNotIn("virtual:unmonitored_main_b", vpr)

    def test_partial_panel_excludes_peak_and_negative_export_sensors(self) -> None:
        """Partial-panel circuit selection (>=4 circuits covering >=50% of total) must
        exclude static peak demand and negative-export solar/battery sensors."""
        rng = np.random.default_rng(404)
        n = 150
        t0 = dt.datetime(2026, 12, 24, 0, 0, tzinfo=dt.timezone.utc)
        c1 = 180.0 + 250.0 * (rng.random(n) < 0.4)
        c2 = 140.0 + 300.0 * (rng.random(n) < 0.35)
        c3 = 120.0 + 200.0 * (rng.random(n) < 0.45)
        c4 = 160.0 + 350.0 * (rng.random(n) < 0.3)
        unmon = 250.0 + 100.0 * (rng.random(n) < 0.5)
        tot = c1 + c2 + c3 + c4 + unmon
        peak = np.full(n, 5000.0)
        batt_export = np.where((np.arange(n) % 6) < 3, -400.0, 200.0)

        def _rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.1f}", "last_changed": (t0 + dt.timedelta(minutes=5 * i)).isoformat()}
                for i, v in enumerate(arr)
            ]

        eids = [
            "sensor.vue_total",
            "sensor.vue_c1",
            "sensor.vue_c2",
            "sensor.vue_c3",
            "sensor.vue_c4",
            "sensor.vue_peak_month",
            "sensor.battery_net_power",
        ]
        states = [
            {"entity_id": e, "state": "200", "attributes": {"device_class": "power", "unit_of_measurement": "W"}}
            for e in eids
        ]
        dev_map = {e: "dev_vue" for e in eids}
        hist = {
            "sensor.vue_total": _rows(tot),
            "sensor.vue_c1": _rows(c1),
            "sensor.vue_c2": _rows(c2),
            "sensor.vue_c3": _rows(c3),
            "sensor.vue_c4": _rows(c4),
            "sensor.vue_peak_month": _rows(peak),
            "sensor.battery_net_power": _rows(batt_export),
        }
        topo = pnf.discover_power_meter_topology(states, history_by_entity=hist, device_map=dev_map)
        self.assertEqual(topo["topology"], "per-circuit")
        self.assertEqual(
            set(topo["monitored_circuits"]),
            {"sensor.vue_c1", "sensor.vue_c2", "sensor.vue_c3", "sensor.vue_c4"},
        )
        self.assertNotIn("sensor.vue_peak_month", topo["phase_sensors"])
        self.assertNotIn("sensor.battery_net_power", topo["phase_sensors"])

    def test_solcast_and_forecast_power_sensors_excluded_from_discovery(self) -> None:
        """Solcast and forecast/predicted power sensors (device_class: power) must be excluded
        from both topology candidates and metered consumers."""
        states = [
            {
                "entity_id": "sensor.solcast_pv_forecast_power_now",
                "state": "4200",
                "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Power Now"},
            },
            {
                "entity_id": "sensor.predicted_generation_w",
                "state": "1800",
                "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Predicted Power"},
            },
            {
                "entity_id": "sensor.inverter_house_consumption",
                "state": "650",
                "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "House Consumption"},
            },
            {
                "entity_id": "sensor.fridge_power",
                "state": "120",
                "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Fridge Power"},
            },
        ]
        # Topology candidate discovery (total_sensor="")
        topo_cands = pnf.discover_metered_power_sensors(states, "", [])
        self.assertNotIn("sensor.solcast_pv_forecast_power_now", topo_cands)
        self.assertNotIn("sensor.predicted_generation_w", topo_cands)
        self.assertIn("sensor.inverter_house_consumption", topo_cands)

        # Metered consumer discovery (total_sensor set)
        metered = pnf.discover_metered_power_sensors(states, "sensor.inverter_house_consumption", [])
        self.assertEqual(metered, ["sensor.fridge_power"])

    def test_device_transition_responsiveness_rejects_unlabeled_solar_and_keeps_quiet_phases(self) -> None:
        """1. An unlabeled high-power sensor (e.g. renamed 'Power Now' solar forecast/PV at 4500 W)
        that does NOT move when lights/switches toggle must not beat or mask the real house
        consumption meter.
        2. Quiet AC phases (no smart lights on L2/L3) must still remain in the 3-phase partition."""
        t0 = dt.datetime(2026, 6, 15, 0, 0, tzinfo=dt.timezone.utc)
        # 240 samples every 5 minutes (20 hours)
        n = 240
        ts = [t0 + dt.timedelta(minutes=5 * i) for i in range(n)]
        light_on = np.array([1.0 if (i % 12) in (2, 3, 4, 5) else 0.0 for i in range(n)], dtype=float)
        sw_on = np.array([1.0 if (i % 16) in (7, 8, 9, 10) else 0.0 for i in range(n)], dtype=float)

        # Unlabeled 'Power Now' (no solar/solcast/forecast keyword): smooth bell curve peaking at 4500 W
        hours = np.arange(n, dtype=float) * (5.0 / 60.0)
        power_now = np.maximum(0.0, 4500.0 * np.sin(np.pi * (hours - 5.0) / 14.0))
        # Real 3-phase house load: all smart loads on L1; L2 & L3 have zero smart-light response!
        l1 = 220.0 + 120.0 * light_on + 90.0 * sw_on
        l2 = np.full(n, 180.0)
        l3 = np.full(n, 150.0)
        house_tot = l1 + l2 + l3

        def _p_rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.1f}", "last_changed": ts[i].isoformat(), "attributes": {"unit_of_measurement": "W"}}
                for i, v in enumerate(arr)
            ]

        def _d_rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": "on" if arr[i] > 0.5 else "off", "last_changed": ts[i].isoformat(), "attributes": {}}
                for i in range(n)
            ]

        # Case 1: Single house load meter vs unlabeled 4500 W 'Power Now'
        states_single = [
            {"entity_id": "sensor.power_now", "state": "3200", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Power Now"}},
            {"entity_id": "sensor.house_load", "state": "550", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "House Load"}},
            {"entity_id": "light.living", "state": "off", "attributes": {}},
            {"entity_id": "switch.office", "state": "off", "attributes": {}},
        ]
        hist_single = {
            "sensor.power_now": _p_rows(power_now),
            "sensor.house_load": _p_rows(house_tot),
            "light.living": _d_rows(light_on),
            "switch.office": _d_rows(sw_on),
        }
        topo_single = pnf.discover_power_meter_topology(states_single, history_by_entity=hist_single)
        self.assertEqual(topo_single["total_sensor"], "sensor.house_load")

        # Case 2: 3-phase meter (quiet L2/L3) vs unlabeled 4500 W 'Power Now'
        states_3ph = [
            {"entity_id": "sensor.power_now", "state": "3200", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Power Now"}},
            {"entity_id": "sensor.house_load", "state": "550", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "House Load"}},
            {"entity_id": "sensor.house_l1", "state": "220", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.house_l2", "state": "180", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.house_l3", "state": "150", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "light.living", "state": "off", "attributes": {}},
            {"entity_id": "switch.office", "state": "off", "attributes": {}},
        ]
        dev_map_3ph = {
            "sensor.power_now": "dev_other",
            "sensor.house_load": "dev_meter",
            "sensor.house_l1": "dev_meter",
            "sensor.house_l2": "dev_meter",
            "sensor.house_l3": "dev_meter",
        }
        hist_3ph = {
            **hist_single,
            "sensor.house_l1": _p_rows(l1),
            "sensor.house_l2": _p_rows(l2),
            "sensor.house_l3": _p_rows(l3),
        }
        topo_3ph = pnf.discover_power_meter_topology(
            states_3ph, history_by_entity=hist_3ph, device_map=dev_map_3ph
        )
        self.assertEqual(topo_3ph["topology"], "3-phase")
        self.assertEqual(topo_3ph["total_sensor"], "sensor.house_load")
        self.assertEqual(
            topo_3ph["phase_sensors"],
            ["sensor.house_l1", "sensor.house_l2", "sensor.house_l3"],
        )

    def test_filter_metered_consumers_evaluates_oversized_sensors_on_active_samples(self) -> None:
        """A daytime-only 3 kW solar/external sensor that sits at 0 W for >55% of the window
        (nighttime) and exceeds total_sensor on >25% of its active samples must be dropped,
        while real metered appliances that stay <= total_sensor are kept."""
        t0 = dt.datetime(2026, 6, 15, 0, 0, tzinfo=dt.timezone.utc)
        # 240 one-minute samples (4 hours): sensor.ext_day is 0 W for 60% of the window,
        # active for 40% (96 min), and exceeds total_sensor on 35% of its active samples
        # (only 14% of total samples, which slipped past the old all-samples check!).
        n = 240
        ts = [t0 + dt.timedelta(minutes=i) for i in range(n)]
        house_tot = np.full(n, 500.0, dtype=float)
        fridge = np.where((np.arange(n) % 40) < 15, 140.0, 2.0)
        house_tot += fridge

        ext_day = np.zeros(n, dtype=float)
        ext_day[144:200] = 350.0   # 56 active samples below total
        ext_day[200:240] = 2800.0  # 40 active samples exceeding total -> 40/96 = 41.7% active (>25%), 40/240 = 16.7% all!

        def _rows(arr: np.ndarray) -> list[dict[str, Any]]:
            return [
                {"state": f"{float(v):.1f}", "last_changed": ts[i].isoformat(), "attributes": {"unit_of_measurement": "W"}}
                for i, v in enumerate(arr)
            ]

        states_by_id = {
            "sensor.house_tot": {"entity_id": "sensor.house_tot", "attributes": {"unit_of_measurement": "W"}},
            "sensor.fridge": {"entity_id": "sensor.fridge", "attributes": {"unit_of_measurement": "W"}},
            "sensor.ext_day": {"entity_id": "sensor.ext_day", "attributes": {"unit_of_measurement": "W"}},
        }
        hist = {
            "sensor.house_tot": _rows(house_tot),
            "sensor.fridge": _rows(fridge),
            "sensor.ext_day": _rows(ext_day),
        }
        kept, dropped = pnf.filter_metered_consumers_from_history(
            ["sensor.fridge", "sensor.ext_day"], hist, states_by_id, "sensor.house_tot"
        )
        self.assertEqual(kept, ["sensor.fridge"])
        self.assertEqual([eid for eid, _ in dropped], ["sensor.ext_day"])

    def test_excludes_powercalc_and_wattology_virtual_power_sensors(self) -> None:
        """Virtual Powercalc sensors (by platform, integration attr, or calculation_mode)
        and Wattology's own sensors (by wattology_role or platform) must be excluded from
        both metered-consumer discovery and topology detection, while physical meters stay."""
        states = [
            {
                "entity_id": "sensor.vue_mains",
                "state": "1200",
                "attributes": {"device_class": "power", "unit_of_measurement": "W"},
            },
            {
                "entity_id": "sensor.fridge_plug_power",
                "state": "120",
                "attributes": {"device_class": "power", "unit_of_measurement": "W"},
            },
            # Powercalc individual light (integration + calculation_mode attrs)
            {
                "entity_id": "sensor.living_room_lamp_power",
                "state": "12.5",
                "attributes": {
                    "device_class": "power",
                    "unit_of_measurement": "W",
                    "integration": "powercalc",
                    "calculation_mode": "lut",
                    "source_entity": "light.living_room_lamp",
                },
            },
            # Powercalc sensor with only calculation_mode attr
            {
                "entity_id": "sensor.porch_light_power",
                "state": "9.0",
                "attributes": {
                    "device_class": "power",
                    "unit_of_measurement": "W",
                    "calculation_mode": "fixed",
                },
            },
            # Powercalc group sensor identified only via entity_registry platform_map
            {
                "entity_id": "sensor.all_lights_power",
                "state": "2400",
                "attributes": {"device_class": "power", "unit_of_measurement": "W"},
            },
            # Wattology channel residual sensor (wattology_role attr)
            {
                "entity_id": "sensor.phase_a_residual_power",
                "state": "45",
                "attributes": {
                    "device_class": "power",
                    "unit_of_measurement": "W",
                    "wattology_role": "channel_residual",
                },
            },
            # User-renamed Wattology sensor identified via platform_map
            {
                "entity_id": "sensor.my_custom_wattology_name",
                "state": "300",
                "attributes": {"device_class": "power", "unit_of_measurement": "W"},
            },
            # WattSplit virtual appliance power sensor
            {
                "entity_id": "sensor.espresso_estimated",
                "state": "1100",
                "attributes": {"device_class": "power", "unit_of_measurement": "W"},
            },
            # Renamed Forecast.Solar & Solcast sensors
            {
                "entity_id": "sensor.power_now",
                "state": "3500",
                "attributes": {"device_class": "power", "unit_of_measurement": "W"},
            },
            {
                "entity_id": "sensor.roof_estimate",
                "state": "3200",
                "attributes": {"device_class": "power", "unit_of_measurement": "W"},
            },
            # Statistics / Filter rolling wrappers & sensor group of smart plugs
            {
                "entity_id": "sensor.house_smoothed",
                "state": "1180",
                "attributes": {"device_class": "power", "unit_of_measurement": "W"},
            },
            {
                "entity_id": "sensor.house_5min_mean",
                "state": "1190",
                "attributes": {"device_class": "power", "unit_of_measurement": "W"},
            },
            {
                "entity_id": "sensor.all_plugs_sum",
                "state": "450",
                "attributes": {"device_class": "power", "unit_of_measurement": "W"},
            },
            {
                "entity_id": "sensor.max_plug_w",
                "state": "200",
                "attributes": {"device_class": "power", "unit_of_measurement": "W", "type": "max"},
            },
        ]
        platform_map = {
            "sensor.vue_mains": "emporia_vue",
            "sensor.fridge_plug_power": "tplink",
            "sensor.all_lights_power": "powercalc",
            "sensor.my_custom_wattology_name": "wattology",
            "sensor.espresso_estimated": "wattsplit",
            "sensor.power_now": "solcast_solar",
            "sensor.roof_estimate": "forecast_solar",
            "sensor.house_smoothed": "filter",
            "sensor.house_5min_mean": "statistics",
            "sensor.all_plugs_sum": "group",
            "sensor.max_plug_w": "min_max",
        }
        # Metered discovery keeps only real physical sub-meters
        metered = pnf.discover_metered_power_sensors(
            states, "sensor.vue_mains", [], platform_map=platform_map
        )
        self.assertEqual(metered, ["sensor.fridge_plug_power"])

        # Topology detection ignores virtual/forecast/stats sensors and picks vue_mains
        topo = pnf.discover_power_meter_topology(states, platform_map=platform_map)
        self.assertEqual(topo["total_sensor"], "sensor.vue_mains")

    def test_topology_responsiveness_adapts_to_slow_60s_meter(self) -> None:
        """A slow 90s cloud/polling meter registers indoor light toggles cleanly via adaptive post/ext windows."""
        from custom_components.wattology.core.topology import _score_sensor_device_responsiveness

        # 6 indoor light toggles, each occurring 15s after a 90s meter tick -> next meter tick arrives 75s later
        # (beyond the old hardcoded 60s ext_cap, so fixed 30s/60s windows miss every toggle!)
        toggle_events = [(900.0 + i * 900.0 + 15.0, 1.0 if i % 2 == 0 else -1.0) for i in range(6)]
        ts_arr = np.arange(0.0, 7200.0, 90.0, dtype=float)

        meter_vals = []
        forecast_vals = []
        for s in ts_arr:
            n_toggles = sum(1 for tt, _ in toggle_events if tt <= s)
            is_on = (n_toggles % 2) == 1
            meter_vals.append(400.0 + (150.0 if is_on else 0.0))
            forecast_vals.append(2500.0 + 2.0 * (s / 90.0))

        n_m, pos_m, neg_m, z_m, med_m = _score_sensor_device_responsiveness(
            ts_arr, np.array(meter_vals, dtype=float), toggle_events
        )
        n_f, pos_f, neg_f, z_f, med_f = _score_sensor_device_responsiveness(
            ts_arr, np.array(forecast_vals, dtype=float), toggle_events
        )
        self.assertEqual(n_m, 6)
        self.assertEqual(pos_m, 6)
        self.assertEqual(neg_m, 0)
        self.assertGreaterEqual(med_m, 140.0)
        self.assertGreaterEqual(z_m, 2.0)
        self.assertLessEqual(pos_f, 3)
        self.assertLess(z_f, 1.5)

    def test_energy_dashboard_solar_battery_exclusion_in_topology_and_consumers(self) -> None:
        """Solar/battery sensors from HA Energy Dashboard are excluded even when renamed ambiguously."""
        base = dt.datetime(2026, 6, 1, 10, 0, 0, tzinfo=dt.timezone.utc)

        def _iso(sec: float) -> str:
            return (base + dt.timedelta(seconds=sec)).isoformat()

        states = [
            {"entity_id": "sensor.house_load", "state": "850", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "House Load"}},
            {"entity_id": "sensor.power_now", "state": "3800", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Power Now"}},
            {"entity_id": "sensor.pack_flow", "state": "1200", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Pack Flow"}},
            {"entity_id": "sensor.fridge_plug", "state": "140", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Fridge Plug"}},
        ]
        hist = {"sensor.house_load": [], "sensor.power_now": [], "sensor.pack_flow": [], "sensor.fridge_plug": []}
        for i in range(60):
            ts = _iso(i * 60.0)
            fridge = 140.0 if (i % 6) < 3 else 5.0
            house = 700.0 + fridge + 50.0 * (i % 3)
            solar = 3200.0 + 150.0 * ((i % 7) - 3)
            batt = 1000.0 + 80.0 * ((i % 5) - 2)
            hist["sensor.house_load"].append({"state": str(house), "last_changed": ts})
            hist["sensor.power_now"].append({"state": str(solar), "last_changed": ts})
            hist["sensor.pack_flow"].append({"state": str(batt), "last_changed": ts})
            hist["sensor.fridge_plug"].append({"state": str(fridge), "last_changed": ts})

        excl = {"sensor.power_now", "sensor.pack_flow"}
        topo = pnf.discover_power_meter_topology(
            states, history_by_entity=hist, exclude_generation=excl
        )
        self.assertEqual(topo["total_sensor"], "sensor.house_load")

        # Fallback (no history) also excludes them
        topo_no_hist = pnf.discover_power_meter_topology(states, exclude_generation=excl)
        self.assertEqual(topo_no_hist["total_sensor"], "sensor.house_load")

        # Metered consumer discovery excludes them too
        metered = pnf.discover_metered_power_sensors(
            states, "sensor.house_load", [], exclude_sensors=excl
        )
        self.assertEqual(metered, ["sensor.fridge_plug"])

    def test_excludes_mobile_app_and_warns_on_net_solar_total_meter(self) -> None:
        """mobile_app phone battery power sensors must be excluded from discovery, and net-solar negative total meters emit a warning."""
        states = [
            {"entity_id": "sensor.vue_net", "state": "1200", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.fridge_plug", "state": "120", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.phone_battery_power", "state": "-7.5", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.tablet_battery_power", "state": "8.2", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
        ]
        pmap = {
            "sensor.vue_net": "emporia_vue",
            "sensor.fridge_plug": "zha",
            "sensor.phone_battery_power": "mobile_app",
            "sensor.tablet_battery_power": "mobile_app",
        }
        metered = pnf.discover_metered_power_sensors(
            states, "sensor.vue_net", [], platform_map=pmap
        )
        self.assertEqual(metered, ["sensor.fridge_plug"])

        # Net-solar meter exporting -2000 W on 20% of readings triggers warning in validate_topology_from_history
        t0 = dt.datetime(2026, 6, 1, 0, 0, tzinfo=dt.timezone.utc)
        rows = [
            {
                "state": "-2000.0" if i < 10 else "1500.0",
                "last_changed": (t0 + dt.timedelta(minutes=i * 2)).isoformat(),
                "attributes": {"unit_of_measurement": "W"},
            }
            for i in range(50)
        ]
        from custom_components.wattology.core.topology import validate_topology_from_history

        warns = validate_topology_from_history(
            "sensor.vue_net", [], {}, {"sensor.vue_net": rows}
        )
        self.assertEqual(len(warns), 1)
        self.assertIn("negative power", warns[0])
        self.assertIn("-2000 W", warns[0])

        # Pure positive house consumption meter triggers no warning
        pos_rows = [
            {
                "state": "1200.0",
                "last_changed": (t0 + dt.timedelta(minutes=i * 2)).isoformat(),
                "attributes": {"unit_of_measurement": "W"},
            }
            for i in range(50)
        ]
        self.assertEqual(
            validate_topology_from_history("sensor.vue_net", [], {}, {"sensor.vue_net": pos_rows}),
            [],
        )


if __name__ == "__main__":
    unittest.main()

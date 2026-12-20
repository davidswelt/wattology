#!/usr/bin/env python3
"""Unit tests for power_estimator.ha_integration."""

from __future__ import annotations

import datetime as dt
import unittest
import numpy as np

import power_estimator as pnf


class TestHAIntegration(unittest.TestCase):
    def test_get_area_map_parses_plain_text(self) -> None:
        client = pnf.HomeAssistantClient("https://example", "tok")
        client._request_text = lambda method, path, payload=None: "light.kitchen=Kitchen\nswitch.gym=Gym\n"  # type: ignore[method-assign]
        areas = client.get_area_map()
        self.assertEqual(areas, {"light.kitchen": "Kitchen", "switch.gym": "Gym"})

    def test_get_history_omits_no_attributes_and_preserves_light_brightness(self) -> None:
        import datetime as dt

        client = pnf.HomeAssistantClient("https://example", "tok")
        seen_paths: list[str] = []

        def _fake_req(method: str, path: str, payload=None):
            seen_paths.append(path)
            return []

        client._request = _fake_req  # type: ignore[method-assign]
        t0 = dt.datetime(2026, 12, 18, 0, 0, tzinfo=dt.timezone.utc)
        t1 = dt.datetime(2026, 12, 19, 0, 0, tzinfo=dt.timezone.utc)

        pnf.fetch_history_chunked(
            client, ["sensor.power_a", "switch.fan", "light.dining_pendant"], t0, t1, chunk_size=20
        )
        self.assertEqual(len(seen_paths), 2)
        # Non-light batch uses minimal_response=1, never passes no_attributes, disables significant_changes_only
        self.assertIn("minimal_response=1", seen_paths[0])
        self.assertNotIn("no_attributes", seen_paths[0])
        self.assertIn("significant_changes_only=0", seen_paths[0])
        # Light batch omits both minimal_response and no_attributes so brightness attributes come back
        self.assertNotIn("minimal_response", seen_paths[1])
        self.assertNotIn("no_attributes", seen_paths[1])
        self.assertIn("significant_changes_only=0", seen_paths[1])

        # _extract_watts_series carries kW unit from row 0 across minimal_response rows without attributes
        rows = [
            {"state": "1.5", "attributes": {"unit_of_measurement": "kW"}, "last_updated": "2026-12-18T12:00:00+00:00"},
            {"state": "2.0", "last_updated": "2026-12-18T12:01:00+00:00"},
        ]
        pts = pnf._extract_watts_series(rows)
        self.assertEqual([v for _, v in pts], [1500.0, 2000.0])

    def test_metered_consumers_summary_and_yaml(self) -> None:
        states_by_id = {
            "sensor.fridge_watts": {"state": "28.0", "attributes": {"friendly_name": "Fridge Power"}},
            "sensor.smart_plug_power": {"state": "3.2", "attributes": {"friendly_name": "Gym Plug Power"}},
        }
        metered_power = {
            "sensor.fridge_watts": np.array([20.0, 120.0, 100.0]),
            "sensor.smart_plug_power": np.array([3.0, 3.4, 3.2]),
        }
        fit = {
            "metered_phase_splits": {
                "sensor.fridge_watts": {"sensor.power_a": 0.98, "sensor.power_b": 0.02, "sensor.power_c": 0.0},
            },
            "skipped_low_var_metered": ["sensor.smart_plug_power"],
        }
        consumers = pnf.build_metered_consumers_summary(
            ["sensor.fridge_watts", "sensor.smart_plug_power"],
            metered_power,
            states_by_id,
            {"sensor.fridge_watts": "Kitchen", "sensor.smart_plug_power": "Gym"},
            fit,
        )
        self.assertEqual(consumers[0]["entity_id"], "sensor.fridge_watts")
        self.assertEqual(consumers[0]["dominant_phases"], ["A"])
        self.assertTrue(consumers[0]["included_in_phase_fit"])
        self.assertEqual(consumers[1]["entity_id"], "sensor.smart_plug_power")
        self.assertFalse(consumers[1]["included_in_phase_fit"])

        model = {
            "total_sensor": "sensor.power_clamp_meter_power",
            "baseline_total": 100.0,
            "baseline_by_phase": {"sensor.a": 50.0, "sensor.b": 50.0},
            "metered_consumers": consumers,
            "features": [],
        }
        yml = pnf.generate_room_yaml(model)
        self.assertIn("unique_id: kitchen_estimated_power", yml)
        self.assertIn("states('sensor.fridge_watts') | float(0)", yml)
        self.assertIn("unique_id: gym_estimated_power", yml)
        self.assertIn("states('sensor.smart_plug_power') | float(0)", yml)

    def test_discover_and_fetch_ai_task_priors(self) -> None:
        states = [
            {"entity_id": "ai_task.offline", "state": "unavailable"},
            {"entity_id": "ai_task.gemini", "state": "unknown"},
            {"entity_id": "ai_task.local_ollama", "state": "idle"},
        ]
        self.assertEqual(pnf.discover_ai_task_entity(states), "ai_task.gemini")

        client = pnf.HomeAssistantClient("https://example", "tok")
        client._request = lambda method, path, payload=None: {  # type: ignore[method-assign]
            "service_response": {
                "data": {
                    "items": [
                        {"entity_id": "light.pendant", "prior_w": 28, "low_w": 12, "high_w": 60}
                    ]
                }
            }
        }
        priors = pnf.fetch_ai_task_priors(client, [("light.pendant", "Pendant", "Kitchen")], "ai_task.local_ollama")
        self.assertEqual(priors["light.pendant"]["prior_w"], 28.0)
        self.assertEqual(priors["light.pendant"]["source"], "ha_ai_task")

        # Also handles HA's real response shape where items is {"json": "[...]"}
        client._request = lambda method, path, payload=None: {  # type: ignore[method-assign]
            "service_response": {
                "data": {
                    "items": {
                        "json": '[{"entity_id": "light.pendant", "prior_w": 24.0, "low_w": 18.0, "high_w": 30.0}]'
                    }
                }
            }
        }
        priors2 = pnf.fetch_ai_task_priors(client, [("light.pendant", "Pendant", "Kitchen")], "ai_task.gemini")
        self.assertEqual(priors2["light.pendant"]["prior_w"], 24.0)
        self.assertEqual(priors2["light.pendant"]["source"], "ha_ai_task")

        # Falls back cleanly to {} on exception
        def _boom(*args, **kwargs):
            raise RuntimeError("offline")
        client._request = _boom  # type: ignore[method-assign]
        self.assertEqual(pnf.fetch_ai_task_priors(client, [("light.pendant", "Pendant", "Kitchen")], "ai_task.local_ollama"), {})

    def test_fetch_linked_automation_groups_and_merge(self) -> None:
        client = pnf.HomeAssistantClient("https://example", "tok")
        states = [
            {"entity_id": "automation.link_shop", "state": "on", "attributes": {"id": "1760308204668"}},
            {"entity_id": "automation.disabled", "state": "off", "attributes": {"id": "999"}},
        ]
        client._request = lambda method, path, payload=None: {  # type: ignore[method-assign]
            "use_blueprint": {
                "path": "dbrand666/link_multiple_devices.yaml",
                "input": {
                    "linked_entities": [
                        "light.kitchen_counter_2",
                        "light.shop_lights_1_cold",
                        "light.shop_lights_2_warm",
                    ]
                },
            }
        }
        linked = pnf.fetch_linked_automation_groups(client, states)
        self.assertEqual(len(linked), 1)
        self.assertEqual(
            linked[0],
            ["light.kitchen_counter_2", "light.shop_lights_1_cold", "light.shop_lights_2_warm"],
        )

        # Even with a stray solo toggle of counter_2, linked_groups keeps all 3 merged
        n = 60
        t = np.arange(n, dtype=float) * 8.0
        shop = np.zeros(n)
        shop[10:30] = 1.0
        counter2 = shop.copy()
        counter2[45:48] = 1.0
        X = np.column_stack([counter2, shop, shop])
        _, groups, _ = pnf.build_features(
            X,
            ["light.kitchen_counter_2", "light.shop_lights_1_cold", "light.shop_lights_2_warm"],
            {"light.kitchen_counter_2": "Kitchen", "light.shop_lights_1_cold": "Kitchen", "light.shop_lights_2_warm": "Kitchen"},
            mode="group", colinearity_threshold=0.95, timestamps=t, cluster_on="delta",
            linked_groups=linked,
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0].members), 3)

    def test_generate_room_yaml_handles_groups(self) -> None:
        model = {
            "total_sensor": "sensor.power_clamp_meter_power",
            "baseline_total": 300.0,
            "baseline_by_phase": {"a": 100.0, "b": 100.0, "c": 100.0},
            "features": [
                {
                    "name": "group:a+b",
                    "members": ["light.a", "light.b"],
                    "area": "Gym",
                    "watts_total": 100.0,
                },
                {
                    "name": "switch.ac",
                    "members": ["switch.ac"],
                    "area": "Bedroom",
                    "watts_total": 900.0,
                },
            ],
        }
        yml = pnf.generate_room_yaml(model)
        self.assertIn("unique_id: gym_estimated_power", yml)
        self.assertIn("unique_id: bedroom_estimated_power", yml)
        self.assertIn("light.a", yml)
        self.assertIn("light.b", yml)
        self.assertIn("unique_id: unaccounted_power", yml)

    def test_generate_room_yaml_supports_dimmer_gamma_curve(self) -> None:
        base_model = {
            "total_sensor": "sensor.tot",
            "baseline_total": 100.0,
            "baseline_by_phase": {"a": 100.0},
            "features": [
                {
                    "name": "light.pendant",
                    "members": ["light.pendant"],
                    "brightness_members": ["light.pendant"],
                    "area": "Kitchen",
                    "watts_total": 60.0,
                },
                {
                    "name": "group:chandeliers",
                    "members": ["light.ch1", "light.ch2", "switch.ch_relay"],
                    "brightness_members": ["light.ch1", "light.ch2"],
                    "area": "Living Room",
                    "watts_total": 400.0,
                },
            ],
        }
        # Default gamma=1.0 (linear): clean linear expression without ** exponent
        yml_lin = pnf.generate_room_yaml(base_model)
        self.assertNotIn("**", yml_lin)
        self.assertIn("60.0 * (state_attr('light.pendant', 'brightness') | float(255) / 255.0)", yml_lin)
        self.assertIn("400.0 * (g0 if g0 > 0 else (", yml_lin)

        # Custom concave power curve gamma=0.7
        curve_model = dict(base_model, dimmer_gamma=0.7)
        yml_curve = pnf.generate_room_yaml(curve_model)
        self.assertIn("** 0.7", yml_curve)
        self.assertIn("60.0 * ((state_attr('light.pendant', 'brightness') | float(255) / 255.0) ** 0.7)", yml_curve)
        self.assertIn("((state_attr('light.ch1', 'brightness') | float(255) / 255.0) ** 0.7)", yml_curve)

        # Binary light (brightness_members=[]) emits clean binary check without brightness attr lookup
        bin_model = {
            "total_sensor": "sensor.tot",
            "baseline_total": 100.0,
            "baseline_by_phase": {"a": 100.0},
            "features": [{
                "name": "light.hall",
                "members": ["light.hall"],
                "brightness_members": [],
                "model_type": "binary",
                "area": "Hallway",
                "watts_total": 80.0,
            }],
        }
        yml_bin = pnf.generate_room_yaml(bin_model)
        self.assertIn("80.0 if is_state('light.hall', 'on') else 0", yml_bin)
        self.assertNotIn("brightness", yml_bin)

    def test_format_feature_load_line_marks_dimmer_vs_binary(self) -> None:
        dim_line = pnf.format_feature_load_line({
            "name": "group:chandeliers",
            "members": ["light.ch1", "light.ch2"],
            "area": "Living Room",
            "is_colinear_group": True,
            "watts_total": 424.0,
            "dominant_phases": ["C"],
            "model_type": "dimmer",
            "watts_avg_observed": 336.4,
        })
        self.assertIn("[dimmer]", dim_line)
        self.assertIn("[@100%, avg 336.4W]", dim_line)
        self.assertIn("[group of 2]", dim_line)

        bin_line = pnf.format_feature_load_line({
            "name": "light.bathroom_east_lights",
            "members": ["light.bathroom_east_lights"],
            "area": "Bathroom East",
            "is_colinear_group": False,
            "watts_total": 110.2,
            "dominant_phases": ["C"],
            "model_type": "binary",
            "watts_avg_observed": None,
        })
        self.assertIn("[binary]", bin_line)
        self.assertNotIn("dimmer", bin_line)

    def test_sync_room_sensors_to_ha_creates_and_updates_helpers(self) -> None:
        model = {
            "total_sensor": "sensor.tot",
            "baseline_total": 150.0,
            "baseline_by_phase": {"a": 50.0, "b": 100.0},
            "features": [
                {
                    "name": "light.hall",
                    "members": ["light.hall"],
                    "brightness_members": [],
                    "area": "Hallway",
                    "watts_total": 50.0,
                }
            ],
        }
        calls: list[tuple[str, str, dict | None]] = []

        def _fake_request(method: str, path: str, payload=None):
            calls.append((method, path, payload))
            if method == "GET" and path.startswith("/api/config/config_entries/entry?domain=template"):
                return [{"entry_id": "entry_hall", "title": "Hallway Estimated Power"}]
            if method == "POST" and path == "/api/config/config_entries/options/flow":
                return {"flow_id": "opt_1", "type": "form", "step_id": "sensor"}
            if method == "POST" and path == "/api/config/config_entries/flow":
                return {"flow_id": "cfg_1", "type": "menu", "menu_options": ["sensor", "binary_sensor"]}
            if method == "POST" and path.endswith("/cfg_1") and payload == {"next_step_id": "sensor"}:
                return {"flow_id": "cfg_1", "type": "form", "step_id": "sensor"}
            return {"type": "create_entry"}

        client = pnf.HomeAssistantClient("https://example", "tok")
        client._request = _fake_request  # type: ignore[method-assign]

        # Dry run lists actions without making POST requests
        dry = pnf.sync_room_sensors_to_ha(client, model, dry_run=True)
        self.assertEqual(dry["updated"], ["Hallway Estimated Power"])
        self.assertEqual(
            dry["created"],
            ["House Baseline Power", "Estimated Total Power", "Unaccounted Power"],
        )
        self.assertFalse(any(m == "POST" for m, _, _ in calls))

        calls.clear()
        res = pnf.sync_room_sensors_to_ha(client, model, dry_run=False)
        self.assertEqual(res["updated"], ["Hallway Estimated Power"])
        self.assertEqual(
            res["created"],
            ["House Baseline Power", "Estimated Total Power", "Unaccounted Power"],
        )
        # Existing entry used options flow with no `name` field; new entries picked menu `sensor`
        opt_submits = [p for m, path, p in calls if m == "POST" and path == "/api/config/config_entries/options/flow/opt_1"]
        self.assertEqual(len(opt_submits), 1)
        assert opt_submits[0] is not None
        self.assertNotIn("name", opt_submits[0])
        self.assertEqual(opt_submits[0]["device_class"], "power")
        self.assertEqual(opt_submits[0]["unit_of_measurement"], "W")
        cfg_creates = [p for m, path, p in calls if m == "POST" and path == "/api/config/config_entries/flow/cfg_1" and p and "name" in p]
        self.assertEqual([c["name"] for c in cfg_creates], ["House Baseline Power", "Estimated Total Power", "Unaccounted Power"])

    def test_media_player_active_states_discovery_and_templates(self) -> None:
        self.assertEqual(pnf._state_to_feature("media_player.avr", {"state": "on"}), 1.0)
        self.assertEqual(pnf._state_to_feature("media_player.marantz", {"state": "playing"}), 1.0)
        self.assertEqual(pnf._state_to_feature("media_player.marantz", {"state": "paused"}), 1.0)
        self.assertEqual(pnf._state_to_feature("media_player.marantz", {"state": "buffering"}), 1.0)
        self.assertEqual(pnf._state_to_feature("media_player.avr", {"state": "off"}), 0.0)
        self.assertEqual(pnf._state_to_feature("media_player.speaker", {"state": "idle"}), 0.0)
        self.assertIsNone(pnf._state_to_feature("media_player.tv", {"state": "unavailable"}))

        states = [
            {"entity_id": "media_player.avr", "state": "on", "attributes": {"friendly_name": "AVR"}},
            {"entity_id": "light.hall", "state": "off", "attributes": {"friendly_name": "Hall"}},
        ]
        found = pnf.discover_entity_ids(states)
        self.assertIn("media_player.avr", found)
        self.assertEqual(pnf.estimate_local_prior("media_player.avr")["prior_w"], 90.0)

        model = {
            "total_sensor": "sensor.tot",
            "baseline_total": 100.0,
            "baseline_by_phase": {"a": 100.0},
            "features": [{
                "name": "media_player.avr",
                "members": ["media_player.avr"],
                "brightness_members": [],
                "area": "Living Room",
                "watts_total": 110.0,
            }],
        }
        yml = pnf.generate_room_yaml(model)
        self.assertIn("states('media_player.avr') in ['on', 'playing', 'paused', 'buffering']", yml)
        live = pnf.estimate_current_room_power(model, {"media_player.avr": {"state": "playing"}})
        self.assertAlmostEqual(live["rooms"]["Living Room"], 110.0, places=1)

    def test_build_power_dashboard_config(self) -> None:
        model = {
            "total_sensor": "sensor.power_clamp_meter_power",
            "phase_sensors": [
                "sensor.power_clamp_meter_power_a",
                "sensor.power_clamp_meter_power_b",
                "sensor.power_clamp_meter_power_c",
            ],
        }
        cfg = pnf.build_power_dashboard_config(model)
        self.assertEqual(len(cfg["views"]), 1)
        sections = cfg["views"][0]["sections"]
        # Whole House + collapsible AC Phases + dynamic Rooms markdown
        self.assertEqual(len(sections), 3)
        self.assertEqual(sections[1]["visibility"][0]["entity"], "input_boolean.show_ac_phases")
        self.assertIn("sensor.estimated_total_power", str(sections[2]))

        # Single-meter setup omits the collapsible AC Phases section
        cfg_single = pnf.build_power_dashboard_config({"total_sensor": "sensor.grid_power", "phase_sensors": []})
        self.assertEqual(len(cfg_single["views"][0]["sections"]), 2)

    def test_remove_room_sensors_from_ha_only_deletes_power_estimator_helpers(self) -> None:
        calls: list[tuple[str, str]] = []

        class _FakeClient:
            def _request(self, method: str, path: str, payload=None):
                calls.append((method, path))
                if method == "GET" and "domain=template" in path:
                    return [
                        {"title": "Kitchen Estimated Power", "entry_id": "e_kitchen"},
                        {"title": "House Baseline Power", "entry_id": "e_base"},
                        {"title": "Estimated Total Power", "entry_id": "e_tot"},
                        {"title": "Unaccounted Power", "entry_id": "e_unacc"},
                        {"title": "My Custom Thermostat Helper", "entry_id": "e_user"},
                    ]
                return {}

        c = _FakeClient()
        dry = pnf.remove_room_sensors_from_ha(c, dry_run=True)
        self.assertEqual(len(dry["removed"]), 4)
        self.assertEqual(dry["skipped"], ["My Custom Thermostat Helper"])
        self.assertEqual(len(calls), 1)  # GET only

        res = pnf.remove_room_sensors_from_ha(c, dry_run=False)
        self.assertEqual(len(res["removed"]), 4)
        deleted_paths = [p for m, p in calls if m == "DELETE"]
        self.assertEqual(
            deleted_paths,
            [
                "/api/config/config_entries/entry/e_kitchen",
                "/api/config/config_entries/entry/e_base",
                "/api/config/config_entries/entry/e_tot",
                "/api/config/config_entries/entry/e_unacc",
            ],
        )


if __name__ == "__main__":
    unittest.main()

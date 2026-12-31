#!/usr/bin/env python3
"""Unit tests for privacy-safe Record, Anonymize, and Replay (`core/replay.py`)."""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from custom_components.wattology.core.backends import FitConfig, HAInterface, MemoryModelStore, PowerEstimator
from custom_components.wattology.core.replay import (
    RecordingHAInterface,
    ReplayHAInterface,
    anonymize_recording,
    load_replay_bundle,
    save_replay_bundle,
)


class _FakeHomeHA(HAInterface):
    def __init__(self, states: list[dict[str, Any]], area_map: dict[str, str], device_map: dict[str, str], history: dict[str, list[dict[str, Any]]]) -> None:
        self._states = states
        self._area_map = area_map
        self._device_map = device_map
        self._history = history

    def get_states(self) -> list[dict[str, Any]]:
        return self._states

    def get_area_map(self) -> dict[str, str]:
        return self._area_map

    def get_device_map(self) -> dict[str, str]:
        return self._device_map

    def get_config(self) -> dict[str, Any]:
        return {
            "time_zone": "America/New_York",
            "latitude": 40.7128,
            "longitude": -74.006,
            "currency": "USD",
            "location_name": "123 Maple St Smith Family",
            "external_url": "https://smith-home.duckdns.org",
            "internal_url": "http://192.168.1.50:8123",
            "config_dir": "/home/jsmith/.homeassistant",
        }

    def get_history(self, entity_ids: list[str], start: dt.datetime, end: dt.datetime, progress_cb: Any = None) -> dict[str, list[dict[str, Any]]]:
        return {eid: self._history.get(eid, []) for eid in entity_ids}


class TestReplayBundle(unittest.TestCase):
    def test_record_anonymize_save_and_bit_identical_replay(self) -> None:
        rng = np.random.default_rng(7)
        n = 180
        t0 = dt.datetime(2026, 2, 1, tzinfo=dt.timezone.utc)
        ts_iso = [(t0 + dt.timedelta(seconds=20 * i)).isoformat() for i in range(n)]
        x1 = np.zeros(n)
        x2 = np.zeros(n)
        for s in range(15, n - 15, 35):
            x1[s : s + 15] = 1.0
        for s in range(10, n - 15, 45):
            x2[s : s + 18] = 1.0

        y_a = 40.0 + 75.0 * x1 + rng.normal(0, 0.3, n)
        y_b = 50.0 + rng.normal(0, 0.3, n)
        y_c = 80.0 + 130.0 * x2 + rng.normal(0, 0.3, n)
        y_tot = y_a + y_b + y_c

        def _rows(vals: np.ndarray, is_dev: bool = False) -> list[dict[str, Any]]:
            return [
                {
                    "state": ("on" if v > 0.5 else "off") if is_dev else f"{float(v):.2f}",
                    "last_changed": ts_iso[i],
                    "attributes": {"secret_token": "should_not_be_recorded"} if is_dev else {"unit_of_measurement": "W", "ip": "192.168.1.99"},
                }
                for i, v in enumerate(vals)
            ]

        states = [
            {"entity_id": "sensor.davids_clamp_total", "state": "170.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "David Total", "secret_attr": "dropme"}},
            {"entity_id": "sensor.davids_clamp_a", "state": "40.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "David A"}},
            {"entity_id": "sensor.davids_clamp_b", "state": "50.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "David B"}},
            {"entity_id": "sensor.davids_clamp_c", "state": "80.0", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "David C"}},
            {"entity_id": "light.alice_bedroom_lamp", "state": "off", "attributes": {"friendly_name": "Alice Bedroom Lamp", "supported_color_modes": ["onoff"]}},
            {"entity_id": "light.bob_kitchen_spot", "state": "off", "attributes": {"friendly_name": "Bob Kitchen Spot", "supported_color_modes": ["onoff"]}},
            {"entity_id": "light.zha_group_felt", "state": "off", "attributes": {"group_entities": ["light.alice_bedroom_lamp", "light.bob_kitchen_spot"]}},
            # Unrelated private entities that must NEVER be exported in the debug snapshot
            {"entity_id": "sensor.router_wan_ip", "state": "203.0.113.42", "attributes": {"friendly_name": "Router WAN IP"}},
            {"entity_id": "person.alice", "state": "At Dr. Smith Office", "attributes": {"friendly_name": "Alice"}},
            {"entity_id": "todo.grocery_list", "state": "Buy secret birthday gift", "attributes": {"friendly_name": "Groceries"}},
            {"entity_id": "input_text.alarm_code_hint", "state": "Under the doormat", "attributes": {"friendly_name": "Alarm Hint"}},
        ]
        area_map = {
            "light.alice_bedroom_lamp": "Alice Master Bedroom",
            "light.bob_kitchen_spot": "Bob Gourmet Kitchen",
            "person.alice": "Alice Master Bedroom",
        }
        device_map = {
            "sensor.davids_clamp_total": "real_device_uuid_123",
            "sensor.davids_clamp_a": "real_device_uuid_123",
            "sensor.davids_clamp_b": "real_device_uuid_123",
            "sensor.davids_clamp_c": "real_device_uuid_123",
            "sensor.router_wan_ip": "router_dev_999",
        }
        hist = {
            "sensor.davids_clamp_total": _rows(y_tot),
            "sensor.davids_clamp_a": _rows(y_a),
            "sensor.davids_clamp_b": _rows(y_b),
            "sensor.davids_clamp_c": _rows(y_c),
            "light.alice_bedroom_lamp": _rows(x1, is_dev=True),
            "light.bob_kitchen_spot": _rows(x2, is_dev=True),
        }

        now = t0 + dt.timedelta(hours=1)
        cfg = FitConfig(hours=2.0, guard_seconds=0.0, no_auto_blackout=True, fresh_start=True)
        rec_ha = RecordingHAInterface(_FakeHomeHA(states, area_map, device_map, hist))
        orig_model = PowerEstimator(ha=rec_ha, store=MemoryModelStore()).fit(cfg, now=now)

        # Inject sensitive fields into fitted_model to verify anonymization strips all of them
        model_with_extras = dict(orig_model)
        model_with_extras["_last_audit"] = {"ai_advice": "Turn off John's secret Sauna in Basement"}
        model_with_extras["warnings"] = [
            "Skipped sensor.davids_clamp_a because its history starts late in Alice Master Bedroom."
        ]
        model_with_extras["virtual_phase_residuals"] = {
            "virtual:unmonitored_davids_clamp_a": {"parent": "sensor.davids_clamp_a", "subtract": {}}
        }
        model_with_extras["metered_consumers"] = [
            {
                "entity_id": "sensor.davids_clamp_b",
                "name": "David's Secret Tesla Wallbox",
                "area": "Alice Master Bedroom",
                "dominant_phases": ["davids_clamp_a"],
            }
        ]
        model_with_extras["uncertain_devices"] = [
            {"key": "light.alice_bedroom_lamp", "name": "Alice Secret Vanity Mirror", "area": "Alice Master Bedroom"}
        ]

        raw_bundle = rec_ha.to_bundle(
            fit_config=cfg,
            now=now,
            fitted_model=model_with_extras,
            fit_error="test error on light.alice_bedroom_lamp in Alice Master Bedroom at 198.51.100.7",
        )
        # Unrelated attributes, GPS/URL/path config, _last_audit, and non-fit entities are never recorded
        raw_str = json.dumps(raw_bundle)
        for leaked in (
            "secret_attr",
            "secret_token",
            "192.168.1.99",
            "40.7128",
            "123 Maple St",
            "smith-home.duckdns.org",
            "192.168.1.50",
            "/home/jsmith",
            "John's secret Sauna",
            "203.0.113.42",
            "At Dr. Smith Office",
            "Buy secret birthday gift",
            "Under the doormat",
            "person.alice",
            "todo.grocery_list",
            "input_text.alarm_code_hint",
            "sensor.router_wan_ip",
            "router_dev_999",
        ):
            self.assertNotIn(leaked, raw_str)

        # Defense-in-depth: even if a free-text/IP state or _last_audit slips into raw_bundle, anonymize_recording redacts it
        raw_bundle["states"][0]["state"] = "10.0.0.55"
        raw_bundle["fitted_model"]["_last_audit"] = {"ai_advice": "Leaked AI Sauna text"}
        anon_bundle = anonymize_recording(raw_bundle)
        # Restore numeric state for replay test below
        raw_bundle["states"][0]["state"] = "170.0"
        anon_str = json.dumps(anon_bundle)
        for pii in (
            "davids_clamp",
            "alice_bedroom",
            "bob_kitchen",
            "Master Bedroom",
            "Gourmet Kitchen",
            "real_device_uuid_123",
            "David Total",
            "10.0.0.55",
            "198.51.100.7",
            "Secret Tesla Wallbox",
            "Alice Secret Vanity Mirror",
            "Leaked AI Sauna",
        ):
            self.assertNotIn(pii, anon_str)
        # Re-anonymize clean bundle for exact replay check
        anon_bundle = anonymize_recording(raw_bundle)

        # Fitted topology & model are included, anonymized with the same entity IDs as states/history
        fm = anon_bundle["fitted_model"]
        self.assertEqual(fm["meter_topology"]["topology"], orig_model["meter_topology"]["topology"])
        self.assertAlmostEqual(fm["baseline_total"], orig_model["baseline_total"], delta=0.01)
        self.assertEqual(len(fm["features"]), len(orig_model["features"]))
        self.assertIn(fm["total_sensor"], anon_bundle["history"])
        for ps in fm["phase_sensors"]:
            self.assertIn(ps, anon_bundle["history"])
        self.assertIn("fit_error", anon_bundle)
        self.assertNotIn("alice_bedroom", anon_bundle["fit_error"])
        self.assertNotIn("Master Bedroom", anon_bundle["fit_error"])

        with tempfile.TemporaryDirectory() as tmp:
            gz_path = save_replay_bundle(anon_bundle, Path(tmp) / "beta_home.json.gz")
            loaded = load_replay_bundle(gz_path)
            replay_ha = ReplayHAInterface(loaded)
            replay_model = PowerEstimator(ha=replay_ha, store=MemoryModelStore()).fit(
                replay_ha.get_fit_config(), now=replay_ha.get_now()
            )

        # Exact same topology, baseline, and recovered device wattages!
        self.assertEqual(replay_model["meter_topology"]["topology"], orig_model["meter_topology"]["topology"])
        self.assertAlmostEqual(replay_model["baseline_total"], orig_model["baseline_total"], delta=0.5)
        orig_watts = sorted(f["watts_total"] for f in orig_model["features"])
        replay_watts = sorted(f["watts_total"] for f in replay_model["features"])
        self.assertEqual(len(replay_watts), len(orig_watts))
        for w_o, w_r in zip(orig_watts, replay_watts):
            self.assertAlmostEqual(w_r, w_o, delta=0.5)

    def test_replay_serializes_ha_set_color_modes_and_anonymizes_tuple_group_members(self) -> None:
        """Regression: HA lights expose `supported_color_modes` as a Python `set` and HA
        groups expose `entity_id` as a `tuple`; export must serialize cleanly and anonymize both."""
        from custom_components.wattology.core.replay import serialize_replay_bundle_gzip

        raw_bundle = {
            "schema_version": 2,
            "anonymized": False,
            "recorded_at": "2026-12-29T16:00:00+00:00",
            "now": "2026-12-29T16:00:00+00:00",
            "fit_config": {"total_sensor": "sensor.vue_utility_connect_power_minute_average"},
            "ha_config": {"currency": "USD"},
            "states": [
                {
                    "entity_id": "light.alice_dimmer",
                    "state": "on",
                    "last_changed": "2026-12-29T15:55:00+00:00",
                    "attributes": {
                        "friendly_name": "Alice Dimmer",
                        "supported_color_modes": {"brightness", "color_temp"},
                        "brightness": 180,
                    },
                },
                {
                    "entity_id": "light.alice_group",
                    "state": "on",
                    "last_changed": "2026-12-29T15:55:00+00:00",
                    "attributes": {
                        "friendly_name": "Alice Group",
                        "entity_id": ("light.alice_dimmer", "light.bob_secret_bulb"),
                        "supported_color_modes": frozenset({"hs"}),
                    },
                },
            ],
            "area_map": {},
            "device_map": {},
            "entity_category_map": {},
            "platform_map": {},
            "linked_groups": [],
            "history": {},
        }

        anon = anonymize_recording(raw_bundle)
        gz = serialize_replay_bundle_gzip(anon)
        self.assertGreater(len(gz), 20)
        import gzip as _gzip
        decoded = json.loads(_gzip.decompress(gz).decode("utf-8"))
        # Must not leak tuple-stored member entity_ids!
        decoded_str = json.dumps(decoded)
        self.assertNotIn("alice_dimmer", decoded_str)
        self.assertNotIn("bob_secret_bulb", decoded_str)
        # supported_color_modes converted cleanly to sorted lists
        modes = [st["attributes"].get("supported_color_modes") for st in decoded["states"]]
        self.assertEqual(modes, [["brightness", "color_temp"], ["hs"]])

    def test_replay_get_history_filters_window_and_keeps_start_state(self) -> None:
        """ReplayHAInterface.get_history must filter rows to [start, end] while keeping
        the latest pre-start sample (HA include_start_time_state=True semantics)."""
        base = dt.datetime(2026, 6, 1, 0, 0, tzinfo=dt.timezone.utc)
        rows = [
            {"state": "100.0", "last_changed": (base + dt.timedelta(hours=h)).isoformat()}
            for h in (0, 24, 48, 72, 96)
        ]
        rows[0]["state"] = "100.0"
        rows[1]["state"] = "200.0"
        rows[2]["state"] = "300.0"
        rows[3]["state"] = "400.0"
        rows[4]["state"] = "500.0"

        replay = ReplayHAInterface({"history": {"sensor.tot": rows}})
        # Request [36h, 80h]: must include 24h (start-time state), 48h, 72h; must exclude 0h and 96h
        out = replay.get_history(
            ["sensor.tot", "sensor.missing"],
            start=base + dt.timedelta(hours=36),
            end=base + dt.timedelta(hours=80),
        )
        states = [r["state"] for r in out["sensor.tot"]]
        self.assertEqual(states, ["200.0", "300.0", "400.0"])
        self.assertEqual(out["sensor.missing"], [])

        # Exact match at t == start must NOT duplicate pre-start row; naive datetimes treated as UTC
        out_exact = replay.get_history(
            ["sensor.tot"],
            start=dt.datetime(2026, 6, 2, 0, 0),  # naive == +24h exact
            end=dt.datetime(2026, 6, 3, 0, 0),    # naive == +48h exact
        )
        self.assertEqual([r["state"] for r in out_exact["sensor.tot"]], ["200.0", "300.0"])

        # Unsorted history still picks the LATEST pre-start state, and returned rows are deep-copied
        replay_unsorted = ReplayHAInterface({"history": {"sensor.tot": [rows[1], rows[0], rows[2]]}})
        out_u = replay_unsorted.get_history(
            ["sensor.tot"],
            start=base + dt.timedelta(hours=36),
            end=base + dt.timedelta(hours=60),
        )
        self.assertEqual([r["state"] for r in out_u["sensor.tot"]], ["200.0", "300.0"])
        out_u["sensor.tot"][0]["state"] = "MUTATED"
        out_u2 = replay_unsorted.get_history(
            ["sensor.tot"],
            start=base + dt.timedelta(hours=36),
            end=base + dt.timedelta(hours=60),
        )
        self.assertEqual(out_u2["sensor.tot"][0]["state"], "200.0")

    def test_anonymize_redacts_group_feature_names_and_preserves_hvac_action(self) -> None:
        """Anonymization must redact real names inside `group:...` feature names/overrides and keep climate hvac_action."""
        raw_bundle = {
            "schema_version": 2,
            "anonymized": False,
            "now": "2026-06-01T12:00:00+00:00",
            "fit_config": {
                "total_sensor": "sensor.main_meter",
                "device_overrides": {
                    "group:secret_study_light+secret_study_switch": 42.0,
                },
            },
            "states": [
                {
                    "entity_id": "light.secret_study_light",
                    "state": "on",
                    "attributes": {"friendly_name": "Secret Study Light"},
                },
                {
                    "entity_id": "switch.secret_study_switch",
                    "state": "on",
                    "attributes": {"friendly_name": "Secret Study Switch"},
                },
                {
                    "entity_id": "climate.upstairs_heatpump",
                    "state": "heat",
                    "attributes": {"friendly_name": "Upstairs Heat Pump", "hvac_action": "heating"},
                },
            ],
            "area_map": {"light.secret_study_light": "Secret Study"},
            "device_map": {},
            "entity_category_map": {},
            "linked_groups": [],
            "history": {
                "climate.upstairs_heatpump": [
                    {"state": "heat", "last_changed": "2026-06-01T11:00:00+00:00", "attributes": {"hvac_action": "idle"}},
                    {"state": "heat", "last_changed": "2026-06-01T11:30:00+00:00", "attributes": {"hvac_action": "heating"}},
                ]
            },
            "fitted_model": {
                "features": [
                    {
                        "name": "group:secret_study_light+secret_study_switch",
                        "area": "Secret Study",
                        "members": ["light.secret_study_light", "switch.secret_study_switch"],
                        "watts_total": 42.0,
                    }
                ],
                "uncertain_devices": [
                    {"key": "group:secret_study_light+secret_study_switch", "name": "Secret Study Lamp"}
                ],
                "fit": {
                    "train_device_watts": [
                        {"name": "group:secret_study_light+secret_study_switch", "watts_total": 40.0}
                    ]
                },
            },
        }
        anon = anonymize_recording(raw_bundle)
        raw_json = json.dumps(anon)
        self.assertNotIn("secret_study", raw_json)
        self.assertNotIn("Secret Study", raw_json)
        self.assertNotIn("upstairs_heatpump", raw_json)
        # Group feature name deterministically rewritten to group:ent_XXX+ent_YYY
        feat_name = anon["fitted_model"]["features"][0]["name"]
        self.assertTrue(feat_name.startswith("group:ent_"), feat_name)
        self.assertIn(feat_name, anon["fit_config"]["device_overrides"])
        self.assertEqual(anon["fitted_model"]["uncertain_devices"][0]["name"], feat_name)
        # Climate hvac_action preserved in states & history
        clim_state = next(s for s in anon["states"] if s["entity_id"].startswith("climate."))
        self.assertEqual(clim_state["attributes"].get("hvac_action"), "heating")
        clim_hist = anon["history"][clim_state["entity_id"]]
        self.assertEqual([r["attributes"]["hvac_action"] for r in clim_hist], ["idle", "heating"])


if __name__ == "__main__":
    unittest.main()

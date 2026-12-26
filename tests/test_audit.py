#!/usr/bin/env python3
"""Unit tests for wattology.audit (location/rate inference, energy audit, AI coach prompt)."""

from __future__ import annotations

import datetime as dt
import unittest
from zoneinfo import ZoneInfo

import wattology as pe


class TestEnergyAudit(unittest.TestCase):
    def test_infer_location_context_regions_seasons_and_override(self) -> None:
        dec = dt.datetime(2026, 12, 19, 15, 0, tzinfo=dt.timezone.utc)

        # US Northeast (e.g. NYC) -> winter, USD, region inferred; rate from HA tariff sensor
        states_with_tariff = {
            "sensor.coned_electricity_price": {
                "entity_id": "sensor.coned_electricity_price",
                "state": "0.31",
                "attributes": {"unit_of_measurement": "USD/kWh"},
            }
        }
        nyc = pe.infer_location_context(
            {"time_zone": "America/New_York", "country": "US", "currency": "USD", "latitude": 40.71, "longitude": -74.0},
            states_by_id=states_with_tariff,
            now=dec,
        )
        self.assertEqual(nyc["region"], "US Northeast")
        self.assertEqual(nyc["season"], "Winter")
        self.assertEqual(nyc["currency_symbol"], "$")
        self.assertEqual(nyc["rate_source"], "ha_sensor:sensor.coned_electricity_price")
        self.assertAlmostEqual(nyc["kwh_rate"], 0.31, places=3)

        # HA Energy Dashboard static price takes precedence over /kWh sensors
        eprefs = {"energy_sources": [{"type": "grid", "flow_from": [{"number_energy_price": 0.285}]}]}
        dash_rate = pe.infer_location_context(
            {"time_zone": "America/New_York", "country": "US", "currency": "USD"},
            states_by_id=states_with_tariff,
            energy_prefs=eprefs,
            now=dec,
        )
        self.assertEqual(dash_rate["rate_source"], "ha_energy_dashboard")
        self.assertAlmostEqual(dash_rate["kwh_rate"], 0.285, places=3)

        # Southern hemisphere (Australia in Dec -> Summer, A$)
        syd = pe.infer_location_context(
            {"time_zone": "Australia/Sydney", "country": "AU", "currency": "AUD", "latitude": -33.86, "longitude": 151.2},
            now=dec,
        )
        self.assertEqual(syd["season"], "Summer")
        self.assertEqual(syd["currency_symbol"], "A$")
        self.assertEqual(syd["rate_source"], "fallback_default")

        # User kWh rate override takes precedence over everything
        ov = pe.infer_location_context(
            {"time_zone": "Europe/Berlin", "country": "DE", "currency": "EUR"},
            kwh_rate_override=0.42,
            energy_prefs=eprefs,
            now=dec,
        )
        self.assertEqual(ov["rate_source"], "user_override")
        self.assertEqual(ov["kwh_rate"], 0.42)
        self.assertEqual(ov["currency_symbol"], "€")

        # LLM rate lookup prompt rounds coordinates to 0.1 deg (privacy) and parser extracts decimal
        rp = pe.build_rate_lookup_prompt(
            {"time_zone": "America/New_York", "country": "US", "currency": "USD", "latitude": 40.7128, "longitude": -74.006},
            now=dec,
        )
        self.assertIn("40.7", rp)
        self.assertNotIn("40.7128", rp)
        self.assertEqual(pe.parse_rate_from_llm_response("0.29"), 0.29)
        self.assertEqual(pe.parse_rate_from_llm_response("Approximately 0.31 USD/kWh"), 0.31)
        self.assertIsNone(pe.parse_rate_from_llm_response("unknown"))

    def test_build_energy_audit_detects_overnight_daytime_and_baseline_waste(self) -> None:
        tz = ZoneInfo("America/New_York")
        # 2 full local days (48h) starting midnight EST
        t0 = dt.datetime(2026, 12, 17, 0, 0, tzinfo=tz)

        def _iso(hours: float) -> str:
            return (t0 + dt.timedelta(hours=hours)).astimezone(dt.timezone.utc).isoformat()

        # Total meter: steady ~300W average over 48h
        tot_rows = [
            {"entity_id": "sensor.mains", "state": "300.0", "last_changed": _iso(h), "attributes": {"unit_of_measurement": "W"}}
            for h in range(0, 49, 2)
        ]
        # Hallway light (60W): left ON 00:00-05:00 every night (5h/night overnight!)
        hall_rows = [
            {"entity_id": "light.hallway", "state": "on", "last_changed": _iso(0)},
            {"entity_id": "light.hallway", "state": "off", "last_changed": _iso(5)},
            {"entity_id": "light.hallway", "state": "on", "last_changed": _iso(24)},
            {"entity_id": "light.hallway", "state": "off", "last_changed": _iso(29)},
        ]
        # Kitchen shop light (145W): ON 09:00-14:00 every day (5h/day daytime!)
        shop_rows = [
            {"entity_id": "light.shop", "state": "off", "last_changed": _iso(0)},
            {"entity_id": "light.shop", "state": "on", "last_changed": _iso(9)},
            {"entity_id": "light.shop", "state": "off", "last_changed": _iso(14)},
            {"entity_id": "light.shop", "state": "on", "last_changed": _iso(33)},
            {"entity_id": "light.shop", "state": "off", "last_changed": _iso(38)},
        ]
        hist = {
            "sensor.mains": tot_rows,
            "light.hallway": hall_rows,
            "light.shop": shop_rows,
        }
        model = {
            "total_sensor": "sensor.mains",
            "baseline_total": 180.0,
            "features": [
                {"name": "light.hallway", "members": ["light.hallway"], "area": "Hallway", "watts_total": 60.0, "model_type": "binary"},
                {"name": "light.shop", "members": ["light.shop"], "area": "Kitchen", "watts_total": 145.0, "model_type": "binary"},
            ],
            "metered_consumers": [],
        }
        ha_cfg = {"time_zone": "America/New_York", "country": "US", "currency": "USD", "latitude": 40.7128, "longitude": -74.006}

        audit = pe.build_energy_audit(model, hist, ha_config=ha_cfg, kwh_rate=0.25, now=t0 + dt.timedelta(hours=48))
        self.assertAlmostEqual(audit["span_hours"], 48.0, delta=0.1)
        # Shop light: 145W * 5h/day * 30d / 1000 = 21.75 kWh/mo
        top = {d["name"]: d for d in audit["top_devices"]}
        self.assertAlmostEqual(top["Shop"]["kwh_per_month"], 21.75, delta=0.5)
        self.assertAlmostEqual(top["Shop"]["daytime_hours_per_day"], 5.0, delta=0.2)
        # Hallway light: 60W * 5h/day * 30d / 1000 = 9.0 kWh/mo, 5h/night overnight
        self.assertAlmostEqual(top["Hallway"]["kwh_per_month"], 9.0, delta=0.3)
        self.assertAlmostEqual(top["Hallway"]["overnight_hours_per_day"], 5.0, delta=0.2)

        cats = {f["category"] for f in audit["findings"]}
        self.assertIn("overnight_on", cats)
        self.assertIn("daytime_lighting", cats)
        self.assertIn("phantom_baseline", cats)

        report = pe.format_energy_audit_report(audit)
        self.assertIn("Home Energy Audit", report)
        self.assertIn("Shop", report)
        self.assertIn("Hallway", report)

        # Prompt must include few-shot example, region/climate, and NOT raw GPS coordinates
        prompt = pe.build_ai_audit_prompt(audit)
        self.assertIn("EXAMPLE OF A GREAT REPORT", prompt)
        self.assertIn("US Northeast", prompt)
        self.assertNotIn("40.7128", prompt)
        self.assertNotIn("-74.006", prompt)

        # Large group (4+ devices) summarizes cleanly instead of listing every slug
        big_model = {
            "total_sensor": "sensor.total",
            "baseline_total_w": 50.0,
            "features": [
                {
                    "name": "group:a+b+c+d+e",
                    "members": [f"light.lr_{i}" for i in range(5)],
                    "area": "Living Room",
                    "watts_total": 120.0,
                }
            ],
            "metered_consumers": [],
        }
        big_hist = {
            "light.lr_0": [
                {"entity_id": "light.lr_0", "state": "on", "last_changed": (t0 + dt.timedelta(hours=1)).isoformat(), "attributes": {}},
                {"entity_id": "light.lr_0", "state": "off", "last_changed": (t0 + dt.timedelta(hours=5)).isoformat(), "attributes": {}},
            ]
        }
        big_audit = pe.build_energy_audit(big_model, big_hist, ha_config=ha_cfg, now=t0 + dt.timedelta(hours=48))
        self.assertEqual(big_audit["top_devices"][0]["name"], "a group of 5 lights in Living Room")

    def test_discover_ha_kwh_rate_direct_grid_source_and_subunit_conversion(self) -> None:
        # 1. Fixed price directly on the grid source (no flow_from wrapper)
        prefs = {
            "energy_sources": [
                {"type": "grid", "number_energy_price": 0.32},
            ]
        }
        wallbox_states = {
            "sensor.wallbox_price": {
                "entity_id": "sensor.wallbox_price",
                "state": "14.01",
                "attributes": {"unit_of_measurement": "ct/kWh"},
            }
        }
        rate = pe.discover_ha_kwh_rate(wallbox_states, prefs)
        self.assertIsNotNone(rate)
        self.assertAlmostEqual(rate[0], 0.32, places=4)
        self.assertEqual(rate[1], "ha_energy_dashboard")

        # 2. Sub-unit sensor fallback (ct/kWh) converts 14.01 ct/kWh -> 0.1401 EUR/kWh
        rate_sub = pe.discover_ha_kwh_rate(wallbox_states, None)
        self.assertIsNotNone(rate_sub)
        self.assertAlmostEqual(rate_sub[0], 0.1401, places=4)
        self.assertEqual(rate_sub[1], "ha_sensor:sensor.wallbox_price")

        # 3. Carbon intensity (gCO2eq/kWh, kg/kWh), gas, and export tariffs are rejected
        bad_states = {
            "sensor.co2_intensity": {
                "entity_id": "sensor.co2_intensity",
                "state": "35.0",
                "attributes": {"unit_of_measurement": "gCO2eq/kWh"},
            },
            "sensor.grid_kg": {
                "entity_id": "sensor.grid_kg",
                "state": "0.38",
                "attributes": {"unit_of_measurement": "kg/kWh"},
            },
            "sensor.gas_tariff": {
                "entity_id": "sensor.gas_tariff",
                "state": "0.11",
                "attributes": {"unit_of_measurement": "EUR/kWh"},
            },
            "sensor.solar_export_price": {
                "entity_id": "sensor.solar_export_price",
                "state": "0.08",
                "attributes": {"unit_of_measurement": "EUR/kWh"},
            },
            "sensor.electricity_import_price": {
                "entity_id": "sensor.electricity_import_price",
                "state": "0.31",
                "attributes": {"unit_of_measurement": "EUR/kWh"},
            },
        }
        rate_ok = pe.discover_ha_kwh_rate(bad_states, None)
        self.assertIsNotNone(rate_ok)
        self.assertAlmostEqual(rate_ok[0], 0.31, places=4)
        self.assertEqual(rate_ok[1], "ha_sensor:sensor.electricity_import_price")


if __name__ == "__main__":
    unittest.main()

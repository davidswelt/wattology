#!/usr/bin/env python3
"""Unit tests for wattology.core.trends (Open-Meteo, LTS merge, dual-axis SVG)."""

from __future__ import annotations

import datetime as dt
import unittest
from zoneinfo import ZoneInfo

import wattology as pe


class TestLongTermTrends(unittest.TestCase):
    def test_build_long_term_trend_and_dual_axis_svg(self) -> None:
        tz = ZoneInfo("America/New_York")
        # 6 months of realistic monthly energy + power stats
        months_data = [
            (2026, 2, 355.0, 527.0, 34.0),
            (2026, 3, 314.0, 421.0, 43.0),
            (2026, 4, 279.0, 387.0, 52.0),
            (2026, 5, 325.0, 436.0, 63.0),
            (2026, 6, 537.0, 741.0, 73.0),
            (2026, 7, 783.0, 1048.0, 79.0),
        ]
        power_rows = []
        energy_rows = []
        temps = {}
        for y, m, kwh, mean_w, temp_f in months_data:
            ts_ms = dt.datetime(y, m, 1, 0, 0, tzinfo=tz).timestamp() * 1000.0
            power_rows.append({"start": ts_ms, "mean": mean_w, "min": 135.0, "max": 8500.0})
            energy_rows.append({"start": ts_ms, "change": kwh})
            temps[f"{y:04d}-{m:02d}"] = temp_f

        ha_cfg = {"time_zone": "America/New_York", "country": "US", "latitude": 40.71, "longitude": -74.0}
        trend = pe.build_long_term_trend(
            power_rows,
            energy_rows,
            ha_config=ha_cfg,
            monthly_temps=temps,
            fetch_temps=False,
        )
        self.assertEqual(len(trend["months"]), 6)
        self.assertEqual(trend["temp_unit"], "°F")
        self.assertAlmostEqual(trend["total_kwh"], sum(x[2] for x in months_data), delta=0.5)
        self.assertEqual(trend["peak_month"]["label"], "Jul '26")
        self.assertEqual(trend["low_month"]["label"], "Apr '26")
        self.assertIsNotNone(trend["temp_corr"])
        self.assertGreater(trend["temp_corr"], 0.6)

        svg_bytes = pe.render_long_term_energy_svg(trend)
        svg_text = svg_bytes.decode("utf-8")
        self.assertTrue(svg_text.startswith("<svg "))
        self.assertIn("Long-Term Energy Usage", svg_text)
        self.assertIn("Outside Temperature", svg_text)
        self.assertIn("°F", svg_text)
        self.assertIn("prefers-color-scheme:dark", svg_text)
        self.assertIn('d="M ', svg_text)  # smooth cubic Bezier temp curve
        self.assertIn("Jul &#x27;26", svg_text)

    def test_energy_only_fallback_and_empty_svg(self) -> None:
        tz = ZoneInfo("Europe/Berlin")
        power_rows = [
            {"start": dt.datetime(2026, m, 1, tzinfo=tz).timestamp() * 1000.0, "mean": 400.0}
            for m in (1, 2, 3)
        ]
        trend = pe.build_long_term_trend(
            power_rows,
            ha_config={"time_zone": "Europe/Berlin", "country": "DE"},
            fetch_temps=False,
        )
        self.assertEqual(trend["temp_unit"], "°C")
        self.assertEqual(len(trend["months"]), 3)
        svg_text = pe.render_long_term_energy_svg(trend).decode("utf-8")
        self.assertNotIn("Outside Temperature", svg_text)
        self.assertIn("Monthly kWh", svg_text)

        empty_svg = pe.render_long_term_energy_svg({"months": []}).decode("utf-8")
        self.assertIn("Waiting for Home Assistant long-term energy statistics", empty_svg)

    def test_unit_scaling_kw_power_and_wh_mwh_energy(self) -> None:
        tz = ZoneInfo("UTC")
        jan_ts = dt.datetime(2026, 1, 1, tzinfo=tz).timestamp()
        # 1.0 kW average across 31-day January = 744.0 kWh (not 0.7 kWh!)
        t_kw = pe.build_long_term_trend(
            [{"start": jan_ts, "mean": 1.0}],
            ha_config={"time_zone": "UTC"},
            fetch_temps=False,
            power_unit="kW",
        )
        self.assertAlmostEqual(t_kw["months"][0]["mean_w"], 1000.0, places=1)
        self.assertAlmostEqual(t_kw["months"][0]["kwh"], 744.0, places=1)

        # 500,000 Wh energy change = 500.0 kWh (not 500,000 kWh!)
        t_wh = pe.build_long_term_trend(
            None,
            [{"start": jan_ts, "change": 500_000.0}],
            ha_config={"time_zone": "UTC"},
            fetch_temps=False,
            energy_unit="Wh",
        )
        self.assertAlmostEqual(t_wh["months"][0]["kwh"], 500.0, places=1)

        # 0.75 MWh energy change = 750.0 kWh (not 0.8 kWh!)
        t_mwh = pe.build_long_term_trend(
            None,
            [{"start": jan_ts, "change": 0.75}],
            ha_config={"time_zone": "UTC"},
            fetch_temps=False,
            energy_unit="MWh",
        )
        self.assertAlmostEqual(t_mwh["months"][0]["kwh"], 750.0, places=1)


if __name__ == "__main__":
    unittest.main()

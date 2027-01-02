#!/usr/bin/env python3
"""Unit tests for the Home Assistant custom_components/wattology integration.

Uses lightweight in-memory `homeassistant` and `voluptuous` stubs so the full
zero-conf ConfigFlow, Coordinator, live SensorEntity, ButtonEntity, and
anonymized Diagnostics flows are tested in milliseconds without installing HA.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import sys
import types
import unittest
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
COMP_DIR = REPO_ROOT / "custom_components" / "wattology"


def _install_ha_stubs() -> None:
    """Install minimal `homeassistant` and `voluptuous` stubs if HA is not installed."""
    if "voluptuous" not in sys.modules:
        vol = types.ModuleType("voluptuous")
        vol.Schema = lambda s: s
        vol.Optional = lambda k, default=None, description=None: k
        vol.Required = lambda k, default=None, description=None: k
        vol.Coerce = lambda t: t
        vol.In = lambda c: c
        sys.modules["voluptuous"] = vol

    if "homeassistant" in sys.modules:
        return

    def _mod(name: str) -> types.ModuleType:
        m = types.ModuleType(name)
        sys.modules[name] = m
        return m

    ha = _mod("homeassistant")
    core = _mod("homeassistant.core")
    core.HomeAssistant = object
    core.callback = lambda fn: fn

    const = _mod("homeassistant.const")
    const.EntityCategory = types.SimpleNamespace(CONFIG="config", DIAGNOSTIC="diagnostic")
    const.UnitOfPower = types.SimpleNamespace(WATT="W")
    const.UnitOfEnergy = types.SimpleNamespace(KILO_WATT_HOUR="kWh")

    ce = _mod("homeassistant.config_entries")
    ce.ConfigEntry = object
    ce.ConfigFlowResult = dict

    class _FakeConfigFlow:
        def __init_subclass__(cls, domain: str = "", **kwargs: Any) -> None:
            cls.domain = domain

        def __init__(self) -> None:
            self.hass: Any = None
            self._unique_id: str | None = None

        async def async_set_unique_id(self, uid: str) -> None:
            self._unique_id = uid

        def _abort_if_unique_id_configured(self) -> None:
            pass

        def async_show_form(self, **kwargs: Any) -> dict[str, Any]:
            return {"type": "form", **kwargs}

        def async_create_entry(self, **kwargs: Any) -> dict[str, Any]:
            return {"type": "create_entry", **kwargs}

        def async_update_reload_and_abort(self, entry: Any, **kwargs: Any) -> dict[str, Any]:
            if "options" in kwargs and entry is not None:
                entry.options = kwargs["options"]
            return {"type": "abort", "reason": "reconfigure_successful", **kwargs}

    class _FakeOptionsFlow:
        def async_show_menu(self, **kwargs: Any) -> dict[str, Any]:
            return {"type": "menu", **kwargs}

        def async_show_form(self, **kwargs: Any) -> dict[str, Any]:
            return {"type": "form", **kwargs}

        def async_create_entry(self, **kwargs: Any) -> dict[str, Any]:
            return {"type": "create_entry", **kwargs}

        def async_update_reload_and_abort(self, entry: Any, **kwargs: Any) -> dict[str, Any]:
            if "options" in kwargs and entry is not None:
                entry.options = kwargs["options"]
            return {"type": "abort", "reason": "reconfigure_successful", **kwargs}

    ce.ConfigFlow = _FakeConfigFlow
    ce.OptionsFlow = _FakeOptionsFlow

    _mod("homeassistant.components")
    sensor_mod = _mod("homeassistant.components.sensor")
    sensor_mod.SensorDeviceClass = types.SimpleNamespace(POWER="power", ENERGY="energy")
    sensor_mod.SensorStateClass = types.SimpleNamespace(
        MEASUREMENT="measurement", TOTAL_INCREASING="total_increasing"
    )

    class _FakeSensorEntity:
        def __init__(self) -> None:
            self.hass: Any = None
            self.written: int = 0

        async def async_added_to_hass(self) -> None:
            pass

        async def async_will_remove_from_hass(self) -> None:
            pass

        def async_write_ha_state(self) -> None:
            self.written += 1

    class _FakeRestoreSensor(_FakeSensorEntity):
        async def async_get_last_sensor_data(self) -> Any:
            return None

    sensor_mod.SensorEntity = _FakeSensorEntity
    sensor_mod.RestoreSensor = _FakeRestoreSensor

    btn_mod = _mod("homeassistant.components.button")
    btn_mod.ButtonEntity = object

    sw_mod = _mod("homeassistant.components.switch")

    class _FakeSwitchEntity:
        def async_write_ha_state(self) -> None:
            self.written = getattr(self, "written", 0) + 1

    sw_mod.SwitchEntity = _FakeSwitchEntity

    bs_mod = _mod("homeassistant.components.binary_sensor")
    bs_mod.BinarySensorDeviceClass = types.SimpleNamespace(POWER="power", RUNNING="running")

    class _FakeBinarySensorEntity:
        async def async_added_to_hass(self) -> None:
            pass

        async def async_will_remove_from_hass(self) -> None:
            pass

        def async_write_ha_state(self) -> None:
            self.written = getattr(self, "written", 0) + 1

        async def async_remove(self) -> None:
            self.removed = True

    bs_mod.BinarySensorEntity = _FakeBinarySensorEntity

    img_mod = _mod("homeassistant.components.image")

    class _FakeImageEntity:
        def __init__(self, hass: Any = None) -> None:
            self.hass = hass

    img_mod.ImageEntity = _FakeImageEntity

    _mod("homeassistant.helpers")
    dr_mod = _mod("homeassistant.helpers.device_registry")
    dr_mod.DeviceInfo = lambda **kw: kw
    ep_mod = _mod("homeassistant.helpers.entity_platform")
    ep_mod.AddEntitiesCallback = Any
    ev_mod = _mod("homeassistant.helpers.event")
    ev_mod.async_track_state_change_event = lambda hass, eids, cb: (lambda: None)
    ev_mod.async_track_time_interval = lambda hass, cb, interval: (lambda: None)
    ev_mod.async_call_later = lambda hass, delay, cb: (lambda: None)

    sel_mod = _mod("homeassistant.helpers.selector")
    sel_mod.EntitySelector = lambda cfg=None: cfg
    sel_mod.EntitySelectorConfig = lambda **kw: kw
    sel_mod.SelectSelector = lambda cfg=None: cfg
    sel_mod.SelectSelectorConfig = lambda **kw: kw
    sel_mod.SelectSelectorMode = types.SimpleNamespace(DROPDOWN="dropdown", LIST="list")
    sel_mod.NumberSelector = lambda cfg=None: cfg
    sel_mod.NumberSelectorConfig = lambda **kw: kw
    sel_mod.NumberSelectorMode = types.SimpleNamespace(BOX="box", SLIDER="slider")
    sel_mod.BooleanSelector = lambda cfg=None: {"boolean": cfg}

    def_mod = _mod("homeassistant.data_entry_flow")
    def_mod.section = lambda schema, options=None: {"section": schema, "options": options}

    rep_mod = _mod("homeassistant.components.repairs")

    class _FakeRepairsFlow:
        def __init__(self) -> None:
            self.hass: Any = None

        def async_show_form(self, **kwargs: Any) -> dict[str, Any]:
            return {"type": "form", **kwargs}

        def async_create_entry(self, **kwargs: Any) -> dict[str, Any]:
            return {"type": "create_entry", **kwargs}

    rep_mod.RepairsFlow = _FakeRepairsFlow

    ir_mod = _mod("homeassistant.helpers.issue_registry")
    ir_mod.IssueSeverity = types.SimpleNamespace(WARNING="warning", ERROR="error", CRITICAL="critical")
    ir_mod._created_issues = {}

    def _fake_create_issue(hass: Any, domain: str, issue_id: str, **kwargs: Any) -> None:
        ir_mod._created_issues[(domain, issue_id)] = kwargs

    def _fake_delete_issue(hass: Any, domain: str, issue_id: str) -> None:
        ir_mod._created_issues.pop((domain, issue_id), None)

    ir_mod.async_create_issue = _fake_create_issue
    ir_mod.async_delete_issue = _fake_delete_issue

    uc_mod = _mod("homeassistant.helpers.update_coordinator")

    class _FakeCoordinator:
        def __class_getitem__(cls, _item: Any) -> Any:
            return cls

        def __init__(self, hass: Any, logger: Any, name: str = "", update_interval: Any = None, config_entry: Any = None) -> None:
            self.hass = hass
            self.logger = logger
            self.name = name
            self.update_interval = update_interval
            self.config_entry = config_entry
            self.data: Any = None
            self._listeners: list[Any] = []

        def async_add_listener(self, cb: Any) -> Any:
            self._listeners.append(cb)
            return lambda: self._listeners.remove(cb)

        def async_set_updated_data(self, data: Any) -> None:
            self.data = data
            for cb in list(self._listeners):
                cb()

        async def async_refresh(self) -> None:
            data = await self._async_update_data()
            self.async_set_updated_data(data)

        async def async_request_refresh(self) -> None:
            await self.async_refresh()

    class _FakeCoordinatorEntity:
        def __class_getitem__(cls, _item: Any) -> Any:
            return cls

        def __init__(self, coordinator: Any) -> None:
            self.coordinator = coordinator
            self.hass: Any = None
            self.written: int = 0

        async def async_added_to_hass(self) -> None:
            pass

        async def async_will_remove_from_hass(self) -> None:
            pass

        def async_write_ha_state(self) -> None:
            self.written += 1

    uc_mod.DataUpdateCoordinator = _FakeCoordinator
    uc_mod.CoordinatorEntity = _FakeCoordinatorEntity

    ha.config_entries = ce


class _FakeHass:
    def __init__(self, states: list[dict[str, Any]]):
        self._states = states
        self.states = types.SimpleNamespace(async_all=lambda: list(self._states))
        self.config = types.SimpleNamespace(
            time_zone="America/New_York",
            country="US",
            currency="USD",
            latitude=40.7128,
            longitude=-74.006,
        )
        self.data: dict[str, Any] = {}

    async def async_add_executor_job(self, fn: Any, *args: Any) -> Any:
        return fn(*args)


class _FakeStore:
    def __init__(self, initial: dict[str, Any] | None = None):
        self.saved: dict[str, Any] | None = initial

    async def async_load(self) -> dict[str, Any] | None:
        return self.saved

    async def async_save(self, data: dict[str, Any]) -> None:
        self.saved = data


class TestHAComponent(unittest.TestCase):
    def test_hacs_manifest_and_translations_valid(self) -> None:
        hacs = json.loads((REPO_ROOT / "hacs.json").read_text(encoding="utf-8"))
        self.assertEqual(hacs["name"], "Wattology")
        self.assertTrue(hacs["render_readme"])

        manifest = json.loads((COMP_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["domain"], "wattology")
        self.assertTrue(manifest["config_flow"])
        self.assertTrue(manifest["single_config_entry"])
        self.assertEqual(manifest["iot_class"], "calculated")
        self.assertIn("recorder", manifest["dependencies"])
        self.assertIn("energy", manifest["after_dependencies"])
        self.assertTrue(any(r.startswith("numpy") for r in manifest["requirements"]))
        # Hassfest requires `domain`, `name`, then remaining keys in strict alphabetical order
        m_keys = list(manifest.keys())
        self.assertEqual(m_keys[:2], ["domain", "name"])
        self.assertEqual(m_keys[2:], sorted(m_keys[2:]))
        from custom_components.wattology.const import INTEGRATION_VERSION
        self.assertEqual(INTEGRATION_VERSION, manifest["version"])

        strings = json.loads((COMP_DIR / "strings.json").read_text(encoding="utf-8"))
        en = json.loads((COMP_DIR / "translations" / "en.json").read_text(encoding="utf-8"))

        def _resolve_refs(obj: Any, root: dict[str, Any]) -> Any:
            if isinstance(obj, dict):
                return {k: _resolve_refs(v, root) for k, v in obj.items()}
            if isinstance(obj, str) and obj.startswith("[%key:component::wattology::") and obj.endswith("%]"):
                cur: Any = root
                for part in obj[len("[%key:component::wattology::") : -2].split("::"):
                    cur = cur[part]
                return cur
            return obj

        self.assertEqual(_resolve_refs(strings, strings), en)
        self.assertNotIn("[%key:", (COMP_DIR / "translations" / "en.json").read_text(encoding="utf-8"))
        self.assertIn("user", strings["config"]["step"])
        self.assertIn("init", strings["options"]["step"])

        # icons.json schema & MDI icon prefix validation
        icons = json.loads((COMP_DIR / "icons.json").read_text(encoding="utf-8"))
        ent_icons = icons.get("entity") or {}
        for plat in ("sensor", "binary_sensor", "button", "switch", "image"):
            self.assertIn(plat, ent_icons)
            for tkey, spec in ent_icons[plat].items():
                self.assertTrue(str(spec.get("default", "")).startswith("mdi:"), f"{plat}.{tkey}")
                for st_val, st_icon in (spec.get("state") or {}).items():
                    self.assertTrue(str(st_icon).startswith("mdi:"), f"{plat}.{tkey}.{st_val}")

        # Brand icon assets (light + dark, 1x 256x256 and 2x 512x512 PNGs)
        import struct
        brand_dir = COMP_DIR / "brand"
        for fname, expected_dim in (
            ("icon.png", 256),
            ("icon@2x.png", 512),
            ("dark_icon.png", 256),
            ("dark_icon@2x.png", 512),
        ):
            raw = (brand_dir / fname).read_bytes()
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n", fname)
            w, h = struct.unpack(">II", raw[16:24])
            self.assertEqual((w, h), (expected_dim, expected_dim), fname)

    def test_zero_conf_flow_coordinator_sensors_and_anonymized_diagnostics(self) -> None:
        _install_ha_stubs()
        from custom_components.wattology.button import RunEnergyAuditButton
        from custom_components.wattology.config_flow import (
            WattologyConfigFlow,
            WattologyOptionsFlow,
        )
        from custom_components.wattology.const import DASHBOARD_URL_PATH
        from custom_components.wattology.coordinator import WattologyCoordinator
        from custom_components.wattology.dashboard import build_wattology_dashboard_config
        from custom_components.wattology.diagnostics import build_anonymized_diagnostics
        from custom_components.wattology.image import LongTermEnergyImageEntity
        from custom_components.wattology.sensor import (
            AggregatePowerSensor,
            CumulativeEnergySensor,
            RoomEstimatedPowerSensor,
            WattologyStatusSensor,
        )
        from custom_components.wattology.switch import ShowACPhasesSwitch

        # Synthetic 3-phase house with 2 lights
        rng = np.random.default_rng(11)
        n = 240
        t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        ts_iso = [(t0 + dt.timedelta(seconds=20 * i)).isoformat() for i in range(n)]
        x_k = np.zeros(n, dtype=float)
        x_l = np.zeros(n, dtype=float)
        for s in range(20, n - 20, 40):
            x_k[s : s + 18] = 1.0
        for s in range(10, n - 20, 50):
            x_l[s : s + 22] = 1.0
        y_a = 30.0 + 60.0 * x_k + rng.normal(0.0, 0.4, n)
        y_b = 40.0 + rng.normal(0.0, 0.4, n)
        y_c = 100.0 + 120.0 * x_l + rng.normal(0.0, 0.4, n)
        y_tot = y_a + y_b + y_c

        def _rows(eid: str, vals: np.ndarray, is_dev: bool = False) -> list[dict[str, Any]]:
            return [
                {
                    "entity_id": eid,
                    "state": ("on" if v > 0.5 else "off") if is_dev else f"{float(v):.2f}",
                    "last_changed": ts_iso[i],
                    "attributes": {} if is_dev else {"unit_of_measurement": "W"},
                }
                for i, v in enumerate(vals)
            ]

        states = [
            {"entity_id": "sensor.power_clamp_meter_power", "state": "230.0", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.power_clamp_meter_power_a", "state": "90.0", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.power_clamp_meter_power_b", "state": "40.0", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.power_clamp_meter_power_c", "state": "100.0", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "light.kitchen_main", "state": "on", "attributes": {"friendly_name": "Kitchen Main", "supported_color_modes": ["onoff"]}},
            {"entity_id": "light.living_lamp", "state": "off", "attributes": {"friendly_name": "Living Lamp", "supported_color_modes": ["onoff"]}},
        ]
        hist_db = {
            "sensor.power_clamp_meter_power": _rows("sensor.power_clamp_meter_power", y_tot),
            "sensor.power_clamp_meter_power_a": _rows("sensor.power_clamp_meter_power_a", y_a),
            "sensor.power_clamp_meter_power_b": _rows("sensor.power_clamp_meter_power_b", y_b),
            "sensor.power_clamp_meter_power_c": _rows("sensor.power_clamp_meter_power_c", y_c),
            "light.kitchen_main": _rows("light.kitchen_main", x_k, is_dev=True),
            "light.living_lamp": _rows("light.living_lamp", x_l, is_dev=True),
        }

        hass = _FakeHass(states)

        async def _run() -> None:
            # 1. Zero-conf ConfigFlow: empty form -> 1-click Submit creates entry with data={}
            flow = WattologyConfigFlow()
            flow.hass = hass
            form = await flow.async_step_user(None)
            self.assertEqual(form["type"], "form")
            self.assertIn("3-phase", form["description_placeholders"]["detected_summary"])
            created = await flow.async_step_user({})
            self.assertEqual(created["type"], "create_entry")
            self.assertEqual(created["data"], {})

            # 2. Cold-start safety: empty history -> status='warming_up' without raising
            entry = types.SimpleNamespace(entry_id="entry_1", data={}, options={})
            store = _FakeStore()
            coord_cold = WattologyCoordinator(
                hass, entry, store=store, history_fn=lambda _h, _s, _e, _ids: {}
            )
            self.assertFalse(await coord_cold.async_load_persisted())
            await coord_cold.async_refresh()
            self.assertEqual(coord_cold.status, "warming_up")
            self.assertIsNone(coord_cold.model)

            # 3. Full background refit + persistence to `.storage` + long-term SVG chart
            fake_stats = {
                "sensor.power_clamp_meter_power": [
                    {"start": dt.datetime(2026, m, 1, tzinfo=dt.timezone.utc).timestamp() * 1000.0, "mean": 450.0 + m * 30.0}
                    for m in (1, 2, 3, 4)
                ]
            }
            coord = WattologyCoordinator(
                hass,
                entry,
                store=store,
                history_fn=lambda _h, _s, _e, ids: {i: hist_db.get(i, []) for i in ids},
                stats_fn=lambda _h, _ids: fake_stats,
                fetch_temps=False,
            )
            await coord.async_refresh()
            self.assertEqual(coord.status, "ready")
            self.assertIsNotNone(coord.model)
            self.assertIsNotNone(store.saved)
            self.assertIsNotNone(coord.long_term_svg)

            img_e = LongTermEnergyImageEntity(hass, coord, entry.entry_id)
            svg_bytes = await img_e.async_image()
            self.assertIsNotNone(svg_bytes)
            assert svg_bytes is not None
            self.assertIn(b"<svg ", svg_bytes)
            self.assertEqual(len(img_e.extra_state_attributes["months"]), 4)

            # 4. Instant persisted boot on restart (no refit needed, manual-only by default!)
            coord_boot = WattologyCoordinator(hass, entry, store=store)
            self.assertIsNone(coord_boot.update_interval)
            self.assertTrue(await coord_boot.async_load_persisted())
            self.assertEqual(coord_boot.status, "ready")
            self.assertIsNotNone(coord_boot.long_term_svg)

            # 5. Live SensorEntities compute accurate Wattages from hass.states
            status_s = WattologyStatusSensor(coord_boot, entry.entry_id)
            self.assertEqual(status_s.native_value, "ready")
            self.assertEqual(status_s.extra_state_attributes["topology"], "3-phase")

            room_s = RoomEstimatedPowerSensor(coord_boot, entry.entry_id, "Unassigned")
            self.assertAlmostEqual(room_s.native_value, 60.0, delta=4.0)
            tot_s = AggregatePowerSensor(coord_boot, entry.entry_id, "estimated_total_w", "Est Total", "est_tot")
            self.assertAlmostEqual(tot_s.native_value, 230.0, delta=6.0)

            # 6. Native CumulativeEnergySensor integrates trapezoidally and resets to 0
            en_s = CumulativeEnergySensor(coord_boot, entry.entry_id, area="Unassigned")
            en_s.integrate_sample(1000.0, now_monotonic=100.0)
            en_s.integrate_sample(1000.0, now_monotonic=1900.0)  # 0.5h at 1000 W = 0.5 kWh
            self.assertAlmostEqual(en_s.native_value, 0.5, places=3)
            en_s.reset_energy()
            self.assertEqual(en_s.native_value, 0.0)

            # 7. ShowACPhasesSwitch toggles dashboard visibility state
            sw = ShowACPhasesSwitch(coord_boot, entry.entry_id)
            self.assertFalse(sw.is_on)
            await sw.async_turn_on()
            self.assertTrue(sw.is_on)
            await sw.async_turn_off()
            self.assertFalse(sw.is_on)

            # 7b. Run AI Audit button is unavailable (greyed out) until an ai_task.* entity exists
            audit_btn = RunEnergyAuditButton(coord_boot, entry.entry_id)
            self.assertFalse(audit_btn.available)
            hass._states.append({"entity_id": "ai_task.google_ai_task", "state": "2026-12-20T00:00:00Z", "attributes": {}})
            self.assertTrue(audit_btn.available)

            # 8. Auto-generated Wattology dashboard includes Overview (5 sections) + Settings view
            self.assertIn("-", DASHBOARD_URL_PATH)
            dash = build_wattology_dashboard_config(
                entities={
                    "estimated_total": "sensor.wattology_estimated_total_power",
                    "baseline_power": "sensor.wattology_house_baseline_power",
                    "baseline_energy": "sensor.wattology_house_baseline_energy",
                    "unaccounted": "sensor.wattology_unaccounted_power",
                    "status": "sensor.wattology_status",
                    "long_term_image": "image.wattology_long_term_energy",
                    "reset_energy": "button.wattology_reset_cumulative_energy",
                    "refit_model": "button.wattology_refit_power_model_now",
                    "run_audit": "button.wattology_run_energy_audit",
                    "show_phases": "switch.wattology_show_ac_phases",
                },
                model=coord_boot.model,
            )
            self.assertEqual(len(dash["views"]), 2)
            self.assertEqual(dash["views"][1]["path"], "settings")
            self.assertEqual(dash["views"][1]["cards"][0]["type"], "custom:wattology-settings-card")
            sections = dash["views"][0]["sections"]
            headings = [s["cards"][0]["heading"] for s in sections]
            self.assertEqual(
                headings,
                ["Whole House", "Mains", "Rooms", "Top Consumers", "Long-Term Analysis", "AI Energy Audit"],
            )
            wh_cards = sections[0]["cards"]
            self.assertEqual(wh_cards[1]["type"], "custom:wattology-house-card")
            lt_cards = sections[-2]["cards"]
            self.assertEqual(lt_cards[1]["type"], "custom:wattology-long-term-card")
            self.assertEqual(lt_cards[1]["entity"], "image.wattology_long_term_energy")

            # 8b. Gear icon (OptionsFlow) opens multi-device overrides directly
            hass.data.setdefault("wattology", {})[entry.entry_id] = coord_boot
            hass.config_entries = types.SimpleNamespace(async_entries=lambda _d: [entry])
            opt_flow = WattologyOptionsFlow()
            opt_flow.hass = hass
            opt_flow.config_entry = entry
            ov_form = await opt_flow.async_step_init()
            self.assertEqual(ov_form["type"], "form")
            self.assertEqual(ov_form["step_id"], "init")
            self.assertIn("Unassigned", opt_flow._section_key_map)
            unassigned_fields = opt_flow._section_key_map["Unassigned"]
            k_lbl = next(lbl for lbl, k in unassigned_fields.items() if k == "light.kitchen_main")
            l_lbl = next(lbl for lbl, k in unassigned_fields.items() if k == "light.living_lamp")
            # Override TWO devices in a single Submit
            ov_saved = await opt_flow.async_step_init(
                {"Unassigned": {k_lbl: 95.0, l_lbl: 140.0}}
            )
            self.assertEqual(ov_saved["type"], "create_entry")
            self.assertEqual(ov_saved["data"]["device_overrides"]["light.kitchen_main"], 95.0)
            self.assertEqual(ov_saved["data"]["device_overrides"]["light.living_lamp"], 140.0)
            entry.options = ov_saved["data"]
            live_ov = coord_boot.compute_live_rooms(force=True)
            self.assertAlmostEqual(live_ov["rooms"]["Unassigned"], 95.0, delta=1.0)

            # 8c. ⋮ -> Reconfigure re-detects topology fresh, shows confirmation, keeps device overrides,
            #     and schedules a fresh-start refit on reload!
            reconf_flow = WattologyConfigFlow()
            reconf_flow.hass = hass
            reconf_form = await reconf_flow.async_step_reconfigure()
            self.assertEqual(reconf_form["type"], "form")
            self.assertEqual(reconf_form["step_id"], "reconfigure")
            self.assertIn("3-phase", reconf_form["description_placeholders"]["topology_overview"])
            self.assertEqual(reconf_flow._detected_setup["total"], "sensor.power_clamp_meter_power")
            # Saving Reconfigure preserves overrides and flags _pending_fresh_refit for reload
            reconf_done = await reconf_flow.async_step_reconfigure(
                {
                    "total_sensor": "sensor.power_clamp_meter_power",
                    "phase_sensors": ["sensor.power_clamp_meter_power_a"],
                    "metered_sensors": [],
                    "domains": ["light", "switch"],
                    "kwh_rate": 0.25,
                }
            )
            self.assertEqual(reconf_done["type"], "abort")
            self.assertEqual(reconf_done["reason"], "reconfigure_successful")
            self.assertEqual(entry.options["device_overrides"]["light.kitchen_main"], 95.0)
            self.assertEqual(entry.options["device_overrides"]["light.living_lamp"], 140.0)
            self.assertEqual(entry.options["kwh_rate"], 0.25)
            self.assertEqual(hass.data["wattology"].pop("_pending_fresh_refit", None), entry.entry_id)

            # Clearing one override by leaving it blank removes only that device
            opt_flow2 = WattologyOptionsFlow()
            opt_flow2.hass = hass
            opt_flow2.config_entry = entry
            await opt_flow2.async_step_init()
            ov_partial = await opt_flow2.async_step_init({"Unassigned": {l_lbl: 140.0}})
            self.assertNotIn("light.kitchen_main", ov_partial["data"]["device_overrides"])
            self.assertEqual(ov_partial["data"]["device_overrides"]["light.living_lamp"], 140.0)

            # 8d. WebSocket settings payload + clamped wattage refit pins clamped load & refits others
            from custom_components.wattology.websocket_api import build_settings_payload

            # Add a simulated Wattology output sensor to ensure it is filtered out of meter pickers
            hass._states.append({
                "entity_id": "sensor.house_baseline_power",
                "state": "170.0",
                "attributes": {"device_class": "power", "unit_of_measurement": "W", "wattology_role": "baseline_power"},
            })
            entry.options = {"device_overrides": {"light.kitchen_main": 60.0}}
            ws_payload = build_settings_payload(hass)
            self.assertEqual(ws_payload["topology"]["topology"], "3-phase")
            self.assertIsNotNone(ws_payload["topology"]["r2"])
            self.assertIsNotNone(ws_payload["topology"]["mae"])
            self.assertEqual(ws_payload["options"]["device_overrides"]["light.kitchen_main"], 60.0)
            self.assertTrue(any(s["entity_id"] == "sensor.power_clamp_meter_power" for s in ws_payload["power_sensors"]))
            self.assertFalse(any(s["entity_id"] == "sensor.house_baseline_power" for s in ws_payload["power_sensors"]))

            coord_clamped = WattologyCoordinator(
                hass,
                entry,
                store=_FakeStore(),
                history_fn=lambda _h, _s, _e, ids: {i: hist_db.get(i, []) for i in ids},
                stats_fn=lambda _h, _ids: fake_stats,
                fetch_temps=False,
            )
            await coord_clamped.async_refresh()
            clamped_fit = (coord_clamped.model or {}).get("fit") or {}
            # No __clamped__:* keys may leak into persisted fit metadata
            self.assertFalse(any(k.startswith("__clamped__:") for k in (clamped_fit.get("metered_phase_splits") or {})))
            by_member = {
                f["members"][0]: f
                for f in (coord_clamped.model or {}).get("features", [])
                if len(f.get("members") or []) == 1
            }
            self.assertAlmostEqual(by_member["light.kitchen_main"]["watts_total"], 60.0, delta=0.1)
            # Clamped light on Phase A should route predominantly to Phase A, not uniform 20/20/20
            self.assertGreater(by_member["light.kitchen_main"]["watts_by_phase"]["sensor.power_clamp_meter_power_a"], 50.0)
            self.assertAlmostEqual(by_member["light.living_lamp"]["watts_total"], 120.0, delta=4.0)

            # 9. Anonymized diagnostics redact all entity names, last_error IDs & GPS coordinates
            coord_boot.last_error = "No history for sensor.secret_main_meter"
            diag = build_anonymized_diagnostics(coord_boot)
            diag_str = json.dumps(diag)
            self.assertEqual(diag["topology"]["type"], "3-phase")
            self.assertNotIn("light.kitchen_main", diag_str)
            self.assertNotIn("sensor.secret_main_meter", diag_str)
            self.assertNotIn("40.7128", diag_str)
            self.assertNotIn("-74.006", diag_str)

        asyncio.run(_run())

    def test_edge_cases_kw_total_zero_rows_and_net_solar_trends(self) -> None:
        from custom_components.wattology.core.model import build_event_dataset, build_features
        from custom_components.wattology.core.trends import build_long_term_trend, render_long_term_energy_svg

        # 1. kW total_sensor is normalized to W
        hist_kw = {
            "sensor.tot_kw": [
                {"state": "1.5", "last_changed": "2026-01-01T00:00:00Z", "attributes": {"unit_of_measurement": "kW"}},
                {"state": "2.0", "last_changed": "2026-01-01T00:01:00Z", "attributes": {"unit_of_measurement": "kW"}},
            ],
            "light.a": [
                {"state": "off", "last_changed": "2026-01-01T00:00:00Z", "attributes": {}},
                {"state": "on", "last_changed": "2026-01-01T00:01:00Z", "attributes": {}},
            ],
        }
        _t, _X, _yp, ytot, _st, _ym = build_event_dataset(
            hist_kw, ["light.a"], "sensor.tot_kw", [], guard_seconds=0.0
        )
        self.assertEqual(len(ytot), 2)
        self.assertAlmostEqual(float(ytot[0]), 1500.0, places=1)
        self.assertAlmostEqual(float(ytot[1]), 2000.0, places=1)

        # 2. 0 kept rows (e.g. all dropped by blackout) returns 2D (0, n_dev) and does not crash build_features
        t_start = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc).timestamp()
        _t0, X0, _yp0, _yt0, _st0, _ym0 = build_event_dataset(
            hist_kw,
            ["light.a"],
            "sensor.tot_kw",
            [],
            guard_seconds=0.0,
            blackout_windows=[(t_start - 10.0, t_start + 300.0)],
        )
        self.assertEqual(X0.shape, (0, 1))
        Xf0, grps0, _unobs = build_features(X0, ["light.a"], {})
        self.assertEqual(Xf0.shape[0], 0)
        self.assertEqual(grps0, [])

        # 3. Net solar-export (negative mean) and NaN values clamp cleanly in SVG
        trend = build_long_term_trend(
            [
                {"start": dt.datetime(2026, 5, 1, tzinfo=dt.timezone.utc).timestamp() * 1000.0, "mean": -120.0},
                {"start": dt.datetime(2026, 6, 1, tzinfo=dt.timezone.utc).timestamp() * 1000.0, "mean": float("nan")},
                {"start": dt.datetime(2026, 7, 1, tzinfo=dt.timezone.utc).timestamp() * 1000.0, "mean": 450.0},
            ],
            fetch_temps=False,
        )
        self.assertEqual(len(trend["months"]), 2)
        self.assertEqual(trend["months"][0]["kwh"], 0.0)
        svg = render_long_term_energy_svg(trend)
        self.assertIn(b"<svg ", svg)
        self.assertNotIn(b'height="-', svg)

    def test_manual_topology_roundtrip_all_layouts_including_hybrid(self) -> None:
        from custom_components.wattology.core.topology import (
            compile_manual_topology,
            extract_circuit_phase_map,
        )

        # 1. Hybrid: 2 main phases + 120V circuit on L1 + 240V dryer on L1+L2
        hybrid = compile_manual_topology(
            "sensor.main_total",
            ["sensor.phase_l1", "sensor.phase_l2"],
            {
                "sensor.kitchen_ct": ["sensor.phase_l1"],
                "sensor.dryer_ct": ["sensor.phase_l1", "sensor.phase_l2"],
            },
        )
        self.assertEqual(hybrid["topology"], "hybrid")
        self.assertEqual(hybrid["parent_phase_sensors"], ["sensor.phase_l1", "sensor.phase_l2"])
        self.assertEqual(hybrid["monitored_circuits"], ["sensor.kitchen_ct", "sensor.dryer_ct"])
        v_res = hybrid["virtual_phase_residuals"]
        self.assertEqual(v_res["virtual:unmonitored_phase_l1"]["subtract"]["sensor.kitchen_ct"], 1.0)
        self.assertEqual(v_res["virtual:unmonitored_phase_l1"]["subtract"]["sensor.dryer_ct"], 0.5)
        self.assertEqual(v_res["virtual:unmonitored_phase_l2"]["subtract"]["sensor.dryer_ct"], 0.5)

        # Exact 1-to-1 round-trip back to UI fields
        rt_phases, rt_circuits = extract_circuit_phase_map(hybrid)
        self.assertEqual(rt_phases, ["sensor.phase_l1", "sensor.phase_l2"])
        self.assertEqual(
            rt_circuits,
            {
                "sensor.kitchen_ct": ["sensor.phase_l1"],
                "sensor.dryer_ct": ["sensor.phase_l1", "sensor.phase_l2"],
            },
        )

        # 2. Pure per-circuit with whole-house total
        pc = compile_manual_topology(
            "sensor.main_total",
            [],
            {"sensor.ct_1": [], "sensor.ct_2": []},
        )
        self.assertEqual(pc["topology"], "per-circuit")
        self.assertIn("virtual:unmonitored", pc["phase_sensors"])
        pc_phases, pc_circuits = extract_circuit_phase_map(pc)
        self.assertEqual(pc_phases, [])
        self.assertEqual(pc_circuits, {"sensor.ct_1": [], "sensor.ct_2": []})

    def test_incremental_kalman_warm_start_and_carry_forward(self) -> None:
        from custom_components.wattology.core.model import (
            FeatureGroup,
            apply_incremental_warm_start,
            extract_uncertain_devices,
        )

        prev_model = {
            "features": [
                {
                    "name": "light.kitchen",
                    "members": ["light.kitchen"],
                    "area": "Kitchen",
                    "watts_total": 150.0,
                    "watts_by_phase": {"sensor.old_a": 150.0, "sensor.old_b": 0.0},
                    "dominant_phases": ["A"],
                    "watts_var": 16.0,
                    "watts_se": 4.0,
                    "transition_count": 20,
                },
                {
                    "name": "light.guest_room",
                    "members": ["light.guest_room"],
                    "area": "Guest Room",
                    "watts_total": 80.0,
                    "watts_by_phase": {"sensor.old_a": 0.0, "sensor.old_b": 80.0},
                    "dominant_phases": ["B"],
                    "watts_var": 25.0,
                    "watts_se": 5.0,
                    "transition_count": 8,
                },
                {
                    "name": "light.deleted_fixture",
                    "members": ["light.deleted_fixture"],
                    "area": "Hallway",
                    "watts_total": 60.0,
                    "watts_by_phase": {"sensor.old_a": 60.0},
                    "dominant_phases": ["A"],
                    "watts_var": 25.0,
                    "watts_se": 5.0,
                    "transition_count": 5,
                },
            ]
        }

        # New window: light.kitchen had 1 noisy toggle (100 W, var=900) on NEW meter channels;
        # light.guest_room had 0 toggles (unobserved); light.deleted_fixture was removed from HA.
        new_groups = [
            FeatureGroup(
                name="light.kitchen",
                members=["light.kitchen"],
                area="Kitchen",
                watts_total=100.0,
                watts_by_phase={"sensor.new_l1": 100.0, "sensor.new_l2": 0.0},
                dominant_phases=["L1"],
                watts_var=900.0,
                watts_se=30.0,
                transition_count=1,
            ),
        ]
        states_by_id = {
            "light.kitchen": {"entity_id": "light.kitchen", "state": "off", "attributes": {"friendly_name": "Kitchen"}},
            "light.guest_room": {"entity_id": "light.guest_room", "state": "off", "attributes": {"friendly_name": "Guest Room"}},
        }
        merged, rem_unobs = apply_incremental_warm_start(
            new_groups,
            ["light.guest_room"],
            prev_model,
            states_by_id,
            ["sensor.new_l1", "sensor.new_l2"],
        )
        by_name = {g.name: g for g in merged}

        # 1. Noisy 1-toggle observation stays anchored close to strong 150 W prior and keeps new L1 phase
        self.assertGreater(by_name["light.kitchen"].watts_total, 135.0)
        self.assertAlmostEqual(
            by_name["light.kitchen"].watts_by_phase["sensor.new_l1"],
            by_name["light.kitchen"].watts_total,
            delta=0.1,
        )
        self.assertLess(by_name["light.kitchen"].watts_se or 999.0, 20.0)

        # 2. Unobserved guest_room is carried forward with watts_total=80W, but old phase split cleared on topology change
        self.assertIn("light.guest_room", by_name)
        self.assertTrue(by_name["light.guest_room"].carried_forward)
        self.assertAlmostEqual(by_name["light.guest_room"].watts_total, 80.0, delta=0.1)
        self.assertEqual(by_name["light.guest_room"].watts_by_phase, {})
        self.assertNotIn("light.guest_room", rem_unobs)

        # 3. Deleted HA entity is NOT carried forward
        self.assertNotIn("light.deleted_fixture", by_name)

        # 4. High-SE device surfaces in extract_uncertain_devices
        noisy = FeatureGroup(
            name="light.patio",
            members=["light.patio"],
            area="Patio",
            watts_total=50.0,
            watts_var=900.0,
            watts_se=30.0,
        )
        unc = extract_uncertain_devices(merged + [noisy], states_by_id)
        self.assertTrue(any(u["key"] == "light.patio" for u in unc))

    def test_memory_aware_dataset_row_safeguard(self) -> None:
        from custom_components.wattology.core.model import (
            build_event_dataset,
            compute_max_dataset_rows,
        )

        # Low-RAM Pi (300 MB avail) gets a smaller row budget than a 16 GB server
        rows_pi, mb_pi = compute_max_dataset_rows(100, 3, avail_bytes=300 * 1024 * 1024)
        rows_srv, mb_srv = compute_max_dataset_rows(100, 3, avail_bytes=16 * 1024 * 1024 * 1024)
        self.assertGreater(rows_srv, rows_pi)
        self.assertGreaterEqual(mb_pi, 32.0)
        self.assertLessEqual(mb_srv, 256.0)

        # Stride downsampling keeps <= max_rows while preserving the full time span
        t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        hist = {
            "sensor.tot": [
                {"state": str(100 + (i % 50)), "last_changed": (t0 + dt.timedelta(seconds=i)).isoformat(), "attributes": {"unit_of_measurement": "W"}}
                for i in range(500)
            ],
            "light.a": [
                {"state": "off", "last_changed": t0.isoformat(), "attributes": {}},
                {"state": "on", "last_changed": (t0 + dt.timedelta(seconds=250)).isoformat(), "attributes": {}},
            ],
        }
        ts, _X, _yp, _yt, stats, _ym = build_event_dataset(
            hist, ["light.a"], "sensor.tot", [], guard_seconds=0.0, max_rows=50
        )
        self.assertLessEqual(len(ts), 50)
        self.assertEqual(stats["raw_meter_events"], 500)
        self.assertEqual(stats["downsample_stride"], 10)
        # Full time span preserved (first ~0s, last ~490s)
        self.assertGreater(float(ts[-1] - ts[0]), 450.0)

    def test_chatty_sensor_deadband_thinning_and_compact_series(self) -> None:
        from custom_components.wattology.core.model import CompactSeries, _extract_watts_series
        from custom_components.wattology.ha_native import _compact_sensor_rows

        t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        # 17,280 rows over 24h oscillating 1 W <-> 2 W every 5s, with a 1500 W burst in the middle
        rows = []
        for i in range(17280):
            ts_iso = (t0 + dt.timedelta(seconds=5 * i)).isoformat()
            if 8000 <= i < 8100:
                val = 1500.0 + (i % 2)  # 1500 W <-> 1501 W
            else:
                val = 1.0 + (i % 2)  # 1 W <-> 2 W chatty noise
            rows.append({"state": str(val), "last_changed": ts_iso, "attributes": {"unit_of_measurement": "W"}})

        cs = _compact_sensor_rows(rows, default_unit="W")
        self.assertIsInstance(cs, CompactSeries)
        # >95% reduction: 17,280 rows -> ~290 heartbeats + 2 step edges
        self.assertLess(len(cs), 400)
        # Real 1500 W charging step is preserved
        self.assertGreater(float(cs.vals.max()), 1499.0)
        self.assertLess(float(cs.vals.min()), 2.5)
        # Transparently readable by _extract_watts_series
        pts = _extract_watts_series(cs)
        self.assertEqual(len(pts), len(cs))

        # Unit conversion: kW -> W
        kw_rows = [
            {"state": "1.25", "last_changed": t0.isoformat(), "attributes": {"unit_of_measurement": "kW"}},
            {"state": "2.50", "last_changed": (t0 + dt.timedelta(seconds=10)).isoformat(), "attributes": {}},
        ]
        cs_kw = _compact_sensor_rows(kw_rows, default_unit="kW")
        self.assertEqual(len(cs_kw), 2)
        self.assertAlmostEqual(float(cs_kw.vals[0]), 1250.0, places=2)
        self.assertAlmostEqual(float(cs_kw.vals[1]), 2500.0, places=2)

        # High baseline load (8000 W) still preserves a 10 W LED step AND retains final valid row before unavailable
        high_load_rows = [
            {"state": "8000.0", "last_changed": t0.isoformat()},
            {"state": "8010.0", "last_changed": (t0 + dt.timedelta(seconds=10)).isoformat()},
            {"state": "8011.0", "last_changed": (t0 + dt.timedelta(seconds=20)).isoformat()},
            {"state": "unavailable", "last_changed": (t0 + dt.timedelta(seconds=30)).isoformat()},
        ]
        cs_hi = _compact_sensor_rows(high_load_rows, default_unit="W")
        self.assertIn(8010.0, cs_hi.vals.tolist())
        self.assertAlmostEqual(float(cs_hi.vals[-1]), 8011.0, places=1)

        # Green-refactor-green edge cases: all-unavailable -> empty; single valid row -> not duplicated;
        # sub-deadband chatter still thinned while heartbeat (>=300s) emits.
        cs_unavail = _compact_sensor_rows([
            {"state": "unavailable", "last_changed": t0.isoformat()},
            {"state": "unknown", "last_changed": (t0 + dt.timedelta(seconds=10)).isoformat()},
        ])
        self.assertEqual(len(cs_unavail), 0)

        cs_single = _compact_sensor_rows([
            {"state": "42.0", "last_changed": t0.isoformat()},
            {"state": "unavailable", "last_changed": (t0 + dt.timedelta(seconds=10)).isoformat()},
        ])
        self.assertEqual(len(cs_single), 1)
        self.assertAlmostEqual(float(cs_single.vals[0]), 42.0, places=1)

        chatter_rows = [
            {"state": "1.0" if i % 2 == 0 else "2.0", "last_changed": (t0 + dt.timedelta(seconds=10 * i)).isoformat()}
            for i in range(40)
        ]
        cs_chat = _compact_sensor_rows(chatter_rows, default_unit="W")
        # 40 rows over 390s -> first + 1 heartbeat at 300s + final valid = 3 rows (heavy thinning preserved)
        self.assertLessEqual(len(cs_chat), 4)
        self.assertAlmostEqual(float(cs_chat.vals[-1]), 2.0, places=1)

    def test_native_history_trim_and_recording_replay_compat(self) -> None:
        _install_ha_stubs()
        from custom_components.wattology.core.model import CompactSeries
        from custom_components.wattology.core.replay import RecordingHAInterface
        from custom_components.wattology.ha_native import NativeHAInterface

        t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        t1 = t0 + dt.timedelta(minutes=5)
        snapshot = {
            "states": [
                {"entity_id": "sensor.total_power", "state": "200", "attributes": {"unit_of_measurement": "W"}},
                {"entity_id": "light.kitchen", "state": "on", "attributes": {"brightness": 128}},
                {"entity_id": "switch.fan", "state": "on", "attributes": {}},
            ],
            "area_map": {},
            "device_map": {},
            "ha_config": {},
        }

        def _fake_hist(_hass: Any, _start: dt.datetime, _end: dt.datetime, eids: list[str]) -> dict[str, list[dict[str, Any]]]:
            full = {
                "sensor.total_power": [
                    {"state": "200", "last_changed": t0.isoformat(), "attributes": {"unit_of_measurement": "W", "friendly_name": "Huge Bloat" * 10}},
                    {"state": "350", "last_changed": t1.isoformat(), "attributes": {"unit_of_measurement": "W"}},
                ],
                "light.kitchen": [
                    {"state": "on", "last_changed": t0.isoformat(), "last_updated": t0.isoformat(), "attributes": {"brightness": 100, "rgb_color": [255, 0, 0], "supported_color_modes": ["rgb"]}},
                    # Mid-session brightness change: last_changed stays frozen at t0, last_updated advances to t1
                    {"state": "on", "last_changed": t0.isoformat(), "last_updated": t1.isoformat(), "attributes": {"brightness": 255}},
                ],
                "switch.fan": [
                    {"state": "on", "last_changed": t0.isoformat(), "attributes": {"friendly_name": "Fan", "icon": "mdi:fan"}},
                ],
            }
            return {e: full[e] for e in eids if e in full}

        native = NativeHAInterface(_FakeHass(snapshot["states"]), snapshot, history_fn=_fake_hist)
        rec = RecordingHAInterface(native)
        res = rec.get_history(["sensor.total_power", "light.kitchen", "switch.fan"], t0, t1)

        # Native returns CompactSeries for sensors, brightness-only for lights, no attrs for switches
        self.assertIsInstance(res["sensor.total_power"], CompactSeries)
        self.assertEqual(res["light.kitchen"][0].get("attributes"), {"brightness": 100})
        self.assertEqual(res["light.kitchen"][1].get("attributes"), {"brightness": 255})
        # Mid-session dimming preserves last_updated (t1), not frozen last_changed (t0)
        self.assertEqual(res["light.kitchen"][1]["last_changed"], t1.isoformat())
        self.assertNotIn("attributes", res["switch.fan"][0])

        # RecordingHAInterface expands CompactSeries into JSON-serializable dicts
        dumped = json.dumps(rec.recorded_history)
        self.assertIn("sensor.total_power", dumped)
        self.assertEqual(len(rec.recorded_history["sensor.total_power"]), 2)
        self.assertEqual(rec.recorded_history["sensor.total_power"][0]["attributes"]["unit_of_measurement"], "W")

    def test_topology_prefetch_48h_and_low_ram_initial_fit_cap(self) -> None:
        from unittest.mock import patch
        from custom_components.wattology.core import backends
        from custom_components.wattology.core.backends import (
            FitConfig,
            HAInterface,
            MemoryModelStore,
            PowerEstimator,
        )

        end = dt.datetime(2026, 1, 15, tzinfo=dt.timezone.utc)
        t_start_10d = end - dt.timedelta(hours=240.0)
        history_calls: list[tuple[list[str], float]] = []

        # Build synthetic 10-day series (every 30 min = 480 points)
        n = 480
        ts_list = [t_start_10d + dt.timedelta(minutes=30 * i) for i in range(n)]
        light_on = [1 if (i % 6) in (2, 3) else 0 for i in range(n)]
        states = [
            {"entity_id": "sensor.whole_house_power", "state": "200", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Whole House Power"}},
            {"entity_id": "sensor.p1_piekvermogen", "state": "4500", "attributes": {"device_class": "power", "unit_of_measurement": "W", "friendly_name": "Piekvermogen"}},
            {"entity_id": "light.desk", "state": "off", "attributes": {"friendly_name": "Desk Light"}},
        ]
        all_hist = {
            "sensor.whole_house_power": [
                {"state": str(200.0 + 100.0 * light_on[i]), "last_changed": ts_list[i].isoformat(), "attributes": {"unit_of_measurement": "W"}}
                for i in range(n)
            ],
            "sensor.p1_piekvermogen": [
                {"state": "4500.0", "last_changed": ts_list[i].isoformat(), "attributes": {"unit_of_measurement": "W"}}
                for i in range(n)
            ],
            "light.desk": [
                {"state": "on" if light_on[i] else "off", "last_changed": ts_list[i].isoformat(), "attributes": {}}
                for i in range(n)
            ],
        }

        class _TrackingHA(HAInterface):
            def get_states(self) -> list[dict[str, Any]]:
                return list(states)

            def get_area_map(self) -> dict[str, str]:
                return {"light.desk": "Office"}

            def get_device_map(self) -> dict[str, str]:
                # Put peak sensor on same device as whole-house meter so it's excluded from metered consumers
                return {"sensor.whole_house_power": "dev_meter", "sensor.p1_piekvermogen": "dev_meter"}

            def get_history(self, entity_ids: list[str], start: dt.datetime, end_dt: dt.datetime, progress_cb: Any = None) -> dict[str, list[dict[str, Any]]]:
                span_h = (end_dt - start).total_seconds() / 3600.0
                history_calls.append((list(entity_ids), round(span_h, 1)))
                return {
                    eid: [r for r in all_hist.get(eid, []) if r["last_changed"] >= start.isoformat()]
                    for eid in entity_ids
                }

        store = MemoryModelStore()
        est = PowerEstimator(_TrackingHA(), store)

        # 1. On a 2.0 GB host with no saved model, initial fit caps 240h -> 120h,
        #    and topology prefetch uses 48h and excludes peak sensor from the full fetch.
        with patch.object(backends, "_detect_total_ram_gb", return_value=2.0):
            est.fit(FitConfig(hours=240.0, total_sensor="auto", phase_sensors="auto", guard_seconds=0.0), now=end)

        self.assertEqual(len(history_calls), 2)
        topo_eids, topo_span = history_calls[0]
        full_eids, full_span = history_calls[1]
        self.assertLessEqual(topo_span, 48.0)
        self.assertIn("sensor.p1_piekvermogen", topo_eids)
        self.assertAlmostEqual(full_span, 120.0, places=1)
        self.assertNotIn("sensor.p1_piekvermogen", full_eids)

        # 2. Once a model is saved, subsequent refits use the full 240h window even on 2.0 GB RAM
        history_calls.clear()
        with patch.object(backends, "_detect_total_ram_gb", return_value=2.0):
            est.fit(FitConfig(hours=240.0, total_sensor="auto", phase_sensors="auto", guard_seconds=0.0), now=end)
        self.assertAlmostEqual(history_calls[1][1], 240.0, places=1)

    def test_recorder_job_exception_does_not_retry_on_general_executor(self) -> None:
        _install_ha_stubs()
        from custom_components.wattology.coordinator import WattologyCoordinator

        calls = 0

        def _failing_job() -> None:
            nonlocal calls
            calls += 1
            raise ValueError("simulated fit error")

        class _FakeRecorder:
            async def async_add_executor_job(self, fn: Any, *args: Any) -> Any:
                return fn(*args)

        rec_mod = types.ModuleType("homeassistant.components.recorder")
        rec_mod.get_instance = lambda _hass: _FakeRecorder()
        prev_rec = sys.modules.get("homeassistant.components.recorder")
        sys.modules["homeassistant.components.recorder"] = rec_mod
        try:
            hass = _FakeHass([])
            entry = types.SimpleNamespace(entry_id="test_rec_exc", data={}, options={})
            coord = WattologyCoordinator(hass, entry, store=_FakeStore())

            async def _run() -> None:
                with self.assertRaises(ValueError):
                    await coord._async_run_recorder_job(_failing_job)

            asyncio.run(_run())
            self.assertEqual(calls, 1)
        finally:
            if prev_rec is None:
                sys.modules.pop("homeassistant.components.recorder", None)
            else:
                sys.modules["homeassistant.components.recorder"] = prev_rec

    def test_live_sensor_throttling_and_unchanged_state_suppression(self) -> None:
        _install_ha_stubs()
        from unittest.mock import patch
        from custom_components.wattology import coordinator as coord_mod
        from custom_components.wattology.coordinator import WattologyCoordinator
        from custom_components.wattology.sensor import (
            CumulativeEnergySensor,
            RoomEstimatedPowerSensor,
        )

        scheduled_flushes: list[Any] = []

        def _fake_call_later(_hass: Any, _delay: float, cb: Any) -> Any:
            scheduled_flushes.append(cb)
            return lambda: None

        states = [
            {"entity_id": "sensor.tot", "state": "200.0", "attributes": {"unit_of_measurement": "W"}},
            {"entity_id": "light.k", "state": "on", "attributes": {}},
        ]
        hass = _FakeHass(states)
        entry = types.SimpleNamespace(entry_id="test_throttle", data={}, options={})
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())
        coord.model = {
            "total_sensor": "sensor.tot",
            "phase_sensors": [],
            "baseline_total": 100.0,
            "metered_consumers": [],
            "features": [
                {"name": "light.k", "members": ["light.k"], "area": "Kitchen", "watts_total": 100.0, "model_type": "binary", "dominant_phases": []},
            ],
        }

        room_s = RoomEstimatedPowerSensor(coord, entry.entry_id, "Kitchen")
        energy_s = CumulativeEnergySensor(coord, entry.entry_id, area="Kitchen")
        dispatches = 0

        def _on_live(live: Any) -> None:
            nonlocal dispatches
            dispatches += 1
            room_s._on_live_update(live)
            energy_s._on_live_update(live)

        coord._live_listeners.append(_on_live)

        # Simulate 60 rapid 1-second meter ticks within 10s
        fake_now = [1000.0]
        with patch.object(coord_mod, "async_call_later", _fake_call_later), \
             patch.object(coord_mod.time, "monotonic", lambda: fake_now[0]):
            for i in range(60):
                fake_now[0] = 1000.0 + 0.1 * i
                coord._on_live_tick()

            # Only 1 immediate dispatch + 1 trailing-edge flush scheduled (not 60!)
            self.assertEqual(dispatches, 1)
            self.assertEqual(len(scheduled_flushes), 1)
            self.assertEqual(room_s.written, 1)
            self.assertEqual(energy_s.written, 1)

            # Flush fires after 10s with unchanged kitchen power -> 0 new room writes!
            fake_now[0] = 1010.5
            scheduled_flushes.pop()(None)
            self.assertEqual(dispatches, 2)
            self.assertEqual(room_s.written, 1)

            # Now kitchen light turns off -> next dispatch writes the new room state
            states[1]["state"] = "off"
            fake_now[0] = 1021.0
            coord._on_live_tick()
            self.assertEqual(dispatches, 3)
            self.assertEqual(room_s.written, 2)
            self.assertEqual(room_s.native_value, 0.0)

    def test_async_unload_entry_calls_async_unload_platforms(self) -> None:
        _install_ha_stubs()
        from custom_components.wattology import async_unload_entry
        from custom_components.wattology.const import DOMAIN, PLATFORMS

        unloaded: list[tuple[Any, Any]] = []
        shutdown_called = False

        class _StrictConfigEntries:
            async def async_unload_platforms(self, entry: Any, platforms: Any) -> bool:
                unloaded.append((entry, tuple(platforms)))
                return True

        class _FakeCoord:
            def async_shutdown_listeners(self) -> None:
                nonlocal shutdown_called
                shutdown_called = True

        hass = _FakeHass([])
        hass.config_entries = _StrictConfigEntries()
        entry = types.SimpleNamespace(entry_id="test_unload_id", data={}, options={})
        hass.data[DOMAIN] = {entry.entry_id: _FakeCoord()}

        ok = asyncio.run(async_unload_entry(hass, entry))
        self.assertTrue(ok)
        self.assertTrue(shutdown_called)
        self.assertEqual(unloaded, [(entry, PLATFORMS)])
        self.assertNotIn(entry.entry_id, hass.data[DOMAIN])

    def test_async_setup_entry_schedules_initial_fit_in_background(self) -> None:
        _install_ha_stubs()
        from unittest.mock import AsyncMock, patch
        import custom_components.wattology as init_mod
        from custom_components.wattology.const import DOMAIN, PLATFORMS

        scheduled_coros: list[Any] = []
        forwarded: list[Any] = []

        class _SetupHass(_FakeHass):
            is_running = True

            def __init__(self) -> None:
                super().__init__([])
                self.config_entries = types.SimpleNamespace(
                    async_forward_entry_setups=self._forward
                )

            async def _forward(self, entry: Any, platforms: Any) -> None:
                forwarded.append(tuple(platforms))

            def async_create_task(self, coro: Any) -> Any:
                scheduled_coros.append(coro)
                return coro

        hass = _SetupHass()
        entry = types.SimpleNamespace(
            entry_id="test_bg_setup",
            data={},
            options={},
            async_on_unload=lambda cb: None,
            add_update_listener=lambda cb: (lambda: None),
        )

        class _StubCoord:
            model = None

            def __init__(self, _hass: Any, _entry: Any) -> None:
                self._hass = _hass
                self.refresh_called = False
                self.request_refresh_called = False

            def async_shutdown_listeners(self) -> None:
                pass

            def create_background_task(self, coro: Any, _name: str) -> Any:
                return self._hass.async_create_task(coro)

            async def async_load_persisted(self) -> bool:
                return False

            async def async_refresh(self) -> None:
                self.refresh_called = True
                raise AssertionError("async_setup_entry must not block on async_refresh()")

            async def async_request_refresh(self) -> None:
                self.request_refresh_called = True

            def async_add_listener(self, _cb: Any) -> Any:
                return lambda: None

        with patch("custom_components.wattology.coordinator.WattologyCoordinator", _StubCoord), \
             patch("custom_components.wattology.websocket_api.async_register_websocket_commands", lambda _h: None), \
             patch("custom_components.wattology.dashboard.async_register_settings_card_frontend", AsyncMock(return_value=True)), \
             patch("custom_components.wattology.dashboard.async_ensure_wattology_dashboard", AsyncMock(return_value=True)):
            ok = asyncio.run(init_mod.async_setup_entry(hass, entry))
            self.assertTrue(ok)
            self.assertEqual(forwarded, [PLATFORMS])
            coord = hass.data[DOMAIN][entry.entry_id]
            self.assertFalse(coord.refresh_called)
            # Initial fit + initial dashboard sync are both scheduled as background tasks
            self.assertEqual(len(scheduled_coros), 2)
            # Clean up unawaited coroutines
            for c in scheduled_coros:
                c.close()

    def test_snapshot_captures_entity_categories_from_registry(self) -> None:
        _install_ha_stubs()
        from custom_components.wattology.ha_native import NativeHAInterface, snapshot_ha_context

        class _FakeCatEnum:
            def __init__(self, value: str) -> None:
                self.value = value

        ent_entries = {
            "switch.cam_notify": types.SimpleNamespace(
                entity_id="switch.cam_notify", device_id="dev1", area_id=None, entity_category=_FakeCatEnum("config")
            ),
            "switch.plug_led": types.SimpleNamespace(
                entity_id="switch.plug_led", device_id="dev1", area_id=None, entity_category="diagnostic"
            ),
            "switch.kettle": types.SimpleNamespace(
                entity_id="switch.kettle", device_id="dev2", area_id=None, entity_category=None
            ),
        }

        er_mod = types.ModuleType("homeassistant.helpers.entity_registry")
        er_mod.async_get = lambda _h: types.SimpleNamespace(entities=ent_entries)
        dr_mod = types.ModuleType("homeassistant.helpers.device_registry")
        dr_mod.async_get = lambda _h: types.SimpleNamespace(async_get=lambda _d: None)
        ar_mod = types.ModuleType("homeassistant.helpers.area_registry")
        ar_mod.async_get = lambda _h: types.SimpleNamespace(async_get_area=lambda _a: None)

        prev = {k: sys.modules.get(k) for k in (
            "homeassistant.helpers.entity_registry",
            "homeassistant.helpers.device_registry",
            "homeassistant.helpers.area_registry",
        )}
        sys.modules["homeassistant.helpers.entity_registry"] = er_mod
        sys.modules["homeassistant.helpers.device_registry"] = dr_mod
        sys.modules["homeassistant.helpers.area_registry"] = ar_mod
        try:
            hass = _FakeHass([])
            snap = snapshot_ha_context(hass)
            self.assertEqual(
                snap["entity_category_map"],
                {"switch.cam_notify": "config", "switch.plug_led": "diagnostic"},
            )
            ha = NativeHAInterface(hass, snap)
            self.assertEqual(ha.get_entity_category_map(), snap["entity_category_map"])
        finally:
            for k, v in prev.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_fetch_monthly_long_term_stats_requests_w_kwh_units(self) -> None:
        _install_ha_stubs()
        from custom_components.wattology.ha_native import fetch_monthly_long_term_stats

        captured: dict[str, Any] = {}
        stats_mod = types.ModuleType("homeassistant.components.recorder.statistics")

        def _fake_stats(_hass: Any, _start: Any, _end: Any, **kwargs: Any) -> dict[str, list[Any]]:
            captured.update(kwargs)
            return {"sensor.total_kw": []}

        stats_mod.statistics_during_period = _fake_stats
        rec_mod = sys.modules.get("homeassistant.components.recorder") or types.ModuleType("homeassistant.components.recorder")
        rec_mod.statistics = stats_mod
        prev_rec = sys.modules.get("homeassistant.components.recorder")
        prev_stats = sys.modules.get("homeassistant.components.recorder.statistics")
        sys.modules["homeassistant.components.recorder"] = rec_mod
        sys.modules["homeassistant.components.recorder.statistics"] = stats_mod
        try:
            fetch_monthly_long_term_stats(_FakeHass([]), ["sensor.total_kw", "sensor.total_wh"])
            self.assertEqual(captured.get("units"), {"power": "W", "energy": "kWh"})
        finally:
            if prev_rec is None:
                sys.modules.pop("homeassistant.components.recorder", None)
            else:
                sys.modules["homeassistant.components.recorder"] = prev_rec
            if prev_stats is None:
                sys.modules.pop("homeassistant.components.recorder.statistics", None)
            else:
                sys.modules["homeassistant.components.recorder.statistics"] = prev_stats

    def test_coordinator_tracks_parent_phases_for_virtual_total(self) -> None:
        _install_ha_stubs()
        from custom_components.wattology.coordinator import WattologyCoordinator

        hass = _FakeHass([])
        entry = types.SimpleNamespace(entry_id="test_vtot_track", data={}, options={})
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())
        coord.model = {
            "total_sensor": "virtual:sum_of_phases",
            "phase_sensors": ["sensor.circuit_1", "virtual:unmonitored_phase_a", "sensor.phase_b"],
            "parent_phase_sensors": ["sensor.phase_a", "sensor.phase_b"],
            "monitored_circuits": ["sensor.circuit_1"],
            "features": [],
            "metered_consumers": [],
        }
        tracked = coord.get_tracked_entity_ids()
        self.assertIn("sensor.phase_a", tracked)
        self.assertIn("sensor.phase_b", tracked)
        self.assertIn("sensor.circuit_1", tracked)
        self.assertNotIn("virtual:sum_of_phases", tracked)
        self.assertNotIn("virtual:unmonitored_phase_a", tracked)

    def test_lovelace_resource_dedup_extra_js_cleanup_and_uninstall_panel_removal(self) -> None:
        _install_ha_stubs()
        import custom_components.wattology as init_mod
        from custom_components.wattology.const import DASHBOARD_URL_PATH, SETTINGS_CARD_URL
        from custom_components.wattology.dashboard import async_register_settings_card_frontend

        added_extra: list[str] = []
        removed_extra: list[str] = []
        removed_panels: list[str] = []

        fe_mod = types.ModuleType("homeassistant.components.frontend")
        fe_mod.add_extra_js_url = lambda _h, u: added_extra.append(u)
        fe_mod.remove_extra_js_url = lambda _h, u: removed_extra.append(u)
        fe_mod.async_remove_panel = lambda _h, p: removed_panels.append(p)
        prev_fe = sys.modules.get("homeassistant.components.frontend")
        sys.modules["homeassistant.components.frontend"] = fe_mod

        class _FakeResources:
            def __init__(self) -> None:
                self.loaded = False
                self._items = [
                    {"id": "r1", "res_type": "module", "url": f"{SETTINGS_CARD_URL}?v=14"},
                    {"id": "r2", "res_type": "module", "url": f"{SETTINGS_CARD_URL}?v=15"},
                ]

            async def async_load(self) -> None:
                self.loaded = True

            def async_items(self) -> list[dict[str, Any]]:
                return list(self._items) if self.loaded else []

            async def async_create_item(self, item: dict[str, Any]) -> dict[str, Any]:
                self._items.append({"id": "new", **item})
                return item

            async def async_update_item(self, rid: str, item: dict[str, Any]) -> None:
                for it in self._items:
                    if it["id"] == rid:
                        it.update(item)

            async def async_delete_item(self, rid: str) -> None:
                self._items = [it for it in self._items if it["id"] != rid]

        try:
            hass = _FakeHass([])
            res_col = _FakeResources()
            hass.data["lovelace"] = {"resources": res_col, "dashboards": {}}
            hass.data["wattology_extra_js_urls"] = [f"{SETTINGS_CARD_URL}?v=old"]

            ok = asyncio.run(async_register_settings_card_frontend(hass))
            self.assertTrue(ok)
            # Duplicate storage resource pruned, primary updated, stale extra_js removed, no duplicate extra_js added
            self.assertEqual(len(res_col._items), 1)
            self.assertEqual(added_extra, [])
            self.assertEqual(removed_extra, [f"{SETTINGS_CARD_URL}?v=old"])

            # Simulate uninstall with unloaded resources -> must load, delete resource, and remove sidebar panel
            res_col.loaded = False
            entry = types.SimpleNamespace(entry_id="test_rm_id", data={}, options={})
            asyncio.run(init_mod.async_remove_entry(hass, entry))
            self.assertEqual(res_col._items, [])
            self.assertEqual(removed_panels, [DASHBOARD_URL_PATH])
        finally:
            if prev_fe is None:
                sys.modules.pop("homeassistant.components.frontend", None)
            else:
                sys.modules["homeassistant.components.frontend"] = prev_fe

    def test_coordinator_shutdown_guard_and_cancellation_status(self) -> None:
        _install_ha_stubs()
        from custom_components.wattology.coordinator import WattologyCoordinator

        store = _FakeStore()
        hass = _FakeHass([])
        entry = types.SimpleNamespace(entry_id="test_shutdown_guard", data={}, options={})
        coord = WattologyCoordinator(hass, entry, store=store)

        # 1. Shutting down mid-fit prevents persisting model or leaking listeners
        async def _fake_fit_then_shutdown(_fn: Any, *_args: Any) -> dict[str, Any]:
            await coord.async_shutdown()
            return {"total_sensor": "sensor.tot", "phase_sensors": [], "features": []}

        coord._async_run_recorder_job = _fake_fit_then_shutdown  # type: ignore[method-assign]
        asyncio.run(coord._async_update_data())
        self.assertIsNone(store.saved)
        self.assertIsNone(coord.model)
        self.assertIsNone(coord._unsub_state_listener)

        # 2. CancelledError during fit restores status instead of getting stuck in "learning"
        coord2 = WattologyCoordinator(hass, entry, store=_FakeStore())
        coord2.status = "ready"
        coord2.model = {"total_sensor": "sensor.tot"}

        async def _cancel_fit(_fn: Any, *_args: Any) -> dict[str, Any]:
            raise asyncio.CancelledError()

        coord2._async_run_recorder_job = _cancel_fit  # type: ignore[method-assign]

        async def _run_cancel() -> None:
            with self.assertRaises(asyncio.CancelledError):
                await coord2._async_update_data()

        asyncio.run(_run_cancel())
        self.assertEqual(coord2.status, "ready")

    def test_ws_save_and_reset_topology_trigger_refit_and_use_history_detection(self) -> None:
        _install_ha_stubs()
        from unittest.mock import AsyncMock, patch
        from custom_components.wattology.const import CONF_DEVICE_OVERRIDES, CONF_TOTAL_SENSOR, DOMAIN
        from custom_components.wattology import websocket_api as ws_mod

        handlers: dict[str, Any] = {}
        schemas: dict[str, Any] = {}
        ws_stub = types.ModuleType("homeassistant.components.websocket_api")

        def _capture_ws_cmd(schema: Any) -> Any:
            def _dec(fn: Any) -> Any:
                schemas[fn.__name__] = schema
                return fn
            return _dec

        ws_stub.websocket_command = _capture_ws_cmd
        ws_stub.require_admin = lambda fn: fn
        ws_stub.async_response = lambda fn: fn
        ws_stub.async_register_command = lambda _h, fn: handlers.__setitem__(fn.__name__, fn)
        prev_ws = sys.modules.get("homeassistant.components.websocket_api")
        sys.modules["homeassistant.components.websocket_api"] = ws_stub

        refit_tasks: list[tuple[str, str, Any]] = []

        class _StubCoord:
            model: dict[str, Any] | None = None
            status = "ready"

            def create_background_task(self, coro: Any, name: str) -> Any:
                kind = "fresh" if getattr(coro, "__name__", "") == "async_request_fresh_refresh" else "warm"
                refit_tasks.append((name, kind, coro))
                return coro

            async def async_request_refresh(self) -> None:
                pass

            async def async_request_fresh_refresh(self) -> None:
                pass

            def _refresh_live_subscription(self) -> None:
                pass

            def compute_live_rooms(self, *, force: bool = False) -> None:
                return None

            def _build_payload(self) -> dict[str, Any]:
                return {}

            def async_set_updated_data(self, _d: Any) -> None:
                pass

        class _FakeConn:
            def __init__(self) -> None:
                self.results: list[dict[str, Any]] = []

            def send_result(self, _id: int, payload: dict[str, Any]) -> None:
                self.results.append(payload)

            def send_error(self, _id: int, code: str, msg: str) -> None:
                raise AssertionError(f"Unexpected WS error {code}: {msg}")

        try:
            hass = _FakeHass([])
            entry = types.SimpleNamespace(
                entry_id="ws_entry_1",
                data={},
                options={CONF_DEVICE_OVERRIDES: {"light.a": 42.0}},
            )
            coord = _StubCoord()
            hass.config_entries = types.SimpleNamespace(async_entries=lambda _d: [entry])
            hass.data[DOMAIN] = {entry.entry_id: coord}
            ws_mod.async_register_websocket_commands(hass)

            conn = _FakeConn()
            # 1. Saving a new total_sensor triggers a fresh-start background refit
            asyncio.run(handlers["ws_save_topology"](hass, conn, {
                "id": 1,
                "total_sensor": "sensor.new_meter",
                "phase_sensors": [],
                "circuit_sensors": {},
                "metered_sensors": [],
                "domains": ["light"],
                "kwh_rate": 0.25,
            }))
            self.assertTrue(conn.results[-1]["refit_started"])
            self.assertEqual(len(refit_tasks), 1)
            self.assertEqual(refit_tasks[-1][1], "fresh")
            refit_tasks[-1][2].close()
            refit_tasks.clear()

            # 1b. Tweaking metered_sensors/domains while keeping the same total_sensor triggers
            #     an incremental warm-start refit (preserving rarely-used devices)
            asyncio.run(handlers["ws_save_topology"](hass, conn, {
                "id": 11,
                "total_sensor": "sensor.new_meter",
                "phase_sensors": [],
                "circuit_sensors": {},
                "metered_sensors": ["sensor.fridge_plug"],
                "domains": ["light", "switch"],
                "kwh_rate": 0.25,
            }))
            self.assertTrue(conn.results[-1]["refit_started"])
            self.assertEqual(len(refit_tasks), 1)
            self.assertEqual(refit_tasks[-1][1], "warm")
            refit_tasks[-1][2].close()
            refit_tasks.clear()

            # 1c. When existing option is "auto" and model learned sensor.new_meter, saving
            #     sensor.new_meter with a new metered plug is STILL a warm-start (total didn't change)
            entry.options[CONF_TOTAL_SENSOR] = "auto"
            coord.model = {"total_sensor": "sensor.new_meter"}
            asyncio.run(handlers["ws_save_topology"](hass, conn, {
                "id": 12,
                "total_sensor": "sensor.new_meter",
                "phase_sensors": [],
                "circuit_sensors": {},
                "metered_sensors": ["sensor.fridge_plug", "sensor.washer_plug"],
                "domains": ["light", "switch"],
                "kwh_rate": 0.25,
            }))
            self.assertTrue(conn.results[-1]["refit_started"])
            self.assertEqual(len(refit_tasks), 1)
            self.assertEqual(refit_tasks[-1][1], "warm")
            refit_tasks[-1][2].close()
            refit_tasks.clear()

            # 2. Saving tariff-only change does NOT trigger a refit
            asyncio.run(handlers["ws_save_topology"](hass, conn, {
                "id": 2,
                "total_sensor": "sensor.new_meter",
                "phase_sensors": [],
                "circuit_sensors": {},
                "metered_sensors": ["sensor.fridge_plug", "sensor.washer_plug"],
                "domains": ["light", "switch"],
                "kwh_rate": 0.30,
            }))
            self.assertFalse(conn.results[-1]["refit_started"])
            self.assertEqual(len(refit_tasks), 0)

            # 3. Reset with apply=False uses history-verified detection without mutating entry.options
            mock_hist_topo = AsyncMock(return_value={
                "topology": "single",
                "total_sensor": "sensor.detected_meter",
                "phase_sensors": [],
                "_detected_metered": ["sensor.detected_plug"],
            })
            with patch.object(ws_mod, "_async_detect_topology_with_history", mock_hist_topo):
                asyncio.run(handlers["ws_reset_topology"](hass, conn, {"id": 3, "apply": False}))
                self.assertEqual(mock_hist_topo.await_count, 1)
                self.assertEqual(entry.options[CONF_TOTAL_SENSOR], "sensor.new_meter")
                self.assertEqual(conn.results[-1]["detected"]["total_sensor"], "sensor.detected_meter")
                self.assertEqual(conn.results[-1]["detected"]["metered_sensors"], ["sensor.detected_plug"])
                self.assertFalse(conn.results[-1]["refit_started"])

                # 4. Reset with apply=True resets options to "auto" (preserving overrides) and triggers fresh refit
                asyncio.run(handlers["ws_reset_topology"](hass, conn, {"id": 4, "apply": True}))
                self.assertEqual(entry.options[CONF_TOTAL_SENSOR], "auto")
                self.assertEqual(entry.options[CONF_DEVICE_OVERRIDES], {"light.a": 42.0})
                self.assertTrue(conn.results[-1]["refit_started"])
                self.assertEqual(len(refit_tasks), 1)
                self.assertEqual(refit_tasks[-1][1], "fresh")
                refit_tasks[-1][2].close()
        finally:
            if prev_ws is None:
                sys.modules.pop("homeassistant.components.websocket_api", None)
            else:
                sys.modules["homeassistant.components.websocket_api"] = prev_ws

    def test_cumulative_energy_left_riemann_step_and_no_reserved_last_reset(self) -> None:
        _install_ha_stubs()
        from custom_components.wattology.coordinator import WattologyCoordinator
        from custom_components.wattology.sensor import CumulativeEnergySensor

        hass = _FakeHass([])
        entry = types.SimpleNamespace(entry_id="test_energy_step", data={}, options={})
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())
        en = CumulativeEnergySensor(coord, entry.entry_id, area="Kitchen")

        # 0 W for 60s, then 1000 W turns ON at t=60 -> must NOT accrue phantom energy before turn-on!
        en.integrate_sample(0.0, now_monotonic=0.0)
        en.integrate_sample(1000.0, now_monotonic=60.0)
        self.assertAlmostEqual(en.native_value, 0.0, places=4)

        # Stays at 1000 W for 1800s (0.5 h) then turns OFF -> accrues exactly 0.500 kWh
        en.integrate_sample(0.0, now_monotonic=1860.0)
        self.assertAlmostEqual(en.native_value, 0.5, places=3)

        # None sample clears integration state so a later reading does not integrate across an outage
        en.integrate_sample(1000.0, now_monotonic=1860.0)
        en.integrate_sample(None, now_monotonic=1900.0)
        en.integrate_sample(1000.0, now_monotonic=2500.0)
        self.assertAlmostEqual(en.native_value, 0.5, places=3)

        # Reset must NOT expose HA's reserved "last_reset" attribute on TOTAL_INCREASING sensor
        en.reset_energy()
        self.assertEqual(en.native_value, 0.0)
        attrs = en.extra_state_attributes
        self.assertNotIn("last_reset", attrs)
        self.assertIn("wattology_last_reset", attrs)

    def test_reconfigure_suggested_value_reset_and_malformed_overrides_guard(self) -> None:
        from unittest.mock import AsyncMock, patch

        _install_ha_stubs()
        import custom_components.wattology.config_flow as cf_mod
        from custom_components.wattology.const import (
            CONF_CIRCUIT_SENSORS,
            CONF_DEVICE_OVERRIDES,
            CONF_DOMAINS,
            CONF_HOURS,
            CONF_KWH_RATE,
            CONF_METERED_SENSORS,
            CONF_PHASE_SENSORS,
            CONF_TOTAL_SENSOR,
        )
        from custom_components.wattology.coordinator import WattologyCoordinator

        hass = _FakeHass([
            {"entity_id": "sensor.grid_total", "state": "500", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.phase_a", "state": "250", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.phase_b", "state": "250", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.circuit_hvac", "state": "120", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
        ])
        entry = types.SimpleNamespace(
            entry_id="test_reconf_entry",
            data={},
            options={
                CONF_TOTAL_SENSOR: "sensor.grid_total",
                CONF_PHASE_SENSORS: ["sensor.phase_a"],
                CONF_CIRCUIT_SENSORS: {"sensor.stale_circuit": ["sensor.phase_a"]},
                CONF_METERED_SENSORS: ["sensor.stale_plug"],
                CONF_HOURS: 72.0,
                CONF_DEVICE_OVERRIDES: {
                    "light.ok": 25.0,
                    "light.bad_str": "not-a-number",
                    "light.bad_nan": float("nan"),
                    "light.neg": -5.0,
                },
            },
        )
        # 1. Coordinator.build_fit_config honors CONF_HOURS and ignores malformed/non-finite overrides
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())
        cfg = coord.build_fit_config()
        self.assertAlmostEqual(cfg.hours, 72.0, places=2)
        self.assertEqual(cfg.device_overrides, {"light.ok": 25.0})

        # 2. OptionsFlow.async_step_init does not crash on malformed overrides
        opt_flow = cf_mod.WattologyOptionsFlow()
        opt_flow.hass = hass
        opt_flow.config_entry = entry
        opt_res = asyncio.run(opt_flow.async_step_init(None))
        self.assertEqual(opt_res["type"], "form")

        # 3. Reconfigure re-detects topology fresh on open, uses suggested_value (not default)
        #    for total_sensor and 0.0001 tariff step, and preserves device overrides while clearing
        #    stale circuits/metered on submit.
        flow = cf_mod.WattologyConfigFlow()
        flow.hass = hass
        flow._get_reconfigure_entry = lambda: entry  # type: ignore[attr-defined]
        opt_calls: list[tuple[str, Any, Any]] = []
        orig_optional = cf_mod.vol.Optional

        def _spy_optional(k: Any, default: Any = None, description: Any = None) -> Any:
            opt_calls.append((k, default, description))
            return orig_optional(k, default=default, description=description)

        mock_topo_single = AsyncMock(return_value={
            "topology": "single",
            "description": "Single whole-house meter",
            "total_sensor": "sensor.grid_total",
            "phase_sensors": [],
            "_detected_metered": [],
        })
        with patch.object(cf_mod, "_async_detect_topology_with_history", mock_topo_single), \
             patch.object(cf_mod.vol, "Optional", side_effect=_spy_optional):
            form = asyncio.run(flow.async_step_reconfigure(None))
        total_calls = [c for c in opt_calls if c[0] == CONF_TOTAL_SENSOR]
        self.assertEqual(len(total_calls), 1)
        self.assertIsNone(total_calls[0][1])  # no `default=` locking user out of clearing
        self.assertEqual(total_calls[0][2], {"suggested_value": "sensor.grid_total"})
        kwh_selector = form["data_schema"][CONF_KWH_RATE]
        self.assertAlmostEqual(kwh_selector["step"], 0.0001, places=6)

        # 4. Hybrid detected topology during Reconfigure extracts circuits via extract_circuit_phase_map,
        #    strips virtual total, replaces stale metered/circuits, preserves overrides, and flags fresh refit.
        mock_topo_hybrid = AsyncMock(return_value={
            "topology": "hybrid",
            "description": "Hybrid phases + circuits",
            "total_sensor": "virtual:sum_of_phases",
            "phase_sensors": ["sensor.circuit_hvac", "virtual:unmonitored_A", "sensor.phase_b"],
            "parent_phase_sensors": ["sensor.phase_a", "sensor.phase_b"],
            "monitored_circuits": ["sensor.circuit_hvac"],
            "virtual_phase_residuals": {
                "virtual:unmonitored_A": {
                    "parent": "sensor.phase_a",
                    "subtract": {"sensor.circuit_hvac": 1.0},
                }
            },
            "_detected_metered": [],
        })
        with patch.object(cf_mod, "_async_detect_topology_with_history", mock_topo_hybrid):
            form2 = asyncio.run(flow.async_step_reconfigure(None))
            self.assertEqual(form2["type"], "form")
            self.assertEqual(flow._detected_setup["total"], "")
            self.assertEqual(flow._detected_setup["phases"], ["sensor.phase_a", "sensor.phase_b"])
            self.assertEqual(flow._detected_setup["circuits"], {"sensor.circuit_hvac": ["sensor.phase_a"]})
            self.assertEqual(flow._detected_setup["metered"], [])

            # Submitting confirms detected hybrid topology (replaces stale metered_sensors & updates circuits)
            res = asyncio.run(flow.async_step_reconfigure({
                CONF_PHASE_SENSORS: ["sensor.phase_a", "sensor.phase_b"],
                CONF_METERED_SENSORS: [],
                CONF_DOMAINS: ["light"],
                CONF_KWH_RATE: 0.25,
            }))
            self.assertEqual(res["type"], "abort")
            self.assertEqual(entry.options[CONF_TOTAL_SENSOR], "virtual:sum_of_phases")
            self.assertEqual(entry.options[CONF_METERED_SENSORS], [])
            self.assertEqual(entry.options.get(CONF_CIRCUIT_SENSORS), {"sensor.circuit_hvac": ["sensor.phase_a"]})
            self.assertEqual(entry.options[CONF_DEVICE_OVERRIDES]["light.ok"], 25.0)
            self.assertEqual(hass.data[cf_mod.DOMAIN].get("_pending_fresh_refit"), entry.entry_id)

    def test_non_ascii_area_slugs_unique_and_switch_no_poll(self) -> None:
        _install_ha_stubs()
        from custom_components.wattology.core.model import slugify_area
        from custom_components.wattology.coordinator import WattologyCoordinator
        from custom_components.wattology.sensor import RoomEstimatedPowerSensor
        from custom_components.wattology.switch import ShowACPhasesSwitch

        # 1. Pure-ASCII, numbered ASCII, accented Latin & empty behavior preserved (backwards-compatible)
        self.assertEqual(slugify_area("Living Room"), "living_room")
        self.assertEqual(slugify_area("Room 1"), "room_1")
        self.assertEqual(slugify_area("101"), "101")
        self.assertEqual(slugify_area("Küche"), "k_che")
        self.assertEqual(slugify_area("Café"), "caf")
        self.assertEqual(slugify_area(""), "unassigned")
        self.assertEqual(slugify_area("Unassigned"), "unassigned")

        # 2. Non-ASCII area names must produce distinct, deterministic, non-'unassigned' unique_ids
        s_cn1 = slugify_area("客厅")
        s_cn2 = slugify_area("卧室")
        s_ru = slugify_area("Кухня")
        s_cn_num1 = slugify_area("客厅 1")
        s_cn_num2 = slugify_area("卧室 1")
        self.assertEqual(s_cn1, slugify_area("客厅"))
        self.assertNotEqual(s_cn1, "unassigned")
        self.assertNotEqual(s_cn2, "unassigned")
        self.assertEqual(len({s_cn1, s_cn2, s_ru, s_cn_num1, s_cn_num2}), 5)

        hass = _FakeHass([])
        entry = types.SimpleNamespace(entry_id="test_unicode_entry", data={}, options={})
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())
        ent1 = RoomEstimatedPowerSensor(coord, entry.entry_id, "客厅")
        ent2 = RoomEstimatedPowerSensor(coord, entry.entry_id, "卧室")
        self.assertNotEqual(ent1._attr_unique_id, ent2._attr_unique_id)

        from custom_components.wattology.sensor import CumulativeEnergySensor

        en1 = CumulativeEnergySensor(coord, entry.entry_id, area="客厅")
        en2 = CumulativeEnergySensor(coord, entry.entry_id, area="卧室")
        self.assertNotEqual(en1._attr_unique_id, en2._attr_unique_id)

        # 3. ShowACPhasesSwitch disables HA polling
        sw = ShowACPhasesSwitch(coord, entry.entry_id)
        self.assertIs(sw._attr_should_poll, False)

    def test_config_numeric_option_guards_for_none_and_invalid_values(self) -> None:
        """Invalid/None/NaN/out-of-range numeric options in coordinator.build_fit_config
        and Reconfigure submission must fall back safely instead of raising."""
        _install_ha_stubs()
        import custom_components.wattology.config_flow as cf_mod
        from custom_components.wattology.const import (
            CONF_DIMMER_GAMMA,
            CONF_DOMAINS,
            CONF_HALF_LIFE_HOURS,
            CONF_HOURS,
            CONF_KWH_RATE,
            CONF_PHASE_SENSORS,
            CONF_TOTAL_SENSOR,
            DEFAULT_DIMMER_GAMMA,
            DEFAULT_HALF_LIFE_HOURS,
            DEFAULT_HOURS,
        )
        from custom_components.wattology.coordinator import WattologyCoordinator

        hass = _FakeHass([])
        # 1. Invalid strings / NaN / <=0 / extreme values in build_fit_config
        entry_bad = types.SimpleNamespace(
            entry_id="test_num_guards",
            data={},
            options={
                CONF_HOURS: "bad",
                CONF_HALF_LIFE_HOURS: None,
                CONF_DIMMER_GAMMA: float("nan"),
            },
        )
        cfg_bad = WattologyCoordinator(hass, entry_bad, store=_FakeStore()).build_fit_config()
        self.assertEqual(cfg_bad.hours, float(DEFAULT_HOURS))
        self.assertEqual(cfg_bad.half_life_hours, float(DEFAULT_HALF_LIFE_HOURS))
        self.assertEqual(cfg_bad.dimmer_gamma, float(DEFAULT_DIMMER_GAMMA))

        entry_clamp = types.SimpleNamespace(
            entry_id="test_num_clamp",
            data={},
            options={
                CONF_HOURS: 99999.0,
                CONF_HALF_LIFE_HOURS: -10.0,
                CONF_DIMMER_GAMMA: 0.0,
            },
        )
        cfg_clamp = WattologyCoordinator(hass, entry_clamp, store=_FakeStore()).build_fit_config()
        self.assertEqual(cfg_clamp.hours, 2160.0)
        self.assertEqual(cfg_clamp.half_life_hours, float(DEFAULT_HALF_LIFE_HOURS))
        self.assertEqual(cfg_clamp.dimmer_gamma, float(DEFAULT_DIMMER_GAMMA))

        # 2. Reconfigure submission with CONF_KWH_RATE=None or cleared total_sensor
        #    falls back safely and starts fresh (clears stale circuits/metered, keeps overrides).
        from custom_components.wattology.const import (
            CONF_CIRCUIT_SENSORS,
            CONF_DEVICE_OVERRIDES,
            CONF_METERED_SENSORS,
        )

        entry_reconf = types.SimpleNamespace(
            entry_id="test_reconf_none_rate",
            data={},
            options={
                CONF_TOTAL_SENSOR: "sensor.old_tot",
                CONF_CIRCUIT_SENSORS: {"sensor.c1": ["sensor.p1"]},
                CONF_METERED_SENSORS: ["sensor.plug1"],
                CONF_DEVICE_OVERRIDES: {"light.desk": 18.0},
                CONF_KWH_RATE: 0.22,
            },
        )
        flow = cf_mod.WattologyConfigFlow()
        flow.hass = hass
        flow._get_reconfigure_entry = lambda: entry_reconf  # type: ignore[attr-defined]
        asyncio.run(flow.async_step_reconfigure({
            CONF_TOTAL_SENSOR: "",
            CONF_PHASE_SENSORS: [],
            CONF_METERED_SENSORS: [],
            CONF_DOMAINS: ["light"],
            CONF_KWH_RATE: None,
        }))
        self.assertEqual(entry_reconf.options[CONF_TOTAL_SENSOR], "auto")
        self.assertEqual(entry_reconf.options[CONF_KWH_RATE], 0.0)
        self.assertNotIn(CONF_CIRCUIT_SENSORS, entry_reconf.options)
        self.assertEqual(entry_reconf.options[CONF_METERED_SENSORS], [])
        self.assertEqual(entry_reconf.options[CONF_DEVICE_OVERRIDES], {"light.desk": 18.0})

    def test_coordinator_single_batch_ai_group_naming_cache_and_fallback(self) -> None:
        """Coordinator queries ai_task ONCE for all >=4-member groups, caches results in
        model['_ai_group_names'], surfaces them in Settings/OptionsFlow, and falls back
        silently when no ai_task entity is configured."""
        from unittest.mock import AsyncMock

        _install_ha_stubs()
        import custom_components.wattology.config_flow as cf_mod
        from custom_components.wattology.coordinator import WattologyCoordinator
        from custom_components.wattology.core.model import group_members_signature

        g1_members = ["light.p1", "light.p2", "light.p3", "light.p4"]
        g2_members = ["light.e1", "light.e2", "light.e3", "light.e4"]
        base_states = [
            {"entity_id": "light.p1", "state": "on", "attributes": {"friendly_name": "Planet Jupiter"}},
            {"entity_id": "light.p2", "state": "on", "attributes": {"friendly_name": "Planet Mars"}},
            {"entity_id": "light.p3", "state": "on", "attributes": {"friendly_name": "Window East"}},
            {"entity_id": "light.p4", "state": "on", "attributes": {"friendly_name": "Window West"}},
            {"entity_id": "light.e1", "state": "on", "attributes": {"friendly_name": "Entrance Ceiling 1"}},
            {"entity_id": "light.e2", "state": "on", "attributes": {"friendly_name": "Entrance Ceiling 2"}},
            {"entity_id": "light.e3", "state": "on", "attributes": {"friendly_name": "Felt Tape 1"}},
            {"entity_id": "light.e4", "state": "on", "attributes": {"friendly_name": "Felt Tape 2"}},
            {"entity_id": "light.bw1", "state": "on", "attributes": {"friendly_name": "Bath West A"}},
            {"entity_id": "light.bw2", "state": "on", "attributes": {"friendly_name": "Bath West B"}},
            {"entity_id": "light.bar", "state": "on", "attributes": {"friendly_name": "Bar Light"}},
            {"entity_id": "switch.bar", "state": "on", "attributes": {"friendly_name": "Bar Light"}},
            {"entity_id": "light.ilism", "state": "on", "attributes": {"friendly_name": "ILISM"}},
            {"entity_id": "switch.ilism", "state": "on", "attributes": {"friendly_name": "ILISM"}},
            {"entity_id": "light.pop", "state": "on", "attributes": {"friendly_name": "Pop Remix"}},
        ]
        model = {
            "baseline_total": 50.0,
            "features": [
                {"name": "g_living", "members": g1_members, "area": "Living Room", "watts_total": 120.0},
                {"name": "g_entry", "members": g2_members, "area": "Entrance", "watts_total": 80.0},
                {"name": "g_bath", "members": ["light.bw1", "light.bw2"], "area": "Bath", "watts_total": 40.0},
                {"name": "g_kit_3uniq", "members": ["light.bar", "switch.bar", "light.ilism", "switch.ilism", "light.pop"], "area": "Kitchen", "watts_total": 30.0},
            ],
        }
        entry = types.SimpleNamespace(entry_id="test_ai_names", data={}, options={})

        # 1. No ai_task.* entity configured -> 0 LLM calls, falls back cleanly to "Group of 4 lights"
        hass_no_ai = _FakeHass(base_states)
        mock_call_no_ai = AsyncMock()
        hass_no_ai.services = types.SimpleNamespace(async_call=mock_call_no_ai)
        coord_no_ai = WattologyCoordinator(hass_no_ai, entry, store=_FakeStore())
        changed_no_ai = asyncio.run(coord_no_ai._async_refresh_group_names(model))
        self.assertFalse(changed_no_ai)
        self.assertEqual(mock_call_no_ai.await_count, 0)
        self.assertNotIn("_ai_group_names", model)

        # 2. With ai_task.* configured -> ONE single batch query names only >=4-unique-name groups
        hass_ai = _FakeHass(
            base_states + [{"entity_id": "ai_task.gemini", "state": "unknown", "attributes": {}}]
        )
        mock_call = AsyncMock(return_value={
            "data": '{"G1": "Planets & Windows", "G2": "Ceiling & Felt Tape"}'
        })
        hass_ai.services = types.SimpleNamespace(async_call=mock_call)
        coord_ai = WattologyCoordinator(hass_ai, entry, store=_FakeStore())
        coord_ai.model = model
        changed = asyncio.run(coord_ai._async_refresh_group_names(model))
        self.assertTrue(changed)
        self.assertEqual(mock_call.await_count, 1)
        prompt_sent = mock_call.await_args.args[2]["instructions"]
        self.assertIn("Planet Jupiter", prompt_sent)
        self.assertIn("Entrance Ceiling 1", prompt_sent)
        self.assertNotIn("Bath West A", prompt_sent)  # 2-member group not sent
        self.assertNotIn("Pop Remix", prompt_sent)  # 5-entity / 3-unique-name group not sent

        sig1 = group_members_signature(g1_members)
        sig2 = group_members_signature(g2_members)
        self.assertEqual(model["_ai_group_names"][sig1], "Planets & Windows")
        self.assertEqual(model["_ai_group_names"][sig2], "Ceiling & Felt Tape")

        # 3. Second call is a complete cache hit -> 0 additional LLM calls
        changed_again = asyncio.run(coord_ai._async_refresh_group_names(model))
        self.assertFalse(changed_again)
        self.assertEqual(mock_call.await_count, 1)

        # 4. Settings/OptionsFlow _build_override_groups surfaces the AI names with count & 3-unique-name list
        grouped = cf_mod._build_override_groups(hass_ai, coord_ai, {})
        self.assertTrue(grouped["Living Room"][0]["label"].startswith("Planets & Windows (4)"))
        self.assertTrue(grouped["Entrance"][0]["label"].startswith("Ceiling & Felt Tape (4)"))
        self.assertTrue(grouped["Bath"][0]["label"].startswith("Bath West A & Bath West B"))
        self.assertTrue(grouped["Kitchen"][0]["label"].startswith("Bar Light, ILISM, & Pop Remix"))

    def test_multi_llm_ranking_ha_default_and_three_attempt_failover(self) -> None:
        """1. rank_ai_task_entities prioritizes HA default -> Gemini -> Claude -> OpenAI -> other,
        inspecting registry platform and router subentry model names while filtering out
        unavailable, disabled, unloaded, and image-only entities.
        2. Coordinator fails over across up to 3 LLMs on exceptions, timeouts, or unparseable
        responses, and stops at 3 attempts when 4+ LLMs all fail."""
        _install_ha_stubs()
        from custom_components.wattology.coordinator import WattologyCoordinator
        from custom_components.wattology.core.ha_integration import rank_ai_task_entities
        from custom_components.wattology.core.model import group_members_signature

        states = [
            {"entity_id": "ai_task.local_ollama", "state": "unknown", "attributes": {"friendly_name": "Ollama", "supported_features": 1}},
            {"entity_id": "ai_task.openai_main", "state": "unknown", "attributes": {"friendly_name": "OpenAI Task", "supported_features": 7}},
            {"entity_id": "ai_task.router_claude", "state": "unknown", "attributes": {"friendly_name": "Router 1", "supported_features": 3}},
            {"entity_id": "ai_task.renamed_helper", "state": "unknown", "attributes": {"friendly_name": "My Helper", "supported_features": 7}},
            {"entity_id": "ai_task.image_only", "state": "unknown", "attributes": {"friendly_name": "DALL-E Image", "supported_features": 4}},
            {"entity_id": "ai_task.down_gemini", "state": "unavailable", "attributes": {"friendly_name": "Gemini Down", "supported_features": 7}},
            {"entity_id": "ai_task.disabled_claude", "state": "unknown", "attributes": {"friendly_name": "Claude Disabled", "supported_features": 1}},
            {"entity_id": "ai_task.unloaded_openai", "state": "unknown", "attributes": {"friendly_name": "OpenAI Reauth", "supported_features": 1}},
        ]
        meta = {
            "ai_task.local_ollama": {"platform": "ollama", "model": "llama3.2:3b", "disabled": False, "entry_loaded": True},
            "ai_task.openai_main": {"platform": "openai_conversation", "model": "gpt-4o", "disabled": False, "entry_loaded": True},
            "ai_task.router_claude": {"platform": "open_router", "model": "anthropic/claude-sonnet-4", "disabled": False, "entry_loaded": True},
            "ai_task.renamed_helper": {"platform": "google_generative_ai_conversation", "model": "gemini-2.5-flash", "disabled": False, "entry_loaded": True},
            "ai_task.disabled_claude": {"platform": "anthropic", "model": "claude-3-7", "disabled": True, "entry_loaded": True},
            "ai_task.unloaded_openai": {"platform": "openai_conversation", "model": "gpt-4o", "disabled": False, "entry_loaded": False},
        }

        # Without HA default: Gemini -> Claude (via OpenRouter model) -> OpenAI -> Ollama
        ranked_no_pref = rank_ai_task_entities(states, metadata_by_id=meta)
        self.assertEqual(
            ranked_no_pref,
            [
                "ai_task.renamed_helper",
                "ai_task.router_claude",
                "ai_task.openai_main",
                "ai_task.local_ollama",
            ],
        )

        # With HA default set to OpenAI: HA default first, then Gemini -> Claude -> Ollama (no duplicate!)
        ranked_with_pref = rank_ai_task_entities(
            states, preferred_entity_id="ai_task.openai_main", metadata_by_id=meta
        )
        self.assertEqual(
            ranked_with_pref,
            [
                "ai_task.openai_main",
                "ai_task.renamed_helper",
                "ai_task.router_claude",
                "ai_task.local_ollama",
            ],
        )

        # Failover test: 4 usable LLMs configured; HA default (OpenAI) raises, Gemini returns garbage,
        # Claude succeeds on attempt #3 (Ollama is never touched).
        g1_members = ["light.p1", "light.p2", "light.p3", "light.p4"]
        hass = _FakeHass([
            {"entity_id": "ai_task.ollama_local", "state": "unknown", "attributes": {"friendly_name": "Ollama", "supported_features": 1}},
            {"entity_id": "ai_task.openai_gpt", "state": "unknown", "attributes": {"friendly_name": "OpenAI", "supported_features": 1}},
            {"entity_id": "ai_task.claude_sonnet", "state": "unknown", "attributes": {"friendly_name": "Claude", "supported_features": 1}},
            {"entity_id": "ai_task.google_gemini", "state": "unknown", "attributes": {"friendly_name": "Google Gemini", "supported_features": 1}},
            {"entity_id": "light.p1", "state": "on", "attributes": {"friendly_name": "Planet Jupiter"}},
            {"entity_id": "light.p2", "state": "on", "attributes": {"friendly_name": "Planet Mars"}},
            {"entity_id": "light.p3", "state": "on", "attributes": {"friendly_name": "Window East"}},
            {"entity_id": "light.p4", "state": "on", "attributes": {"friendly_name": "Window West"}},
        ])
        hass.data["ai_task_preferences"] = types.SimpleNamespace(gen_data_entity_id="ai_task.openai_gpt")

        called_order: list[str] = []

        async def _fake_service_call(domain: str, service: str, data: dict[str, Any], **_kw: Any) -> Any:
            eid = data["entity_id"]
            called_order.append(eid)
            if eid == "ai_task.openai_gpt":
                raise RuntimeError("Invalid API key")
            if eid == "ai_task.google_gemini":
                return {"data": "not valid json at all"}
            if eid == "ai_task.claude_sonnet":
                return {"data": '{"G1": "Planets & Windows"}'}
            return {"data": '{"G1": "Should Not Reach Ollama"}'}

        hass.services = types.SimpleNamespace(async_call=_fake_service_call)
        entry = types.SimpleNamespace(entry_id="test_failover", data={}, options={})
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())
        model: dict[str, Any] = {
            "baseline_total": 50.0,
            "features": [
                {"name": "g_living", "members": g1_members, "area": "Living Room", "watts_total": 120.0},
            ],
        }
        changed = asyncio.run(coord._async_refresh_group_names(model))
        self.assertTrue(changed)
        self.assertEqual(
            called_order,
            ["ai_task.openai_gpt", "ai_task.google_gemini", "ai_task.claude_sonnet"],
        )
        self.assertEqual(
            model["_ai_group_names"][group_members_signature(g1_members)],
            "Planets & Windows",
        )

        # Cap at 3 attempts when all 4 configured LLMs fail (4th is never called)
        called_all_fail: list[str] = []

        async def _all_fail(domain: str, service: str, data: dict[str, Any], **_kw: Any) -> Any:
            called_all_fail.append(data["entity_id"])
            raise RuntimeError("provider down")

        hass.services = types.SimpleNamespace(async_call=_all_fail)
        res, used = asyncio.run(coord._async_call_ai_task("Test Audit", "hello"))
        self.assertIsNone(res)
        self.assertIsNone(used)
        self.assertEqual(len(called_all_fail), 3)
        self.assertEqual(
            called_all_fail,
            ["ai_task.openai_gpt", "ai_task.google_gemini", "ai_task.claude_sonnet"],
        )

    def test_initial_setup_topology_confirmation_edit_and_cold_start(self) -> None:
        """Initial setup detects topology, shows editable pickers pre-populated with
        detected total/phases/metered sensors, saves confirmed or edited choices into
        entry.options before learning starts, and handles cold-start cleanly."""
        from unittest.mock import AsyncMock, patch

        _install_ha_stubs()
        import custom_components.wattology.config_flow as cf_mod
        from custom_components.wattology.const import (
            CONF_CIRCUIT_SENSORS,
            CONF_METERED_SENSORS,
            CONF_PHASE_SENSORS,
            CONF_TOTAL_SENSOR,
        )

        states = [
            {"entity_id": "sensor.grid_total", "state": "1200", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.real_inverter_load", "state": "800", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.phase_a", "state": "600", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.phase_b", "state": "600", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.circuit_hvac", "state": "400", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.fridge_plug", "state": "120", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.wattology_estimated_total_power", "state": "800", "attributes": {"device_class": "power", "unit_of_measurement": "W", "wattology_role": "estimated_total_power"}},
        ]
        hass = _FakeHass(states)

        mock_hybrid_topo = AsyncMock(return_value={
            "topology": "hybrid",
            "description": "Hybrid panel (2 phases, 1 circuit)",
            "total_sensor": "sensor.grid_total",
            "phase_sensors": ["sensor.circuit_hvac", "virtual:unmonitored_A", "sensor.phase_b"],
            "parent_phase_sensors": ["sensor.phase_a", "sensor.phase_b"],
            "monitored_circuits": ["sensor.circuit_hvac"],
            "virtual_phase_residuals": {
                "virtual:unmonitored_A": {
                    "parent": "sensor.phase_a",
                    "subtract": {"sensor.circuit_hvac": 1.0},
                }
            },
            "_detected_metered": ["sensor.real_inverter_load", "sensor.fridge_plug"],
        })

        # 1. Show form pre-populated with detected meters & confirm as-is preserves circuits
        flow1 = cf_mod.WattologyConfigFlow()
        flow1.hass = hass
        opt_calls: list[tuple[Any, Any, Any]] = []
        orig_opt = cf_mod.vol.Optional

        def _spy_opt(k: Any, default: Any = None, description: Any = None) -> Any:
            opt_calls.append((k, default, description))
            return orig_opt(k, default=default, description=description)

        with patch.object(cf_mod, "_async_detect_topology_with_history", mock_hybrid_topo), patch.object(
            cf_mod.vol, "Optional", side_effect=_spy_opt
        ):
            form1 = asyncio.run(flow1.async_step_user(None))
            self.assertEqual(form1["type"], "form")
            self.assertIn("hybrid", form1["description_placeholders"]["detected_summary"])
            self.assertIn("sensor.circuit_hvac", form1["description_placeholders"]["detected_summary"])
            tot_call = [c for c in opt_calls if c[0] == CONF_TOTAL_SENSOR][0]
            self.assertIsNone(tot_call[1])
            self.assertEqual(tot_call[2], {"suggested_value": "sensor.grid_total"})
            ph_call = [c for c in opt_calls if c[0] == CONF_PHASE_SENSORS][0]
            self.assertEqual(ph_call[1], ["sensor.phase_a", "sensor.phase_b"])
            met_call = [c for c in opt_calls if c[0] == CONF_METERED_SENSORS][0]
            self.assertEqual(met_call[1], ["sensor.real_inverter_load", "sensor.fridge_plug"])
            # Own Wattology sensors are excluded from selectors
            self.assertIn(
                "sensor.wattology_estimated_total_power",
                form1["data_schema"][CONF_TOTAL_SENSOR]["exclude_entities"],
            )

            created1 = asyncio.run(flow1.async_step_user({
                CONF_TOTAL_SENSOR: "sensor.grid_total",
                CONF_PHASE_SENSORS: ["sensor.phase_a", "sensor.phase_b"],
                CONF_METERED_SENSORS: ["sensor.real_inverter_load", "sensor.fridge_plug"],
            }))
            self.assertEqual(created1["type"], "create_entry")
            self.assertEqual(created1["data"], {})
            self.assertEqual(created1["options"][CONF_TOTAL_SENSOR], "sensor.grid_total")
            self.assertEqual(created1["options"][CONF_PHASE_SENSORS], ["sensor.phase_a", "sensor.phase_b"])
            self.assertEqual(
                created1["options"][CONF_CIRCUIT_SENSORS],
                {"sensor.circuit_hvac": ["sensor.phase_a"]},
            )
            self.assertEqual(
                created1["options"][CONF_METERED_SENSORS],
                ["sensor.real_inverter_load", "sensor.fridge_plug"],
            )

        # 2. User edits total_sensor to sensor.real_inverter_load (and clears phases) before learning:
        #    saves edited total, deduplicates it from metered_sensors, and drops stale circuit_sensors.
        flow2 = cf_mod.WattologyConfigFlow()
        flow2.hass = hass
        with patch.object(cf_mod, "_async_detect_topology_with_history", mock_hybrid_topo):
            asyncio.run(flow2.async_step_user(None))
            created2 = asyncio.run(flow2.async_step_user({
                CONF_TOTAL_SENSOR: "sensor.real_inverter_load",
                CONF_PHASE_SENSORS: [],
                CONF_METERED_SENSORS: ["sensor.real_inverter_load", "sensor.fridge_plug"],
            }))
            self.assertEqual(created2["options"][CONF_TOTAL_SENSOR], "sensor.real_inverter_load")
            self.assertEqual(created2["options"][CONF_PHASE_SENSORS], [])
            self.assertEqual(created2["options"][CONF_METERED_SENSORS], ["sensor.fridge_plug"])
            self.assertNotIn(CONF_CIRCUIT_SENSORS, created2["options"])

        # 3. Cold-start (no meter detected yet) + blank submit keeps options={} (auto-detect mode)
        flow3 = cf_mod.WattologyConfigFlow()
        flow3.hass = _FakeHass([])
        with patch.object(
            cf_mod, "_async_detect_topology_with_history", AsyncMock(side_effect=ValueError("no meter"))
        ):
            form3 = asyncio.run(flow3.async_step_user(None))
            self.assertIn("No active power meter", form3["description_placeholders"]["detected_summary"])
            created3 = asyncio.run(flow3.async_step_user({
                CONF_PHASE_SENSORS: [],
                CONF_METERED_SENSORS: [],
            }))
            self.assertEqual(created3["options"], {})

    def test_restart_required_repair_issue_fix_flow_and_disk_check(self) -> None:
        """Restart-required Repairs issue shows confirmation dialog, triggers
        homeassistant.restart ONLY on user Submit, clears on startup, and detects
        on-disk manifest.json version changes."""
        import tempfile
        from unittest.mock import AsyncMock

        _install_ha_stubs()
        import homeassistant.helpers.issue_registry as ir_mod
        from custom_components.wattology.const import DOMAIN
        from custom_components.wattology.repairs import (
            RESTART_REQUIRED_ISSUE_ID,
            async_check_disk_version_mismatch,
            async_clear_restart_required_issue,
            async_create_fix_flow,
            async_create_restart_required_issue,
        )

        ir_mod._created_issues.clear()
        hass = _FakeHass([])
        mock_call = AsyncMock()
        hass.services = types.SimpleNamespace(async_call=mock_call)

        # 1. Create non-persistent fixable WARNING repair issue
        async_create_restart_required_issue(hass, installed_version="0.1.13", running_version="0.1.12")
        issue = ir_mod._created_issues.get((DOMAIN, RESTART_REQUIRED_ISSUE_ID))
        self.assertIsNotNone(issue)
        self.assertTrue(issue["is_fixable"])
        self.assertFalse(issue["is_persistent"])
        self.assertEqual(issue["severity"], "warning")
        self.assertEqual(issue["translation_key"], "restart_required")

        # 2. Repair fix flow shows confirmation form (0 restart calls) and restarts ONLY on Submit
        flow = asyncio.run(async_create_fix_flow(hass, RESTART_REQUIRED_ISSUE_ID, issue["data"]))
        flow.hass = hass
        form = asyncio.run(flow.async_step_init(None))
        self.assertEqual(form["type"], "form")
        self.assertEqual(form["description_placeholders"]["installed_version"], "0.1.13")
        self.assertEqual(mock_call.await_count, 0)

        done = asyncio.run(flow.async_step_init({}))
        self.assertEqual(done["type"], "create_entry")
        self.assertEqual(mock_call.await_count, 1)
        self.assertEqual(mock_call.await_args.args[:2], ("homeassistant", "restart"))
        self.assertEqual(mock_call.await_args.kwargs.get("blocking"), False)

        # 3. Clearing removes the issue cleanly
        async_clear_restart_required_issue(hass)
        self.assertNotIn((DOMAIN, RESTART_REQUIRED_ISSUE_ID), ir_mod._created_issues)

        # 4. On-disk manifest.json mismatch detection
        with tempfile.TemporaryDirectory() as tmp:
            mf = Path(tmp) / "manifest.json"
            mf.write_text(json.dumps({"version": "0.1.12"}), encoding="utf-8")
            self.assertFalse(
                asyncio.run(async_check_disk_version_mismatch(hass, manifest_path=mf, running_version="0.1.12"))
            )
            self.assertNotIn((DOMAIN, RESTART_REQUIRED_ISSUE_ID), ir_mod._created_issues)

            mf.write_text(json.dumps({"version": "0.1.13"}), encoding="utf-8")
            self.assertTrue(
                asyncio.run(async_check_disk_version_mismatch(hass, manifest_path=mf, running_version="0.1.12"))
            )
            self.assertIn((DOMAIN, RESTART_REQUIRED_ISSUE_ID), ir_mod._created_issues)

        # 5. Translation schema complies with hassfest (title + fix_flow, NOT description + fix_flow)
        for fname in ("strings.json", "translations/en.json"):
            t_data = json.loads((COMP_DIR / fname).read_text(encoding="utf-8"))
            rr = t_data["issues"]["restart_required"]
            self.assertIn("title", rr)
            self.assertIn("fix_flow", rr)
            self.assertNotIn("description", rr)

    def test_fresh_start_refit_coordinator_and_setup_entry_reload(self) -> None:
        """Coordinator.async_request_fresh_refresh sets cfg.fresh_start=True and skips
        prior model_snapshot (restoring the flag if the fit errors), and async_setup_entry
        honors `_pending_fresh_refit` even when a saved model already exists."""
        from unittest.mock import AsyncMock, patch

        _install_ha_stubs()
        import custom_components.wattology as init_mod
        import custom_components.wattology.coordinator as coord_mod
        from custom_components.wattology.const import DOMAIN
        from custom_components.wattology.coordinator import WattologyCoordinator

        hass = _FakeHass([])
        entry = types.SimpleNamespace(entry_id="fresh_entry_1", data={}, options={})
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())
        coord.model = {
            "total_sensor": "sensor.old_meter",
            "baseline_total": 100.0,
            "features": [{"name": "light.rare", "members": ["light.rare"], "watts_total": 75.0}],
        }

        seen_calls: list[tuple[bool, Any]] = []
        fail_next = {"flag": False}

        class _FakeEstimator:
            def __init__(self, ha: Any, store: Any, log_cb: Any = None) -> None:
                self._store = store

            def fit(self, cfg: Any) -> dict[str, Any]:
                seen_calls.append((bool(cfg.fresh_start), self._store.load()))
                if fail_next["flag"]:
                    raise RuntimeError("transient recorder error")
                return {
                    "total_sensor": "sensor.new_meter",
                    "baseline_total": 120.0,
                    "features": [],
                    "fit": {},
                    "meter_topology": {"topology": "single"},
                }

        async def _run_sync_inline(fn: Any, *_args: Any) -> Any:
            return fn()

        coord._async_run_recorder_job = _run_sync_inline  # type: ignore[method-assign]

        with patch.object(coord_mod, "PowerEstimator", _FakeEstimator):
            # 1. Failed fresh refresh keeps _next_fit_fresh_start armed for retry
            fail_next["flag"] = True
            asyncio.run(coord.async_request_fresh_refresh())
            self.assertEqual(len(seen_calls), 1)
            self.assertTrue(seen_calls[-1][0])
            self.assertIsNone(seen_calls[-1][1])
            self.assertTrue(coord._next_fit_fresh_start)

            # 2. Retry succeeds with fresh_start=True and clears the one-shot flag
            fail_next["flag"] = False
            asyncio.run(coord.async_request_refresh())
            self.assertEqual(len(seen_calls), 2)
            self.assertTrue(seen_calls[-1][0])
            self.assertIsNone(seen_calls[-1][1])
            self.assertFalse(coord._next_fit_fresh_start)

            # 3. Subsequent normal refresh uses incremental warm-start (fresh_start=False + prior model)
            asyncio.run(coord.async_request_refresh())
            self.assertEqual(len(seen_calls), 3)
            self.assertFalse(seen_calls[-1][0])
            self.assertIsNotNone(seen_calls[-1][1])
            self.assertEqual(seen_calls[-1][1]["total_sensor"], "sensor.new_meter")

        # 4. async_setup_entry triggers async_request_fresh_refresh when _pending_fresh_refit
        #    matches entry_id, even when a persisted model was loaded (has_saved=True).
        import custom_components.wattology.dashboard as dash_mod
        import custom_components.wattology.repairs as repairs_mod
        import custom_components.wattology.websocket_api as ws_mod

        scheduled: list[tuple[str, str]] = []

        class _SetupCoord:
            def __init__(self, _h: Any, _e: Any) -> None:
                self.model = {"total_sensor": "sensor.old_meter"}

            async def async_load_persisted(self) -> bool:
                return True

            async def async_request_refresh(self) -> None:
                pass

            async def async_request_fresh_refresh(self) -> None:
                pass

            async def async_shutdown_listeners(self) -> None:
                pass

            def async_add_listener(self, _cb: Any) -> Any:
                return lambda: None

            def create_background_task(self, coro: Any, name: str) -> Any:
                scheduled.append((name, getattr(coro, "__name__", "")))
                coro.close()
                return None

        hass2 = _FakeHass([])
        hass2.is_running = True
        hass2.data[DOMAIN] = {"_pending_fresh_refit": "reconf_reload_1"}
        hass2.config_entries = types.SimpleNamespace(
            async_forward_entry_setups=AsyncMock(return_value=True),
        )
        entry2 = types.SimpleNamespace(
            entry_id="reconf_reload_1",
            data={},
            options={},
            add_update_listener=lambda _cb: (lambda: None),
            async_on_unload=lambda _cb: None,
        )
        with patch.object(coord_mod, "WattologyCoordinator", _SetupCoord), \
             patch.object(ws_mod, "async_register_websocket_commands", lambda _h: None), \
             patch.object(dash_mod, "async_register_settings_card_frontend", AsyncMock()), \
             patch.object(dash_mod, "async_ensure_wattology_dashboard", AsyncMock(return_value=True)), \
             patch.object(repairs_mod, "async_clear_restart_required_issue", lambda _h: None):
            ok = asyncio.run(init_mod.async_setup_entry(hass2, entry2))
        self.assertTrue(ok)
        self.assertNotIn("_pending_fresh_refit", hass2.data[DOMAIN])
        self.assertIn((f"{DOMAIN}_reconfigure_fit", "async_request_fresh_refresh"), scheduled)

    def test_live_topology_validation_and_stale_warning_suppression(self) -> None:
        """validate_topology_from_history and WS save/validate give immediate feedback on
        current sensor settings and never leave stale warnings from a previous config."""
        from unittest.mock import AsyncMock, patch

        _install_ha_stubs()
        from custom_components.wattology import websocket_api as ws_mod
        from custom_components.wattology.const import (
            CONF_PHASE_SENSORS,
            CONF_TOTAL_SENSOR,
            DOMAIN,
        )
        from custom_components.wattology.core.topology import validate_topology_from_history

        # Build synthetic 3-phase history where A + B + C == Total
        t0 = dt.datetime(2026, 6, 1, 0, 0, 0, tzinfo=dt.timezone.utc)
        hist: dict[str, list[dict[str, Any]]] = {
            "sensor.tot": [],
            "sensor.pa": [],
            "sensor.pb": [],
            "sensor.pc": [],
            "sensor.pv_pa": [],
            "sensor.late_p": [],
        }
        for i in range(40):
            ts_iso = (t0 + dt.timedelta(minutes=15 * i)).isoformat()
            a = 200.0 + 40.0 * (i % 5)
            b = 150.0 + 30.0 * ((i + 1) % 4)
            c = 300.0 + 60.0 * ((i + 2) % 3)
            hist["sensor.pa"].append({"state": str(a), "last_changed": ts_iso, "attributes": {"unit_of_measurement": "W"}})
            hist["sensor.pb"].append({"state": str(b), "last_changed": ts_iso, "attributes": {"unit_of_measurement": "W"}})
            hist["sensor.pc"].append({"state": str(c), "last_changed": ts_iso, "attributes": {"unit_of_measurement": "W"}})
            hist["sensor.tot"].append({"state": str(a + b + c), "last_changed": ts_iso, "attributes": {"unit_of_measurement": "W"}})
            hist["sensor.pv_pa"].append({"state": str(-120.0 if i % 2 == 0 else 50.0), "last_changed": ts_iso, "attributes": {"unit_of_measurement": "W"}})
            if i >= 35:
                hist["sensor.late_p"].append({"state": str(c), "last_changed": ts_iso, "attributes": {"unit_of_measurement": "W"}})

        # 1. Pure validation helper: complete 3-phase -> no warnings; missing phase C -> immediate warning
        self.assertEqual(
            validate_topology_from_history("sensor.tot", ["sensor.pa", "sensor.pb", "sensor.pc"], {}, hist),
            [],
        )
        w_missing = validate_topology_from_history("sensor.tot", ["sensor.pa", "sensor.pb"], {}, hist)
        self.assertEqual(len(w_missing), 1)
        self.assertIn("do not add up to sensor.tot", w_missing[0])

        # Negative PV grid phase -> negative-phase warning
        w_pv = validate_topology_from_history("sensor.tot", ["sensor.pv_pa", "sensor.pb"], {}, hist)
        self.assertEqual(len(w_pv), 1)
        self.assertIn("go negative", w_pv[0])

        # Late-starting phase sensor -> short-history warning
        w_late = validate_topology_from_history("sensor.tot", ["sensor.pa", "sensor.pb", "sensor.late_p"], {}, hist)
        self.assertTrue(any("Skipped sensor.late_p" in w for w in w_late))

        # Single-meter mode -> no warnings
        self.assertEqual(validate_topology_from_history("sensor.tot", [], {}, hist), [])

        # 2. WebSocket integration: stale warnings suppressed when options differ from model,
        #    and ws_save_topology / ws_validate_topology / ws_reset_topology update immediately
        handlers: dict[str, Any] = {}
        schemas: dict[str, Any] = {}
        ws_stub = types.ModuleType("homeassistant.components.websocket_api")

        def _capture_ws_cmd(schema: Any) -> Any:
            def _dec(fn: Any) -> Any:
                schemas[fn.__name__] = schema
                return fn
            return _dec

        ws_stub.websocket_command = _capture_ws_cmd
        ws_stub.require_admin = lambda fn: fn
        ws_stub.async_response = lambda fn: fn
        ws_stub.async_register_command = lambda _h, fn: handlers.__setitem__(fn.__name__, fn)
        prev_ws = sys.modules.get("homeassistant.components.websocket_api")
        sys.modules["homeassistant.components.websocket_api"] = ws_stub

        class _StubCoord:
            def __init__(self) -> None:
                self.model: dict[str, Any] = {
                    "total_sensor": "sensor.tot",
                    "phase_sensors": ["sensor.pa", "sensor.pb"],
                    "warnings": ["Old mismatch warning from broken 2-phase fit"],
                }
                self.status = "ready"
                self._pending_topology_warnings: list[str] | None = None

            def create_background_task(self, coro: Any, _name: str) -> Any:
                coro.close()
                return None

            async def async_request_refresh(self) -> None:
                pass

            async def async_request_fresh_refresh(self) -> None:
                pass

            def _refresh_live_subscription(self) -> None:
                pass

            def compute_live_rooms(self, *, force: bool = False) -> None:
                return None

            def _build_payload(self) -> dict[str, Any]:
                return {}

            def async_set_updated_data(self, _d: Any) -> None:
                pass

        class _FakeConn:
            def __init__(self) -> None:
                self.results: list[dict[str, Any]] = []

            def send_result(self, _id: int, payload: dict[str, Any]) -> None:
                self.results.append(payload)

            def send_error(self, _id: int, code: str, msg: str) -> None:
                raise AssertionError(f"Unexpected WS error {code}: {msg}")

        try:
            hass = _FakeHass([])
            entry = types.SimpleNamespace(
                entry_id="ws_warn_1",
                data={},
                options={
                    CONF_TOTAL_SENSOR: "sensor.tot",
                    CONF_PHASE_SENSORS: ["sensor.pa", "sensor.pb"],
                },
            )
            coord = _StubCoord()
            hass.config_entries = types.SimpleNamespace(async_entries=lambda _d: [entry])
            hass.data[DOMAIN] = {entry.entry_id: coord}
            ws_mod.async_register_websocket_commands(hass)
            conn = _FakeConn()

            # 2a. Matching saved options & fitted model -> shows fitted warning & thermostatic metadata
            coord.model["features"] = [
                {
                    "name": "switch.coffee",
                    "members": ["switch.coffee"],
                    "area": "Kitchen",
                    "watts_total": 400.0,
                    "watts_se": 35.0,
                    "thermostatic": True,
                    "peak_watts": 1388.0,
                    "duty_cycle": 0.29,
                }
            ]
            p0 = ws_mod.build_settings_payload(hass)
            self.assertEqual(p0["warnings"], ["Old mismatch warning from broken 2-phase fit"])
            kitchen_items = next(r["items"] for r in p0["rooms"] if r["room"] == "Kitchen")
            self.assertTrue(kitchen_items[0]["thermostatic"])
            self.assertEqual(kitchen_items[0]["peak_watts"], 1388.0)
            self.assertEqual(kitchen_items[0]["duty_cycle"], 0.29)

            # 2b. If options were changed (e.g. via Reconfigure) while old model is still loaded,
            #     stale warnings from the old model are suppressed immediately!
            entry.options[CONF_PHASE_SENSORS] = ["sensor.pa", "sensor.pb", "sensor.pc"]
            p_reconf = ws_mod.build_settings_payload(hass)
            self.assertEqual(p_reconf["warnings"], [])

            # Reset options back to old broken 2-phase for WS save/validate tests
            entry.options[CONF_PHASE_SENSORS] = ["sensor.pa", "sensor.pb"]

            async def _fake_validate(_h: Any, tot: str, phs: list[str], circs: dict[str, list[str]]) -> list[str]:
                return validate_topology_from_history(tot, phs, circs, hist)

            with patch.object(ws_mod, "_async_validate_topology", side_effect=_fake_validate):
                # 2c. Live validation WS command gives instant feedback before Save
                asyncio.run(handlers["ws_validate_topology"](hass, conn, {
                    "id": 1,
                    "total_sensor": "sensor.tot",
                    "phase_sensors": ["sensor.pa", "sensor.pb"],
                    "circuit_sensors": {},
                }))
                self.assertEqual(len(conn.results[-1]["warnings"]), 1)
                self.assertIn("do not add up", conn.results[-1]["warnings"][0])

                # 2d. Saving the FIXED 3-phase config clears the stale warning IMMEDIATELY
                asyncio.run(handlers["ws_save_topology"](hass, conn, {
                    "id": 2,
                    "total_sensor": "sensor.tot",
                    "phase_sensors": ["sensor.pa", "sensor.pb", "sensor.pc"],
                    "circuit_sensors": {},
                    "metered_sensors": [],
                    "domains": ["light"],
                    "kwh_rate": 0.25,
                }))
                self.assertTrue(conn.results[-1]["refit_started"])
                self.assertEqual(conn.results[-1]["warnings"], [])

                # 2e. Saving a BROKEN config shows the warning IMMEDIATELY without waiting for fit
                asyncio.run(handlers["ws_save_topology"](hass, conn, {
                    "id": 3,
                    "total_sensor": "sensor.tot",
                    "phase_sensors": ["sensor.pa"],
                    "circuit_sensors": {},
                    "metered_sensors": [],
                    "domains": ["light"],
                    "kwh_rate": 0.25,
                }))
                self.assertEqual(len(conn.results[-1]["warnings"]), 1)
                self.assertIn("do not add up to sensor.tot", conn.results[-1]["warnings"][0])

                # 2f. Resetting to auto clears pending warnings immediately
                with patch.object(
                    ws_mod,
                    "_async_detect_topology_with_history",
                    AsyncMock(return_value={"topology": "single", "total_sensor": "sensor.tot", "phase_sensors": []}),
                ):
                    asyncio.run(handlers["ws_reset_topology"](hass, conn, {"id": 4, "apply": True}))
                self.assertEqual(conn.results[-1]["warnings"], [])
        finally:
            if prev_ws is None:
                sys.modules.pop("homeassistant.components.websocket_api", None)
            else:
                sys.modules["homeassistant.components.websocket_api"] = prev_ws

    def test_dark_loads_matching_hypotheses_binary_sensor_and_ws_flow(self) -> None:
        """Dark loads: >=300W normalization, phase-aware matching with hysteresis & hard
        conservation clamp, last-hour hypothesis clustering, virtual binary_sensor lifecycle,
        room/Top-Consumers attribution, live capture, and WS CRUD."""
        _install_ha_stubs()
        from custom_components.wattology import binary_sensor as bs_mod
        from custom_components.wattology import sensor as sensor_mod
        from custom_components.wattology import websocket_api as ws_mod
        from custom_components.wattology.const import CONF_DARK_LOADS, DOMAIN
        from custom_components.wattology.coordinator import WattologyCoordinator
        from custom_components.wattology.core.dark_loads import (
            detect_unidentified_loads,
            find_dark_load_collisions,
            match_dark_loads_live,
            normalize_dark_load,
        )

        # 1. Normalization & collision checks (300 W floor)
        self.assertIsNone(normalize_dark_load({"name": "Small Charger", "watts_total": 150.0}))
        kettle = normalize_dark_load({"name": "Kettle", "area": "Kitchen", "watts_total": 2100.0, "phases": ["sensor.pa"]})
        dish = normalize_dark_load({"name": "Dishwasher", "area": "Kitchen", "watts_total": 2100.0, "phases": ["sensor.pb"]})
        toaster = normalize_dark_load({"name": "Toaster", "area": "Kitchen", "watts_total": 2000.0, "phases": ["sensor.pa"]})
        self.assertIsNotNone(kettle)
        self.assertIsNotNone(dish)
        self.assertIsNotNone(toaster)
        # Same wattage on DIFFERENT phases -> no collision
        self.assertEqual(find_dark_load_collisions([kettle, dish]), [])
        # Similar wattage on SAME phase -> collision warning
        colls = find_dark_load_collisions([kettle, toaster])
        self.assertEqual(len(colls), 1)
        self.assertIn("Kettle", colls[0]["message"])

        # 2. Phase-aware live matching, hysteresis, and hard conservation clamp
        #    2100 W on Phase B matches Dishwasher ONLY (not Kettle on Phase A!)
        m_dish = match_dark_loads_live([kettle, dish], {"sensor.pa": 20.0, "sensor.pb": 2080.0}, 2100.0)
        self.assertEqual(list(m_dish.keys()), [dish["id"]])
        self.assertAlmostEqual(m_dish[dish["id"]], 2080.0, delta=1.0)

        #    Simultaneous Kettle (Phase A) + Dishwasher (Phase B)
        m_both = match_dark_loads_live([kettle, dish], {"sensor.pa": 2110.0, "sensor.pb": 2090.0}, 4200.0)
        self.assertEqual(set(m_both.keys()), {kettle["id"], dish["id"]})

        #    Hysteresis: 78% of 2100 W (1638 W) stays ON if previously active, but does NOT turn ON fresh
        m_fresh_low = match_dark_loads_live([dish], {"sensor.pa": 0.0, "sensor.pb": 1640.0}, 1640.0, prev_active_ids=set())
        self.assertEqual(m_fresh_low, {})
        m_stay_on = match_dark_loads_live([dish], {"sensor.pa": 0.0, "sensor.pb": 1640.0}, 1640.0, prev_active_ids={dish["id"]})
        self.assertIn(dish["id"], m_stay_on)

        #    Hard conservation clamp: when residual drops to 100 W, NEVER stays latched ON
        m_off = match_dark_loads_live([dish], {"sensor.pa": 0.0, "sensor.pb": 100.0}, 100.0, prev_active_ids={dish["id"]})
        self.assertEqual(m_off, {})

        #    Single-meter mode (no per-phase residuals)
        oven = normalize_dark_load({"name": "Oven", "area": "Kitchen", "watts_total": 2800.0})
        m_sm = match_dark_loads_live([oven], {}, 2750.0)
        self.assertIn(oven["id"], m_sm)

        #    Upper-bound closeness guard: an 838 W Blender must NOT falsely match an unknown
        #    1,760 W Microwave on the same phase (leaves full 1,760 W for Unidentified Loads!),
        #    while Blender + 180 W background DOES match, and once Microwave IS configured both
        #    running together (~2,600 W) match simultaneously!
        blender = normalize_dark_load({"name": "Blender", "area": "Kitchen", "watts_total": 838.0, "phases": ["sensor.pa"]})
        micro = normalize_dark_load({"name": "Microwave", "area": "Kitchen", "watts_total": 1760.0, "phases": ["sensor.pa"]})
        self.assertEqual(match_dark_loads_live([blender], {"sensor.pa": 1760.0, "sensor.pb": 10.0}, 1770.0), {})
        self.assertIn(blender["id"], match_dark_loads_live([blender], {"sensor.pa": 1018.0, "sensor.pb": 10.0}, 1028.0))
        m_bm = match_dark_loads_live([blender, micro], {"sensor.pa": 2600.0, "sensor.pb": 10.0}, 2610.0)
        self.assertEqual(set(m_bm.keys()), {blender["id"], micro["id"]})
        #    If Blender WAS already running and unknown Microwave turns on (840 -> 2600 W), Blender stays ON
        m_keep_b = match_dark_loads_live([blender], {"sensor.pa": 2600.0, "sensor.pb": 10.0}, 2610.0, prev_active_ids={blender["id"]})
        self.assertIn(blender["id"], m_keep_b)
        #    Symmetric L1 closest-signature ranking: at 915 W on Phase A, Toaster (980 W, |err|=65 W)
        #    beats Blender (838 W, |err|=77 W); single 1800 W load beats a 2-load sum (850+950 W).
        toaster_980 = normalize_dark_load({"name": "Toaster", "area": "Kitchen", "watts_total": 980.0, "phases": ["sensor.pa"]})
        m_closest = match_dark_loads_live([blender, toaster_980], {"sensor.pa": 915.0, "sensor.pb": 0.0}, 915.0)
        self.assertEqual(list(m_closest.keys()), [toaster_980["id"]])
        m_single = match_dark_loads_live([blender, toaster_980, micro], {"sensor.pa": 1790.0, "sensor.pb": 0.0}, 1790.0)
        self.assertEqual(list(m_single.keys()), [micro["id"]])

        # 3. Last-hour unidentified load hypothesis detection & clustering
        now_t = 10000.0
        samples = [
            (now_t - 1800, {"sensor.pa": 10.0, "sensor.pb": 15.0}, 25.0),
            # Short 5s glitch -> ignored
            (now_t - 1700, {"sensor.pa": 900.0, "sensor.pb": 10.0}, 910.0),
            (now_t - 1695, {"sensor.pa": 10.0, "sensor.pb": 10.0}, 20.0),
            # Brief 20s 469 W rinse/shutdown pulse (~2.6 Wh < 5 Wh & < 30 s) -> filtered out!
            (now_t - 1660, {"sensor.pa": 142.0, "sensor.pb": 327.0}, 469.0),
            (now_t - 1640, {"sensor.pa": 10.0, "sensor.pb": 10.0}, 20.0),
            # Under 300 W (220 W) -> ignored
            (now_t - 1600, {"sensor.pa": 220.0, "sensor.pb": 10.0}, 230.0),
            (now_t - 1400, {"sensor.pa": 10.0, "sensor.pb": 10.0}, 20.0),
            # Two cycling oven pulses on Phase B (~2400 W) -> clustered into 1 hypothesis (2 occurrences)
            (now_t - 1200, {"sensor.pa": 15.0, "sensor.pb": 2380.0}, 2395.0),
            (now_t - 1100, {"sensor.pa": 15.0, "sensor.pb": 2410.0}, 2425.0),
            (now_t - 1020, {"sensor.pa": 15.0, "sensor.pb": 10.0}, 25.0),
            (now_t - 800, {"sensor.pa": 10.0, "sensor.pb": 2420.0}, 2430.0),
            (now_t - 700, {"sensor.pa": 10.0, "sensor.pb": 10.0}, 20.0),
            # Currently active 450 W load on Phase A
            (now_t - 30, {"sensor.pa": 460.0, "sensor.pb": 10.0}, 470.0),
            (now_t - 5, {"sensor.pa": 450.0, "sensor.pb": 10.0}, 460.0),
        ]
        hyps = detect_unidentified_loads(samples, now_ts=now_t, min_watts=300.0)
        self.assertEqual(len(hyps), 2)
        # Active-now load sorts first
        self.assertTrue(hyps[0]["active_now"])
        self.assertAlmostEqual(hyps[0]["watts_total"], 455.0, delta=20.0)
        self.assertEqual(hyps[0]["phases"], ["sensor.pa"])
        # Cycling 2400 W oven clustered with 2 occurrences
        self.assertFalse(hyps[1]["active_now"])
        self.assertAlmostEqual(hyps[1]["watts_total"], 2400.0, delta=40.0)
        self.assertEqual(hyps[1]["occurrences"], 2)
        self.assertEqual(hyps[1]["phases"], ["sensor.pb"])
        # Dismissing hides that signature
        hyps_after = detect_unidentified_loads(samples, now_ts=now_t, min_watts=300.0, dismissed_sigs={hyps[0]["sig"]})
        self.assertEqual(len(hyps_after), 1)
        self.assertEqual(hyps_after[0]["sig"], hyps[1]["sig"])

        # 4. End-to-end Coordinator + virtual BinarySensor + Room discovery + WS CRUD + Live Capture
        handlers: dict[str, Any] = {}
        schemas: dict[str, Any] = {}
        ws_stub = types.ModuleType("homeassistant.components.websocket_api")

        def _capture_ws_cmd(schema: Any) -> Any:
            def _dec(fn: Any) -> Any:
                schemas[fn.__name__] = schema
                return fn
            return _dec

        ws_stub.websocket_command = _capture_ws_cmd
        ws_stub.require_admin = lambda fn: fn
        ws_stub.async_response = lambda fn: fn
        ws_stub.async_register_command = lambda _h, fn: handlers.__setitem__(fn.__name__, fn)
        prev_ws = sys.modules.get("homeassistant.components.websocket_api")
        sys.modules["homeassistant.components.websocket_api"] = ws_stub

        class _FakeConn:
            def __init__(self) -> None:
                self.results: list[dict[str, Any]] = []

            def send_result(self, _id: int, payload: dict[str, Any]) -> None:
                self.results.append(payload)

            def send_error(self, _id: int, code: str, msg: str) -> None:
                raise AssertionError(f"Unexpected WS error {code}: {msg}")

        try:
            hass = _FakeHass([
                {"entity_id": "sensor.tot", "state": "300", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
                {"entity_id": "sensor.pa", "state": "150", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
                {"entity_id": "sensor.pb", "state": "150", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            ])
            entry = types.SimpleNamespace(
                entry_id="dark_entry_1",
                data={},
                options={},
                async_on_unload=lambda _cb: None,
            )
            coord = WattologyCoordinator(hass, entry, store=_FakeStore())
            coord.model = {
                "total_sensor": "sensor.tot",
                "phase_sensors": ["sensor.pa", "sensor.pb"],
                "baseline_total": 300.0,
                "baseline_by_phase": {"sensor.pa": 150.0, "sensor.pb": 150.0},
                "features": [],
                "metered_consumers": [],
                "meter_topology": {"topology": "2-phase", "description": "2-phase"},
            }
            hass.config_entries = types.SimpleNamespace(async_entries=lambda _d: [entry])
            hass.data[DOMAIN] = {entry.entry_id: coord}
            ws_mod.async_register_websocket_commands(hass)
            conn = _FakeConn()

            # Set up virtual binary_sensor platform
            added_bs: list[Any] = []
            asyncio.run(bs_mod.async_setup_entry(hass, entry, lambda ents: added_bs.extend(ents)))
            self.assertEqual(len(added_bs), 0)

            # 4a. Live capture: start baseline at 300 W, turn on 2100 W Dishwasher on Phase B, measure
            asyncio.run(handlers["ws_capture_dark_load"](hass, conn, {"id": 1, "action": "start"}))
            self.assertTrue(conn.results[-1]["started"])
            hass._states[0]["state"] = "2400"
            hass._states[2]["state"] = "2250"
            asyncio.run(handlers["ws_capture_dark_load"](hass, conn, {"id": 2, "action": "measure"}))
            cap = conn.results[-1]
            self.assertTrue(cap["ok"])
            self.assertAlmostEqual(cap["watts_total"], 2100.0, delta=5.0)
            self.assertEqual(cap["phases"], ["sensor.pb"])

            # 4b. Unidentified load appears in live ring buffer after >=10s elevated residual
            import time as _time
            t_live = _time.time() + 10.0
            coord.compute_live_rooms(force=True, now_ts=t_live)
            live_hyp = coord.compute_live_rooms(force=True, now_ts=t_live + 25.0)
            self.assertEqual(len(live_hyp["hypothesized_dark_loads"]), 1)
            hyp_sig = live_hyp["hypothesized_dark_loads"][0]["sig"]

            # AggregatePowerSensor exposes hypothesized_dark_loads for the main dashboard card
            agg_tot = sensor_mod.AggregatePowerSensor(coord, entry.entry_id, "estimated_total_w", "Estimated Total Power", "estimated_total_power")
            self.assertEqual(len(agg_tot.extra_state_attributes["hypothesized_dark_loads"]), 1)

            # 4c. Save dark load via WS -> schema must NOT collide with HA's integer WS message `id`!
            save_schema = schemas["ws_save_dark_load"]
            self.assertFalse(
                any(getattr(k, "schema", k) == "id" for k in save_schema.keys()),
                "ws_save_dark_load must use `dark_load_id`, never HA's reserved integer `id`",
            )
            asyncio.run(handlers["ws_save_dark_load"](hass, conn, {
                "id": 110,
                "name": "Dishwasher",
                "area": "Laundry",
                "watts_total": 2100.0,
                "watts_by_phase": {"sensor.pb": 2100.0},
                "phases": ["sensor.pb"],
                "dismiss_sig": hyp_sig,
            }))
            self.assertEqual(len(entry.options[CONF_DARK_LOADS]), 1)
            self.assertEqual(entry.options[CONF_DARK_LOADS][0]["id"], "dishwasher")
            # Editing existing dark load passes `dark_load_id` cleanly
            asyncio.run(handlers["ws_save_dark_load"](hass, conn, {
                "id": 111,
                "dark_load_id": "dishwasher",
                "name": "Dishwasher",
                "area": "Laundry",
                "watts_total": 2100.0,
                "watts_by_phase": {"sensor.pb": 2100.0},
                "phases": ["sensor.pb"],
            }))
            self.assertEqual(len(entry.options[CONF_DARK_LOADS]), 1)
            self.assertEqual(len(added_bs), 1)
            dl_ent = added_bs[0]
            self.assertTrue(dl_ent.is_on)
            self.assertEqual(dl_ent.extra_state_attributes["area"], "Laundry")
            self.assertAlmostEqual(dl_ent.extra_state_attributes["watts_live"], 2100.0, delta=5.0)

            # Room discovery includes dark-load-only area ("Laundry")
            self.assertIn("Laundry", sensor_mod._discover_model_areas(coord.model, None, entry.options[CONF_DARK_LOADS]))

            # Live rooms & Top Consumers now include Dishwasher in Laundry (with dark_load_id for 👎),
            # unaccounted drops to 0 W, and previously hypothesized ~2100 W Phase B load disappears!
            live_after = coord.compute_live_rooms(force=True, now_ts=t_live + 30.0)
            self.assertAlmostEqual(live_after["rooms"]["Laundry"], 2100.0, delta=5.0)
            self.assertAlmostEqual(live_after["unaccounted_w"], 0.0, delta=5.0)
            self.assertEqual(live_after["hypothesized_dark_loads"], [])
            self.assertTrue(
                any(c["name"] == "Dishwasher" and c["kind"] == "dark_load" and c["dark_load_id"] == "dishwasher"
                    for c in live_after["active_consumers"])
            )

            # 4c2. Clicking 👎 (wattology/reject_dark_load) turns Dishwasher OFF immediately and
            #      surfaces ~2100 W right back under Unidentified Loads so user can name a new load!
            asyncio.run(handlers["ws_reject_dark_load"](hass, conn, {"id": 112, "dark_load_id": "dishwasher"}))
            self.assertFalse(dl_ent.is_on)
            live_rej = coord.compute_live_rooms()
            self.assertEqual(len(live_rej["hypothesized_dark_loads"]), 1)
            self.assertAlmostEqual(live_rej["hypothesized_dark_loads"][0]["watts_total"], 2100.0, delta=25.0)

            # Turning power back down to idle (<200 W) auto-clears the rejection so next run matches!
            hass._states[0]["state"] = "300"
            hass._states[2]["state"] = "150"
            coord.compute_live_rooms(force=True, now_ts=t_live + 40.0)
            self.assertFalse(dl_ent.is_on)
            self.assertNotIn("dishwasher", coord._rejected_dark_loads)
            hass._states[0]["state"] = "2400"
            hass._states[2]["state"] = "2250"
            coord.compute_live_rooms(force=True, now_ts=t_live + 50.0)
            self.assertTrue(dl_ent.is_on)
            hass._states[0]["state"] = "300"
            hass._states[2]["state"] = "150"
            coord.compute_live_rooms(force=True, now_ts=t_live + 60.0)
            self.assertFalse(dl_ent.is_on)

            # 4d. Delete dark load removes it cleanly
            dl_id = entry.options[CONF_DARK_LOADS][0]["id"]
            asyncio.run(handlers["ws_delete_dark_load"](hass, conn, {"id": 4, "dark_load_id": dl_id}))
            self.assertEqual(entry.options[CONF_DARK_LOADS], [])
            self.assertEqual(conn.results[-1]["dark_loads"], [])

            # 4e. Startup residual backfill recovers an unexplained space heater run from
            #     20 minutes ago even right after a Home Assistant restart!
            now_utc = dt.datetime.now(dt.timezone.utc)
            hist_backfill = {
                "sensor.tot": [
                    {"state": "300", "last_changed": (now_utc - dt.timedelta(minutes=60)).isoformat(), "attributes": {"unit_of_measurement": "W"}},
                    {"state": "1430", "last_changed": (now_utc - dt.timedelta(minutes=20)).isoformat(), "attributes": {"unit_of_measurement": "W"}},
                    {"state": "300", "last_changed": (now_utc - dt.timedelta(minutes=16)).isoformat(), "attributes": {"unit_of_measurement": "W"}},
                ],
                "sensor.pa": [
                    {"state": "150", "last_changed": (now_utc - dt.timedelta(minutes=60)).isoformat(), "attributes": {"unit_of_measurement": "W"}},
                ],
                "sensor.pb": [
                    {"state": "150", "last_changed": (now_utc - dt.timedelta(minutes=60)).isoformat(), "attributes": {"unit_of_measurement": "W"}},
                    {"state": "1280", "last_changed": (now_utc - dt.timedelta(minutes=20)).isoformat(), "attributes": {"unit_of_measurement": "W"}},
                    {"state": "150", "last_changed": (now_utc - dt.timedelta(minutes=16)).isoformat(), "attributes": {"unit_of_measurement": "W"}},
                ],
            }
            coord_restart = WattologyCoordinator(
                hass,
                entry,
                store=_FakeStore(),
                history_fn=lambda _h, _s, _e, ids: {i: hist_backfill.get(i, []) for i in ids},
            )
            coord_restart.model = dict(coord.model)
            seeded_n = asyncio.run(coord_restart.async_seed_residual_history(lookback_minutes=65.0))
            self.assertGreater(seeded_n, 100)
            live_restarted = coord_restart.compute_live_rooms(force=True)
            hyps_r = live_restarted["hypothesized_dark_loads"]
            self.assertEqual(len(hyps_r), 1)
            self.assertAlmostEqual(hyps_r[0]["watts_total"], 1130.0, delta=25.0)
            self.assertEqual(hyps_r[0]["phases"], ["sensor.pb"])
            self.assertFalse(hyps_r[0]["active_now"])
        finally:
            if prev_ws is None:
                sys.modules.pop("homeassistant.components.websocket_api", None)
            else:
                sys.modules["homeassistant.components.websocket_api"] = prev_ws

    def test_dark_load_multi_wattage_signatures(self) -> None:
        """Unmetered appliances support multiple wattages with mutual exclusion and append_to_id."""
        import numpy as np
        import custom_components.wattology.binary_sensor as bs_mod
        import custom_components.wattology.websocket_api as ws_mod
        from custom_components.wattology.const import CONF_DARK_LOADS, DOMAIN
        from custom_components.wattology.coordinator import WattologyCoordinator
        from custom_components.wattology.core.dark_loads import (
            detect_unidentified_loads,
            evaluate_dark_loads_on_residuals,
            find_dark_load_collisions,
            match_dark_loads_live,
            normalize_dark_load,
        )

        # 1. Normalization: legacy single-wattage + multi-wattage deduplication & sorting
        legacy = normalize_dark_load(
            {"name": "Kettle", "area": "Kitchen", "watts_total": 1800, "phases": ["sensor.pa"]}
        )
        self.assertIsNotNone(legacy)
        self.assertEqual(len(legacy["signatures"]), 1)
        self.assertEqual(legacy["all_phases"], ["sensor.pa"])

        heater = normalize_dark_load(
            {
                "name": "Space Heater",
                "area": "Bedroom",
                "signatures": [
                    {"watts_total": 750, "phases": ["sensor.pc"]},
                    {"watts_total": 765, "phases": ["sensor.pc"]},  # within 25 W -> deduped
                    {"watts_total": 1500, "phases": ["sensor.pc"]},
                ],
            }
        )
        self.assertIsNotNone(heater)
        self.assertEqual([s["watts_total"] for s in heater["signatures"]], [1500.0, 750.0])
        self.assertEqual(heater["watts_total"], 1500.0)
        self.assertEqual(heater["all_phases"], ["sensor.pc"])

        # 2. Mutually exclusive matching across low, high, transitions, and 2250 W non-sum
        blender = normalize_dark_load(
            {"name": "Blender", "area": "Kitchen", "watts_total": 800, "phases": ["sensor.pa"]}
        )
        loads = [heater, blender]

        # Low setting (750 W)
        m_low = match_dark_loads_live(loads, resid_by_phase={"sensor.pa": 0.0, "sensor.pc": 760.0}, resid_total=760.0)
        self.assertEqual(set(m_low.keys()), {"space_heater"})
        self.assertAlmostEqual(m_low["space_heater"], 750.0, delta=5.0)

        # Transition low -> high (1500 W) while previously active
        m_high = match_dark_loads_live(
            loads,
            resid_by_phase={"sensor.pa": 0.0, "sensor.pc": 1480.0},
            resid_total=1480.0,
            prev_active_ids={"space_heater"},
        )
        self.assertEqual(set(m_high.keys()), {"space_heater"})
        self.assertAlmostEqual(m_high["space_heater"], 1480.0, delta=5.0)

        # Mutual exclusion: 2250 W (= 750 + 1500) on Phase C must NOT sum two signatures of Space Heater!
        m_no_sum = match_dark_loads_live(loads, resid_by_phase={"sensor.pa": 0.0, "sensor.pc": 2250.0}, resid_total=2250.0)
        self.assertEqual(m_no_sum, {})

        # Co-occurring distinct appliances across phases still match together
        m_both = match_dark_loads_live(loads, resid_by_phase={"sensor.pa": 810.0, "sensor.pc": 755.0}, resid_total=1565.0)
        self.assertEqual(set(m_both.keys()), {"space_heater", "blender"})
        self.assertAlmostEqual(m_both["space_heater"], 750.0, delta=5.0)
        self.assertAlmostEqual(m_both["blender"], 800.0, delta=5.0)

        # 3. Collision detection catches secondary-signature overlap on same phase
        toaster = normalize_dark_load(
            {"name": "Toaster", "area": "Kitchen", "watts_total": 780, "phases": ["sensor.pc"]}
        )
        colls = find_dark_load_collisions([heater, toaster])
        self.assertEqual(len(colls), 1)
        self.assertEqual(colls[0]["ids"], ["space_heater", "toaster"])

        # 4. Hypothesis suppression checks secondary signatures
        t0 = 1_700_000_000.0
        samples = [(t0 + i * 15.0, {"sensor.pc": 755.0}, 755.0) for i in range(10)]
        hyps = detect_unidentified_loads(samples, now_ts=t0 + 150.0, configured_dark_loads=[heater])
        self.assertEqual(hyps, [])

        # 5. Post-fit test R²/MAE evaluation credits both 750 W and 1500 W intervals accurately
        n = 30
        resid_tot = np.zeros(n, dtype=float)
        resid_tot[5:12] = 750.0
        resid_tot[15:24] = 1500.0
        dark_by_p, dark_tot, active_rows = evaluate_dark_loads_on_residuals(
            [heater], {"sensor.pc": resid_tot.copy()}, resid_tot
        )
        self.assertEqual(active_rows, 16)
        self.assertLess(float(np.max(np.abs(resid_tot - dark_tot))), 1.0)
        self.assertLess(float(np.max(np.abs(resid_tot - dark_by_p["sensor.pc"]))), 1.0)

        # 6. End-to-end WS: append_to_id adds a wattage without creating a second binary_sensor
        handlers: dict[str, Any] = {}
        ws_stub = types.ModuleType("homeassistant.components.websocket_api")
        ws_stub.websocket_command = lambda _schema: (lambda fn: fn)
        ws_stub.require_admin = lambda fn: fn
        ws_stub.async_response = lambda fn: fn
        ws_stub.async_register_command = lambda _h, fn: handlers.__setitem__(fn.__name__, fn)
        prev_ws = sys.modules.get("homeassistant.components.websocket_api")
        sys.modules["homeassistant.components.websocket_api"] = ws_stub

        class _FakeConn:
            def __init__(self) -> None:
                self.results: list[dict[str, Any]] = []

            def send_result(self, _id: int, payload: dict[str, Any]) -> None:
                self.results.append(payload)

            def send_error(self, _id: int, code: str, msg: str) -> None:
                raise AssertionError(f"Unexpected WS error {code}: {msg}")

        try:
            hass = _FakeHass([
                {"entity_id": "sensor.tot", "state": "1050", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
                {"entity_id": "sensor.pa", "state": "150", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
                {"entity_id": "sensor.pb", "state": "900", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            ])
            entry = types.SimpleNamespace(
                entry_id="dark_multi_1",
                data={},
                options={},
                async_on_unload=lambda _cb: None,
            )
            coord = WattologyCoordinator(hass, entry, store=_FakeStore())
            coord.model = {
                "total_sensor": "sensor.tot",
                "phase_sensors": ["sensor.pa", "sensor.pb"],
                "baseline_total": 300.0,
                "baseline_by_phase": {"sensor.pa": 150.0, "sensor.pb": 150.0},
                "features": [],
                "metered_consumers": [],
                "meter_topology": {"topology": "2-phase", "description": "2-phase"},
            }
            hass.config_entries = types.SimpleNamespace(async_entries=lambda _d: [entry])
            hass.data[DOMAIN] = {entry.entry_id: coord}
            ws_mod.async_register_websocket_commands(hass)
            conn = _FakeConn()

            added_bs: list[Any] = []
            asyncio.run(bs_mod.async_setup_entry(hass, entry, lambda ents: added_bs.extend(ents)))

            # Create Space Heater with 1500 W first
            asyncio.run(handlers["ws_save_dark_load"](hass, conn, {
                "id": 1,
                "name": "Space Heater",
                "area": "Bedroom",
                "watts_total": 1500.0,
                "watts_by_phase": {"sensor.pb": 1500.0},
                "phases": ["sensor.pb"],
            }))
            self.assertEqual(len(added_bs), 1)
            dl_ent = added_bs[0]
            # Currently Phase B residual is 750 W -> 1500 W alone does not match
            self.assertFalse(dl_ent.is_on)

            # Append 750 W via append_to_id -> still ONE binary_sensor, now matches 750 W live!
            asyncio.run(handlers["ws_save_dark_load"](hass, conn, {
                "id": 2,
                "append_to_id": "space_heater",
                "watts_total": 750.0,
                "watts_by_phase": {"sensor.pb": 750.0},
                "phases": ["sensor.pb"],
            }))
            self.assertEqual(len(entry.options[CONF_DARK_LOADS]), 1)
            self.assertEqual(len(added_bs), 1)
            self.assertEqual(dl_ent.extra_state_attributes["watts_signatures"], [1500, 750])
            self.assertTrue(dl_ent.is_on)
            self.assertAlmostEqual(dl_ent.extra_state_attributes["watts_live"], 750.0, delta=5.0)

            # Full signatures edit can remove the 750 W signature cleanly
            asyncio.run(handlers["ws_save_dark_load"](hass, conn, {
                "id": 3,
                "dark_load_id": "space_heater",
                "name": "Space Heater",
                "area": "Bedroom",
                "signatures": [{"watts_total": 1500.0, "phases": ["sensor.pb"]}],
            }))
            self.assertEqual(dl_ent.extra_state_attributes["watts_signatures"], [1500])
            self.assertFalse(dl_ent.is_on)
        finally:
            if prev_ws is None:
                sys.modules.pop("homeassistant.components.websocket_api", None)
            else:
                sys.modules["homeassistant.components.websocket_api"] = prev_ws

    def test_channel_residuals_sensors_switch_and_dashboard(self) -> None:
        """AC Phases & Circuits expose per-channel residual sensors and a temporary Residuals toggle."""
        import custom_components.wattology.dashboard as dash_mod
        import custom_components.wattology.sensor as sensor_mod
        import custom_components.wattology.switch as switch_mod
        from custom_components.wattology.const import DOMAIN
        from custom_components.wattology.coordinator import WattologyCoordinator

        # 1. 3-phase model: ChannelResidualPowerSensor computes signed post-load residuals
        hass = _FakeHass([
            {"entity_id": "sensor.tot", "state": "1060", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.meter_a", "state": "160", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.meter_b", "state": "90", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.meter_c", "state": "810", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "light.desk", "state": "on", "attributes": {"friendly_name": "Desk"}},
        ])
        entry = types.SimpleNamespace(entry_id="chan_res_1", data={}, options={}, async_on_unload=lambda _cb: None)
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())
        coord.model = {
            "total_sensor": "sensor.tot",
            "phase_sensors": ["sensor.meter_a", "sensor.meter_b", "sensor.meter_c"],
            "baseline_total": 300.0,
            "baseline_by_phase": {"sensor.meter_a": 100.0, "sensor.meter_b": 100.0, "sensor.meter_c": 100.0},
            "features": [
                {
                    "name": "light.desk",
                    "members": ["light.desk"],
                    "area": "Office",
                    "watts_total": 60.0,
                    "watts_by_phase": {"sensor.meter_a": 60.0, "sensor.meter_b": 0.0, "sensor.meter_c": 0.0},
                }
            ],
            "metered_consumers": [],
            "meter_topology": {"topology": "3-phase", "description": "3-phase"},
        }
        hass.data[DOMAIN] = {entry.entry_id: coord}

        added_sensors: list[Any] = []
        asyncio.run(sensor_mod.async_setup_entry(hass, entry, lambda ents: added_sensors.extend(ents)))
        res_sensors = [s for s in added_sensors if isinstance(s, sensor_mod.ChannelResidualPowerSensor)]
        self.assertEqual(len(res_sensors), 3)
        by_ch = {s._channel_entity_id: s for s in res_sensors}
        # Phase A: 160 actual - 60 desk - 100 baseline = 0 W
        self.assertAlmostEqual(by_ch["sensor.meter_a"].native_value, 0.0, delta=0.5)
        # Phase B: 90 actual - 100 baseline = -10 W (signed residual!)
        self.assertAlmostEqual(by_ch["sensor.meter_b"].native_value, -10.0, delta=0.5)
        # Phase C: 810 actual - 100 baseline = +710 W unexplained load
        self.assertAlmostEqual(by_ch["sensor.meter_c"].native_value, 710.0, delta=0.5)
        self.assertEqual(by_ch["sensor.meter_c"]._attr_name, "Phase C Residual Power")

        # 2. Switch behavior: ShowPhaseResidualsSwitch toggles independently and auto-resets on Hide
        added_sw: list[Any] = []
        asyncio.run(switch_mod.async_setup_entry(hass, entry, lambda ents: added_sw.extend(ents)))
        self.assertEqual(len(added_sw), 2)
        phases_sw = next(s for s in added_sw if isinstance(s, switch_mod.ShowACPhasesSwitch))
        resid_sw = next(s for s in added_sw if isinstance(s, switch_mod.ShowPhaseResidualsSwitch))
        self.assertFalse(phases_sw.is_on)
        self.assertFalse(resid_sw.is_on)

        asyncio.run(phases_sw.async_turn_on())
        asyncio.run(resid_sw.async_turn_on())
        self.assertTrue(phases_sw.is_on)
        self.assertTrue(resid_sw.is_on)

        # Hiding AC Phases resets temporary Residuals mode back to off
        asyncio.run(phases_sw.async_turn_off())
        self.assertFalse(phases_sw.is_on)
        self.assertFalse(resid_sw.is_on)

        # 3. Dashboard section contains Residuals/Measured badges and conditional tiles + graphs
        entities = dash_mod._resolve_wattology_entities(hass, entry.entry_id)
        cfg = dash_mod.build_wattology_dashboard_config(entities=entities, model=coord.model)
        sections = cfg["views"][0]["sections"]
        phase_sec = next(s for s in sections if s["cards"][0].get("heading") == "Mains")
        badges = phase_sec["cards"][0]["badges"]
        self.assertEqual([b["text"] for b in badges], ["Residuals", "Measured", "Hide"])
        tiles = [c for c in phase_sec["cards"] if c.get("type") == "tile"]
        graphs = [c for c in phase_sec["cards"] if c.get("type") == "statistics-graph"]
        self.assertEqual(len(tiles), 6)  # 3 measured + 3 residual
        self.assertEqual(len(graphs), 2)  # 1 measured + 1 residual
        self.assertEqual([t["name"] for t in tiles[3:]], ["Phase A Residual", "Phase B Residual", "Phase C Residual"])
        self.assertEqual(graphs[0]["visibility"][0]["state_not"], "on")
        self.assertEqual(graphs[1]["visibility"][0]["state"], "on")

        # 4. Per-circuit model: also computes circuit residuals (actual - smart loads - circuit baseline)
        hass_c = _FakeHass([
            {"entity_id": "sensor.tot", "state": "550", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.kitchen_power", "state": "450", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.office_power", "state": "100", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "light.kitchen", "state": "on", "attributes": {"friendly_name": "Kitchen"}},
        ])
        entry_c = types.SimpleNamespace(entry_id="chan_res_c", data={}, options={}, async_on_unload=lambda _cb: None)
        coord_c = WattologyCoordinator(hass_c, entry_c, store=_FakeStore())
        coord_c.model = {
            "total_sensor": "sensor.tot",
            "phase_sensors": ["sensor.kitchen_power", "sensor.office_power"],
            "monitored_circuits": ["sensor.kitchen_power", "sensor.office_power"],
            "circuit_areas": {"sensor.kitchen_power": "Kitchen", "sensor.office_power": "Office"},
            "baseline_total": 100.0,
            "baseline_by_phase": {"sensor.kitchen_power": 50.0, "sensor.office_power": 50.0},
            "features": [
                {
                    "name": "light.kitchen",
                    "members": ["light.kitchen"],
                    "area": "Kitchen",
                    "watts_total": 40.0,
                    "watts_by_phase": {"sensor.kitchen_power": 40.0, "sensor.office_power": 0.0},
                }
            ],
            "metered_consumers": [],
            "meter_topology": {"topology": "per-circuit", "description": "per-circuit"},
        }
        live_c = coord_c.compute_live_rooms(force=True)
        # Kitchen circuit: 450 actual - 40 light - 50 baseline = 360 W unexplained
        self.assertAlmostEqual(live_c["channel_residuals"]["sensor.kitchen_power"], 360.0, delta=0.5)
        # Office circuit: 100 actual - 0 smart - 50 baseline = 50 W
        self.assertAlmostEqual(live_c["channel_residuals"]["sensor.office_power"], 50.0, delta=0.5)

        cfg_c = dash_mod.build_wattology_dashboard_config(entities=entities, model=coord_c.model)
        circ_sec = next(s for s in cfg_c["views"][0]["sections"] if s["cards"][0].get("heading") == "Circuits")
        self.assertEqual([b["text"] for b in circ_sec["cards"][0]["badges"]], ["Residuals", "Measured", "Hide"])

    def test_recorder_optimizations_unrecorded_attrs_deadbands_and_10wh_step(self) -> None:
        """Entities exclude UI blobs from Recorder, debounce noisy W updates, and step energy by 10 Wh."""
        import custom_components.wattology.binary_sensor as bs_mod
        import custom_components.wattology.image as img_mod
        import custom_components.wattology.sensor as sensor_mod
        from custom_components.wattology.coordinator import WattologyCoordinator

        # 1. _unrecorded_attributes excludes large / constantly changing UI attributes
        self.assertIn("top_consumers", sensor_mod.AggregatePowerSensor._unrecorded_attributes)
        self.assertIn("hypothesized_dark_loads", sensor_mod.AggregatePowerSensor._unrecorded_attributes)
        self.assertIn("learned_devices", sensor_mod.RoomEstimatedPowerSensor._unrecorded_attributes)
        self.assertIn("pre_dark_residual_w", sensor_mod.ChannelResidualPowerSensor._unrecorded_attributes)
        self.assertIn("audit_ai_report", sensor_mod.WattologyStatusSensor._unrecorded_attributes)
        self.assertIn("signatures", bs_mod.DarkLoadBinarySensor._unrecorded_attributes)
        self.assertIn("months", img_mod.LongTermEnergyImageEntity._unrecorded_attributes)

        # 2. Power & residual deadbands + zero-crossing + 5-minute heartbeat
        hass = _FakeHass([])
        entry = types.SimpleNamespace(entry_id="rec_opt_1", data={}, options={}, async_on_unload=lambda _cb: None)
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())

        room_s = sensor_mod.RoomEstimatedPowerSensor(coord, entry.entry_id, "Office")
        room_s._last_written_value = 0
        room_s._last_written_ts = 1000.0
        # 0 W -> 1 W zero crossing always writes immediately
        self.assertTrue(room_s._should_write_live(1, None, 1010.0))
        # 50 W -> 51 W (<2 W deadband) suppressed inside 5 min, allowed on >=2 W or >=300 s heartbeat
        room_s._last_written_value = 50
        self.assertFalse(room_s._should_write_live(51, None, 1020.0))
        self.assertTrue(room_s._should_write_live(52, None, 1020.0))
        self.assertTrue(room_s._should_write_live(51, None, 1305.0))

        res_s = sensor_mod.ChannelResidualPowerSensor(coord, entry.entry_id, "sensor.pa", "Phase A")
        res_s._last_written_value = 10
        res_s._last_written_ts = 1000.0
        # 10 W -> 14 W (<5 W residual deadband) suppressed; 10 W -> 15 W writes immediately; 300 s heartbeat writes
        self.assertFalse(res_s._should_write_live(14, None, 1020.0))
        self.assertTrue(res_s._should_write_live(15, None, 1020.0))
        self.assertTrue(res_s._should_write_live(13, None, 1305.0))

        # 3. CumulativeEnergySensor writes at most once per 10 Wh (0.01 kWh) with zero drift
        en = sensor_mod.CumulativeEnergySensor(coord, entry.entry_id, area="Office")
        writes: list[float] = []
        en.async_write_ha_state = lambda: writes.append(en.native_value)
        en._last_written_key = (0.0, None)
        # Integrate 100 W in 1-minute (1.67 Wh) ticks for 60 minutes (= 100 Wh = 0.10 kWh exact)
        t = 0.0
        en.integrate_sample(100.0, now_monotonic=t)
        for _ in range(60):
            t += 60.0
            en.integrate_sample(100.0, now_monotonic=t)
            key = (en.native_value, en._last_reset)
            if key != en._last_written_key:
                en._last_written_key = key
                en.async_write_ha_state()
        self.assertEqual(en.native_value, 0.10)
        # 100 Wh accumulated -> exactly 10 state writes (once per 10 Wh), not 60!
        self.assertEqual(len(writes), 10)

    def test_dark_load_pulse_train_duration_splitting_and_device_association(self) -> None:
        """Dark loads collapse PWM pulse trains, split by duration band, and associate with running HA devices."""
        from custom_components.wattology.core.dark_loads import detect_unidentified_loads

        t0 = 1_700_000_000.0

        # 1. Pulse-train collapsing: 4 short 45s pulses at 1200W separated by 90s gaps -> 1 run with pulse_count=4
        samples_pwm: list[tuple[float, dict[str, float], float]] = []
        pulse_windows = [(100, 145), (235, 280), (370, 415), (505, 550)]
        for s in range(0, 650, 15):
            active = any(a <= s <= b for a, b in pulse_windows)
            w = 1200.0 if active else 0.0
            samples_pwm.append((t0 + s, {"sensor.pa": w}, w))
        hyps_pwm = detect_unidentified_loads(samples_pwm, now_ts=t0 + 650.0, min_watts=300.0)
        self.assertEqual(len(hyps_pwm), 1)
        self.assertEqual(hyps_pwm[0].get("pulse_count"), 4)
        self.assertAlmostEqual(hyps_pwm[0]["watts_total"], 1200.0, delta=25.0)
        # Active duration is the sum of the 4 x 45s pulses = 180s
        self.assertAlmostEqual(hyps_pwm[0]["duration_s"], 180.0, delta=15.0)

        # 2. Duration-band splitting: 90s kettle (1500W) vs 20-min heater (1500W) on same phase -> 2 distinct hypotheses
        samples_dur: list[tuple[float, dict[str, float], float]] = []
        for s in range(0, 2400, 30):
            # Short 90s run [120..210] and long 1200s run [600..1800]
            w = 1500.0 if ((120 <= s <= 210) or (600 <= s <= 1800)) else 0.0
            samples_dur.append((t0 + s, {"sensor.pa": w}, w))
        hyps_dur = detect_unidentified_loads(samples_dur, now_ts=t0 + 2000.0, min_watts=300.0)
        self.assertEqual(len(hyps_dur), 2)
        sigs = {h["sig"] for h in hyps_dur}
        self.assertEqual(len(sigs), 2)
        durs = sorted(h["duration_s"] for h in hyps_dur)
        self.assertLess(durs[0], 200.0)
        self.assertGreater(durs[1], 1000.0)

        # 3. Running-device association: cycling 1400W load runs only when climate.office_ac is ON
        #    while switch.server is always ON (base_rate=1.0 -> ignored) and light.desk is a light (ignored).
        samples_assoc: list[tuple[float, dict[str, float], float]] = []
        dev_on_hist: list[tuple[float, frozenset[str]]] = []
        for s in range(0, 3000, 30):
            ac_on = (300 <= s <= 750) or (1500 <= s <= 1950)
            load_on = (330 <= s <= 690) or (1530 <= s <= 1890)
            w = 1400.0 if load_on else 0.0
            samples_assoc.append((t0 + s, {"sensor.pa": w}, w))
            on_set = {"switch.server", "light.desk"}
            if ac_on:
                on_set.add("climate.office_ac")
            dev_on_hist.append((t0 + s, frozenset(on_set)))
        hyps_assoc = detect_unidentified_loads(
            samples_assoc,
            now_ts=t0 + 2970.0,
            min_watts=300.0,
            device_on_history=dev_on_hist,
            device_names={
                "climate.office_ac": "Office AC",
                "switch.server": "Home Server",
                "light.desk": "Desk Light",
            },
        )
        self.assertEqual(len(hyps_assoc), 1)
        self.assertEqual(hyps_assoc[0].get("likely_device"), "climate.office_ac")
        self.assertEqual(hyps_assoc[0].get("likely_device_name"), "Office AC")
        self.assertGreaterEqual(float(hyps_assoc[0].get("likely_device_lift") or 0.0), 2.0)

    def test_energy_dashboard_hints_config_flow_fallback_and_opt_in_export(self) -> None:
        """Energy Dashboard extracts grid/solar/battery hints, aids empty setup, and exports rooms idempotently."""
        import custom_components.wattology.config_flow as cf_mod
        import custom_components.wattology.energy_dashboard as ed_mod
        import custom_components.wattology.websocket_api as ws_mod
        from custom_components.wattology.const import DOMAIN
        from custom_components.wattology.coordinator import WattologyCoordinator

        class _FakeEnergyManager:
            def __init__(self, data: dict[str, Any]) -> None:
                self.data = data
                self.update_calls = 0

            async def async_update(self, patch: dict[str, Any]) -> None:
                self.update_calls += 1
                self.data = {**self.data, **patch}

        prefs = {
            "energy_sources": [
                {"type": "grid", "power_config": {"stat_rate": "sensor.grid_import_w"}},
                {"type": "solar", "stat_rate": "sensor.power_now"},
                {"type": "battery", "power_config": {"stat_rate": "sensor.pack_flow"}},
            ],
            "device_consumption": [
                {"stat_consumption": "sensor.existing_ev_kwh", "name": "EV Charger"},
            ],
        }
        hints = ed_mod.extract_energy_dashboard_hints(prefs)
        self.assertEqual(hints["grid_power"], ["sensor.grid_import_w"])
        self.assertEqual(hints["solar_power"], ["sensor.power_now"])
        self.assertEqual(hints["battery_power"], ["sensor.pack_flow"])
        self.assertEqual(hints["device_energy_ids"], ["sensor.existing_ev_kwh"])

        # 1. ConfigFlow falls back to Energy Dashboard grid power sensor when auto-detection raises ValueError
        hass_fb = _FakeHass([
            {"entity_id": "sensor.grid_import_w", "state": "unknown", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
        ])
        hass_fb.data["energy"] = _FakeEnergyManager(prefs)
        flow = cf_mod.WattologyConfigFlow()
        flow.hass = hass_fb
        det, summary = asyncio.run(flow._async_prepare_detected_setup())
        self.assertEqual(det["total"], "sensor.grid_import_w")
        self.assertIn("Energy Dashboard", summary)

        # 2. Opt-in Energy Dashboard export via WS appends Wattology rooms + baseline without touching existing items
        hass = _FakeHass([
            {
                "entity_id": "sensor.kitchen_estimated_energy",
                "state": "1.25",
                "attributes": {"device_class": "energy", "unit_of_measurement": "kWh", "wattology_role": "room_energy", "area": "Kitchen"},
            },
            {
                "entity_id": "sensor.office_estimated_energy",
                "state": "0.80",
                "attributes": {"device_class": "energy", "unit_of_measurement": "kWh", "wattology_role": "room_energy", "area": "Office"},
            },
            {
                "entity_id": "sensor.house_baseline_energy",
                "state": "2.10",
                "attributes": {"device_class": "energy", "unit_of_measurement": "kWh", "wattology_role": "baseline_energy"},
            },
        ])
        mgr = _FakeEnergyManager(prefs)
        hass.data["energy"] = mgr
        entry = types.SimpleNamespace(entry_id="ed_entry_1", data={}, options={}, async_on_unload=lambda _cb: None)
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())
        coord.model = {
            "total_sensor": "sensor.grid_import_w",
            "phase_sensors": [],
            "baseline_total": 180.0,
            "features": [
                {"name": "light.kitchen", "members": ["light.kitchen"], "area": "Kitchen", "watts_total": 45.0},
                {"name": "light.office", "members": ["light.office"], "area": "Office", "watts_total": 35.0},
            ],
            "metered_consumers": [],
        }
        hass.data[DOMAIN] = {entry.entry_id: coord}

        payload_before = ws_mod.build_settings_payload(hass)
        ed_before = payload_before["energy_dashboard"]
        self.assertTrue(ed_before["available"])
        self.assertEqual(ed_before["exportable_count"], 3)
        self.assertEqual(ed_before["already_exported_count"], 0)
        self.assertEqual(ed_before["remaining_count"], 3)

        # First export adds all 3 while preserving existing EV Charger untouched
        res1 = asyncio.run(ed_mod.async_export_wattology_energy_to_dashboard(hass, entry, coord))
        self.assertTrue(res1["available"])
        self.assertEqual(len(res1["added"]), 3)
        self.assertEqual(res1["status"]["remaining_count"], 0)
        self.assertEqual(mgr.update_calls, 1)
        stats_after = [d["stat_consumption"] for d in mgr.data["device_consumption"]]
        self.assertEqual(stats_after[0], "sensor.existing_ev_kwh")
        self.assertIn("sensor.kitchen_estimated_energy", stats_after)
        self.assertIn("sensor.office_estimated_energy", stats_after)
        self.assertIn("sensor.house_baseline_energy", stats_after)

        # Second export is completely idempotent (no duplicate entries, no extra async_update call)
        res2 = asyncio.run(ed_mod.async_export_wattology_energy_to_dashboard(hass, entry, coord))
        self.assertEqual(res2["added"], [])
        self.assertEqual(len(res2["already_present"]), 3)
        self.assertEqual(mgr.update_calls, 1)

    def test_phase_only_setup_locks_virtual_total_and_skips_redetection(self) -> None:
        """Confirming a phase-only setup (blank total_sensor + explicit phases) in setup or
        Settings locks CONF_TOTAL_SENSOR to virtual:sum_of_phases so later Learn Loads runs
        never re-run topology discovery or hijack total_sensor."""
        from unittest.mock import AsyncMock, patch

        _install_ha_stubs()
        import custom_components.wattology.config_flow as cf_mod
        import custom_components.wattology.websocket_api as ws_mod
        from custom_components.wattology.const import CONF_PHASE_SENSORS, CONF_TOTAL_SENSOR, DOMAIN
        from custom_components.wattology.coordinator import WattologyCoordinator

        # 1. Initial ConfigFlow confirmation with virtual:sum_of_phases (blank total_sensor)
        hass = _FakeHass([
            {"entity_id": "sensor.leg_a", "state": "400", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.leg_b", "state": "350", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
        ])
        mock_vtot = AsyncMock(return_value={
            "topology": "2-phase",
            "total_sensor": "virtual:sum_of_phases",
            "phase_sensors": ["sensor.leg_a", "sensor.leg_b"],
            "description": "2-phase split-phase meter (no total)",
            "_detected_metered": [],
        })
        flow = cf_mod.WattologyConfigFlow()
        flow.hass = hass
        with patch.object(cf_mod, "_async_detect_topology_with_history", mock_vtot):
            asyncio.run(flow.async_step_user(None))
            created = asyncio.run(flow.async_step_user({
                CONF_TOTAL_SENSOR: "",
                CONF_PHASE_SENSORS: ["sensor.leg_a", "sensor.leg_b"],
            }))
        self.assertEqual(created["options"][CONF_TOTAL_SENSOR], "virtual:sum_of_phases")
        self.assertEqual(created["options"][CONF_PHASE_SENSORS], ["sensor.leg_a", "sensor.leg_b"])

        # Coordinator build_fit_config passes explicit virtual:sum_of_phases (not "auto")
        entry = types.SimpleNamespace(entry_id="vtot_lock_1", data={}, options=dict(created["options"]))
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())
        cfg = coord.build_fit_config()
        self.assertEqual(cfg.total_sensor, "virtual:sum_of_phases")
        self.assertEqual(cfg.phase_sensors, "sensor.leg_a,sensor.leg_b")

        # 2. ws_save_topology with blank/"auto" total + explicit phases also locks virtual:sum_of_phases
        handlers: dict[str, Any] = {}
        ws_stub = types.ModuleType("homeassistant.components.websocket_api")
        ws_stub.websocket_command = lambda _schema: (lambda fn: fn)
        ws_stub.require_admin = lambda fn: fn
        ws_stub.async_response = lambda fn: fn
        ws_stub.async_register_command = lambda _h, fn: handlers.__setitem__(fn.__name__, fn)
        prev_ws = sys.modules.get("homeassistant.components.websocket_api")
        sys.modules["homeassistant.components.websocket_api"] = ws_stub

        class _FakeConn:
            def send_result(self, _id: int, _payload: dict[str, Any]) -> None:
                pass
            def send_error(self, _id: int, code: str, msg: str) -> None:
                raise AssertionError(f"Unexpected WS error {code}: {msg}")

        try:
            hass.config_entries = types.SimpleNamespace(async_entries=lambda _d: [entry])
            hass.data[DOMAIN] = {entry.entry_id: coord}
            coord.create_background_task = lambda coro, _name="": coro.close()  # type: ignore[method-assign]
            ws_mod.async_register_websocket_commands(hass)
            entry.options[CONF_TOTAL_SENSOR] = "sensor.old_tot"
            asyncio.run(handlers["ws_save_topology"](hass, _FakeConn(), {
                "id": 1,
                "total_sensor": "",
                "phase_sensors": ["sensor.leg_a", "sensor.leg_b"],
                "circuit_sensors": {},
                "domains": ["light"],
            }))
            self.assertEqual(entry.options[CONF_TOTAL_SENSOR], "virtual:sum_of_phases")
            # Clearing BOTH total and phases still returns to true "auto"
            asyncio.run(handlers["ws_save_topology"](hass, _FakeConn(), {
                "id": 2,
                "total_sensor": "",
                "phase_sensors": [],
                "circuit_sensors": {},
                "domains": ["light"],
            }))
            self.assertEqual(entry.options[CONF_TOTAL_SENSOR], "auto")
        finally:
            if prev_ws is None:
                sys.modules.pop("homeassistant.components.websocket_api", None)
            else:
                sys.modules["homeassistant.components.websocket_api"] = prev_ws

    def test_dark_load_optional_start_triggers_disambiguate_without_requiring_trigger(self) -> None:
        """Optional start triggers softly disambiguate colliding dark loads without ever blocking manual starts."""
        import custom_components.wattology.websocket_api as ws_mod
        from custom_components.wattology.const import CONF_DARK_LOADS, DOMAIN
        from custom_components.wattology.coordinator import WattologyCoordinator
        from custom_components.wattology.core.dark_loads import (
            detect_recent_dark_triggers,
            find_dark_load_collisions,
            match_dark_loads_live,
            normalize_dark_loads_list,
        )

        # Two colliding ~1,400-1,480 W appliances on Phase A: Coffee Machine has an optional relay trigger; Kettle has none
        raw_dls = [
            {
                "name": "Coffee Machine",
                "area": "Kitchen",
                "watts_total": 1400.0,
                "phases": ["sensor.pa"],
                "start_triggers": ["light.coffee_relay"],
            },
            {
                "name": "Kettle",
                "area": "Kitchen",
                "watts_total": 1480.0,
                "phases": ["sensor.pa"],
            },
            {
                "name": "Office AC",
                "area": "Office",
                "watts_total": 1200.0,
                "phases": ["sensor.pb"],
                "start_triggers": ["script.send_ac_command"],
            },
            {
                "name": "Space Heater",
                "area": "Office",
                "watts_total": 1240.0,
                "phases": ["sensor.pb"],
            },
        ]
        dls = normalize_dark_loads_list(raw_dls)
        self.assertEqual(dls[0]["start_triggers"], ["light.coffee_relay"])
        self.assertEqual(dls[1]["start_triggers"], [])

        # Collision note acknowledges partial disambiguation by start trigger
        colls = find_dark_load_collisions(dls)
        self.assertEqual(len(colls), 2)
        self.assertTrue(all(c.get("disambiguated_by_trigger") for c in colls))

        # 1. Manual start (NO trigger fired): Coffee Machine STILL activates when residual matches ~1,390 W!
        m_manual = match_dark_loads_live([dls[0]], {"sensor.pa": 1390.0, "sensor.pb": 0.0}, 1390.0)
        self.assertIn("coffee_machine", m_manual)

        # 2. Collision at 1,460 W on Phase A:
        #    - Without trigger: Kettle (1,480 W) wins on pure L1 closeness (20 W vs 60 W)
        m_no_trig = match_dark_loads_live(dls, {"sensor.pa": 1460.0, "sensor.pb": 0.0}, 1460.0)
        self.assertEqual(set(m_no_trig.keys()), {"kettle"})
        #    - With Coffee Machine trigger recently fired: Coffee Machine wins cleanly!
        m_with_trig = match_dark_loads_live(
            dls, {"sensor.pa": 1460.0, "sensor.pb": 0.0}, 1460.0, triggered_ids={"coffee_machine"}
        )
        self.assertEqual(set(m_with_trig.keys()), {"coffee_machine"})

        # 3. Strict conservation: firing a trigger with no residual NEVER invents phantom watts!
        m_empty = match_dark_loads_live(
            dls, {"sensor.pa": 50.0, "sensor.pb": 0.0}, 50.0, triggered_ids={"coffee_machine"}
        )
        self.assertEqual(m_empty, {})

        # 4. Script `last_triggered` timestamp detection within 180 s window
        now_dt = dt.datetime(2026, 6, 1, 8, 30, 0, tzinfo=dt.timezone.utc)
        now_ts = now_dt.timestamp()
        recent_iso = (now_dt - dt.timedelta(seconds=45)).isoformat()
        stale_iso = (now_dt - dt.timedelta(seconds=600)).isoformat()
        recent_map = detect_recent_dark_triggers(
            dls,
            {
                "script.send_ac_command": {
                    "entity_id": "script.send_ac_command",
                    "state": "off",
                    "attributes": {"last_triggered": recent_iso},
                }
            },
            now_ts=now_ts,
        )
        self.assertIn("office_ac", recent_map)
        stale_map = detect_recent_dark_triggers(
            dls,
            {
                "script.send_ac_command": {
                    "entity_id": "script.send_ac_command",
                    "state": "off",
                    "attributes": {"last_triggered": stale_iso},
                }
            },
            now_ts=now_ts,
        )
        self.assertNotIn("office_ac", stale_map)

        # 5. End-to-end Coordinator: 300ms relay flash (`off -> on`, then back to `off`) disambiguates
        #    Coffee Machine vs Kettle at 1,460 W; `reject_dark_load` clears the trigger boost immediately!
        hass = _FakeHass([
            {"entity_id": "sensor.tot", "state": "1660", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.pa", "state": "1560", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "sensor.pb", "state": "100", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "light.coffee_relay", "state": "off", "attributes": {"friendly_name": "Coffee Relay"}},
            {"entity_id": "script.send_ac_command", "state": "off", "attributes": {"friendly_name": "Send AC Command"}},
        ])
        entry = types.SimpleNamespace(
            entry_id="trig_1", data={}, options={CONF_DARK_LOADS: dls}, async_on_unload=lambda _cb: None
        )
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())
        coord.model = {
            "total_sensor": "sensor.tot",
            "phase_sensors": ["sensor.pa", "sensor.pb"],
            "baseline_total": 200.0,
            "baseline_by_phase": {"sensor.pa": 100.0, "sensor.pb": 100.0},
            "features": [],
            "metered_consumers": [],
        }
        hass.data[DOMAIN] = {entry.entry_id: coord}

        # Tracked entity IDs include configured start_triggers automatically
        tracked = coord.get_tracked_entity_ids()
        self.assertIn("light.coffee_relay", tracked)
        self.assertIn("script.send_ac_command", tracked)

        # Settings payload exposes trigger_entities
        payload = ws_mod.build_settings_payload(hass)
        trig_eids = {t["entity_id"] for t in payload["trigger_entities"]}
        self.assertIn("light.coffee_relay", trig_eids)
        self.assertIn("script.send_ac_command", trig_eids)

        # Simulate 300ms relay flash event (`off -> on`), followed by relay already back to `off` 40s later
        flash_ev = types.SimpleNamespace(data={
            "entity_id": "light.coffee_relay",
            "old_state": {"state": "off", "attributes": {}},
            "new_state": {"state": "on", "attributes": {}},
        })
        coord._record_dark_trigger_event(flash_ev, now_ts=now_ts - 40.0)
        live = coord.compute_live_rooms(force=True, now_ts=now_ts)
        self.assertIn("coffee_machine", live["active_dark_loads"])
        self.assertNotIn("kettle", live["active_dark_loads"])

        # Rejecting Coffee Machine clears its trigger boost so Kettle/unidentified takes over cleanly
        coord.reject_dark_load("coffee_machine", now_ts=now_ts + 5.0)
        self.assertNotIn("coffee_machine", coord._dark_trigger_fired_ts)

    def test_per_consumer_cumulative_kwh_integration_persist_and_reset(self) -> None:
        """Top Consumers tracks per-consumer cumulative kWh in memory, persists in model._consumer_energy,
        keeps top_consumers_by_kwh unrecorded, and resets cleanly with async_reset_cumulative_energy()."""
        from custom_components.wattology import sensor as sensor_mod
        from custom_components.wattology.const import DOMAIN
        from custom_components.wattology.coordinator import WattologyCoordinator

        self.assertIn("top_consumers_by_kwh", sensor_mod.AggregatePowerSensor._unrecorded_attributes)

        states = [
            {"entity_id": "sensor.tot", "state": "1200", "attributes": {"device_class": "power", "unit_of_measurement": "W"}},
            {"entity_id": "light.kitchen_main", "state": "on", "attributes": {"friendly_name": "Kitchen Main"}},
            {"entity_id": "light.living_lamp", "state": "on", "attributes": {"friendly_name": "Living Lamp"}},
        ]
        hass = _FakeHass(states)
        entry = types.SimpleNamespace(entry_id="ckwh_1", data={}, options={}, async_on_unload=lambda _cb: None)
        coord = WattologyCoordinator(hass, entry, store=_FakeStore())
        coord.model = {
            "total_sensor": "sensor.tot",
            "phase_sensors": [],
            "baseline_total": 200.0,
            "baseline_by_phase": {},
            "features": [
                {"name": "light.kitchen_main", "members": ["light.kitchen_main"], "area": "Kitchen", "watts_total": 800.0, "watts_by_phase": {}},
                {"name": "light.living_lamp", "members": ["light.living_lamp"], "area": "Living", "watts_total": 200.0, "watts_by_phase": {}},
            ],
            "metered_consumers": [],
        }
        hass.data[DOMAIN] = {entry.entry_id: coord}

        # t=1000: seed initial watts (0 kWh yet)
        live0 = coord.compute_live_rooms(force=True, now_ts=1000.0)
        by_name0 = {c["name"]: c for c in live0["active_consumers"]}
        self.assertEqual(by_name0["Kitchen Main"]["kwh"], 0.0)

        # t=4600 (+1h): Kitchen Main drew 800 W -> 0.80 kWh; Living Lamp drew 200 W -> 0.20 kWh
        # Now turn Kitchen Main OFF at t=4600 so it's idle, while Living Lamp stays ON
        states[1]["state"] = "off"
        live1 = coord.compute_live_rooms(force=True, now_ts=4600.0)
        by_name1 = {c["name"]: c for c in live1["active_consumers"]}
        self.assertNotIn("Kitchen Main", by_name1)
        self.assertAlmostEqual(by_name1["Living Lamp"]["kwh"], 0.20, delta=0.01)

        # top_consumers_by_kwh still ranks idle Kitchen Main #1 (0.80 kWh, 0 W now)!
        kwh_list = live1["top_consumers_by_kwh"]
        self.assertEqual(kwh_list[0]["name"], "Kitchen Main")
        self.assertAlmostEqual(kwh_list[0]["kwh"], 0.80, delta=0.01)
        self.assertEqual(kwh_list[0]["watts"], 0.0)
        self.assertEqual(kwh_list[1]["name"], "Living Lamp")
        self.assertAlmostEqual(kwh_list[1]["kwh"], 0.20, delta=0.01)

        # AggregatePowerSensor exposes top_consumers_by_kwh
        agg = sensor_mod.AggregatePowerSensor(coord, entry.entry_id, "estimated_total_w", "Estimated Total Power", "estimated_total_power")
        self.assertEqual(agg.extra_state_attributes["top_consumers_by_kwh"][0]["name"], "Kitchen Main")

        # Export + reload preserves accumulated kWh across restarts
        exported = coord._export_consumer_energy()
        coord2 = WattologyCoordinator(hass, entry, store=_FakeStore())
        coord2._load_consumer_energy(exported)
        self.assertAlmostEqual(coord2._consumer_energy["ent:light.kitchen_main"]["kwh"], 0.80, delta=0.01)

        # Reset Totals clears per-consumer kWh cleanly
        coord.async_reset_cumulative_energy()
        self.assertEqual(coord._consumer_energy, {})
        live_after = coord.compute_live_rooms(force=True, now_ts=4610.0)
        self.assertEqual(live_after["top_consumers_by_kwh"][0]["kwh"], 0.0)


if __name__ == "__main__":
    unittest.main()

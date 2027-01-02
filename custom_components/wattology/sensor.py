"""Native Home Assistant SensorEntity platform for Wattology.

Provides real-time live Wattage sensors (`SensorDeviceClass.POWER`,
`SensorStateClass.MEASUREMENT`) AND native cumulative Energy sensors
(`SensorDeviceClass.ENERGY`, `SensorStateClass.TOTAL_INCREASING`, kWh,
trapezoidal integration with state restore across restarts) for every
discovered room plus House Baseline, Estimated Total, Unaccounted Power,
and a diagnostic Status sensor—with zero external helpers required.
"""

from __future__ import annotations

import datetime as dt
import time
from typing import Any

from homeassistant.components.sensor import (
    RestoreSensor,
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory, UnitOfEnergy, UnitOfPower
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import CONF_DARK_LOADS, DOMAIN, INTEGRATION_VERSION
from .coordinator import WattologyCoordinator
from .core.dark_loads import normalize_dark_loads_list
from .core.model import slugify_area

# Recorder write deadbands: suppress sub-watt / small meter jitter between ticks
# while preserving immediate 0 <-> non-zero transitions and a 5-minute heartbeat
# for accurate long-term statistics.
LIVE_POWER_DEADBAND_W = 2.0
RESIDUAL_POWER_DEADBAND_W = 5.0
LIVE_HEARTBEAT_S = 300.0
ENERGY_PRECISION_DECIMALS = 2  # 0.01 kWh = 10 Wh step


def _device_info(entry_id: str) -> DeviceInfo:
    return DeviceInfo(
        identifiers={(DOMAIN, entry_id)},
        name="Wattology",
        manufacturer="Wattology",
        model="Passive NNLS Disaggregator",
    )


def short_channel_label(entity_id: str, index: int, is_per_circuit: bool) -> str:
    """Return a short human label for an AC phase or monitored circuit sensor."""
    low = str(entity_id or "").lower()
    if not is_per_circuit:
        for suffix, label in (
            ("_a", "Phase A"),
            ("_b", "Phase B"),
            ("_c", "Phase C"),
            ("_l1", "Phase L1"),
            ("_l2", "Phase L2"),
            ("_l3", "Phase L3"),
        ):
            if low.endswith(suffix):
                return label
        return f"Phase {index + 1}"
    stem = str(entity_id or "").split(".", 1)[-1]
    for suf in ("_power", "_watts", "_watt"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break
    return stem.replace("_", " ").title()


def channel_residual_unique_id(entry_id: str, channel_entity_id: str) -> str:
    """Return the deterministic unique_id for a phase/circuit residual power sensor."""
    obj = str(channel_entity_id or "").split(".", 1)[-1]
    return f"{entry_id}_channel_{slugify_area(obj)}_residual_power"


def _discover_residual_channels(model: dict[str, Any] | None) -> list[tuple[str, str]]:
    """Return `[(channel_entity_id, short_label), ...]` for multi-channel phase/circuit models."""
    if not model:
        return []
    topo = model.get("meter_topology") or {}
    is_per_circuit = str(topo.get("topology") or "") in ("per-circuit", "hybrid")
    channels = [
        str(p) for p in (model.get("phase_sensors") or []) if p and not str(p).startswith("virtual:")
    ]
    if len(channels) < 2:
        return []
    return [(ps, short_channel_label(ps, idx, is_per_circuit)) for idx, ps in enumerate(channels)]


def _discover_model_areas(
    model: dict[str, Any] | None,
    overrides: dict[str, Any] | None = None,
    dark_loads: list[dict[str, Any]] | None = None,
) -> list[str]:
    areas: set[str] = set()
    if model:
        for f in model.get("features") or []:
            if float(f.get("watts_total") or 0.0) >= 1.0:
                areas.add(str(f.get("area") or "Unassigned"))
        for mc in model.get("metered_consumers") or []:
            if float(mc.get("max_w") or 0.0) >= 1.0:
                areas.add(str(mc.get("area") or "Unassigned"))
        for area in (model.get("circuit_areas") or {}).values():
            if area:
                areas.add(str(area))
        member_areas = model.get("member_areas") or {}
        for k, v in (overrides or {}).items():
            try:
                if v is not None and float(v) >= 1.0 and k in member_areas:
                    areas.add(str(member_areas[k] or "Unassigned"))
            except (TypeError, ValueError):
                pass
    for dl in normalize_dark_loads_list(dark_loads):
        area = str(dl.get("area") or "").strip()
        if area:
            areas.add(area)
    return sorted(areas)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Wattology power & cumulative energy sensors and dynamically add rooms as learned."""
    coordinator: WattologyCoordinator = hass.data[DOMAIN][entry.entry_id]

    known_areas: set[str] = set()
    known_channels: set[str] = set()
    initial_entities: list[SensorEntity] = [
        WattologyStatusSensor(coordinator, entry.entry_id),
        AggregatePowerSensor(coordinator, entry.entry_id, "baseline_w", "House Baseline Power", "house_baseline_power"),
        AggregatePowerSensor(coordinator, entry.entry_id, "estimated_total_w", "Estimated Total Power", "estimated_total_power"),
        AggregatePowerSensor(coordinator, entry.entry_id, "unaccounted_w", "Unexplained Power", "unaccounted_power"),
        CumulativeEnergySensor(coordinator, entry.entry_id, area=None),
    ]

    overrides = (entry.options or {}).get("device_overrides") if getattr(entry, "options", None) else None
    dark_loads = (entry.options or {}).get(CONF_DARK_LOADS) if getattr(entry, "options", None) else None
    for area in _discover_model_areas(coordinator.model, overrides, dark_loads):
        known_areas.add(area)
        initial_entities.append(RoomEstimatedPowerSensor(coordinator, entry.entry_id, area))
        initial_entities.append(CumulativeEnergySensor(coordinator, entry.entry_id, area=area))
    for ch_eid, ch_lbl in _discover_residual_channels(coordinator.model):
        known_channels.add(ch_eid)
        initial_entities.append(ChannelResidualPowerSensor(coordinator, entry.entry_id, ch_eid, ch_lbl))

    async_add_entities(initial_entities)

    @callback
    def _on_coordinator_update() -> None:
        new_entities: list[SensorEntity] = []
        cur_ov = (entry.options or {}).get("device_overrides") if getattr(entry, "options", None) else None
        cur_dl = (entry.options or {}).get(CONF_DARK_LOADS) if getattr(entry, "options", None) else None
        for area in _discover_model_areas(coordinator.model, cur_ov, cur_dl):
            if area not in known_areas:
                known_areas.add(area)
                new_entities.append(RoomEstimatedPowerSensor(coordinator, entry.entry_id, area))
                new_entities.append(CumulativeEnergySensor(coordinator, entry.entry_id, area=area))
        for ch_eid, ch_lbl in _discover_residual_channels(coordinator.model):
            if ch_eid not in known_channels:
                known_channels.add(ch_eid)
                new_entities.append(ChannelResidualPowerSensor(coordinator, entry.entry_id, ch_eid, ch_lbl))
        if new_entities:
            async_add_entities(new_entities)

    entry.async_on_unload(coordinator.async_add_listener(_on_coordinator_update))


class _LivePowerSensorBase(CoordinatorEntity[WattologyCoordinator], SensorEntity):
    """Base class for live Wattage sensors driven by the coordinator's single live cache."""

    _attr_device_class = SensorDeviceClass.POWER
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_native_unit_of_measurement = UnitOfPower.WATT
    _attr_suggested_display_precision = 0
    _write_deadband_w: float = LIVE_POWER_DEADBAND_W

    def __init__(self, coordinator: WattologyCoordinator, entry_id: str) -> None:
        super().__init__(coordinator)
        self._entry_id = entry_id
        self._attr_device_info = _device_info(entry_id)
        self._unsub_live: Any = None
        self._last_written_value: float | None = None
        self._last_written_extra: Any = None
        self._last_written_ts: float = 0.0

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self._unsub_live = self.coordinator.async_add_live_listener(self._on_live_update)

    async def async_will_remove_from_hass(self) -> None:
        if self._unsub_live is not None:
            self._unsub_live()
            self._unsub_live = None
        await super().async_will_remove_from_hass()

    def _extra_live_key(self) -> Any:
        return None

    def _should_write_live(self, val: float | None, extra: Any, now_mono: float) -> bool:
        if self._last_written_ts <= 0.0:
            return True
        if extra != self._last_written_extra:
            return True
        if val is None or self._last_written_value is None:
            return val != self._last_written_value
        diff = abs(float(val) - float(self._last_written_value))
        if diff < 0.5:
            return False
        if (abs(float(val)) < 1.0) != (abs(float(self._last_written_value)) < 1.0):
            return True
        if diff >= self._write_deadband_w:
            return True
        return (now_mono - self._last_written_ts) >= LIVE_HEARTBEAT_S

    @callback
    def _handle_coordinator_update(self) -> None:
        self._last_written_value = self.native_value
        self._last_written_extra = self._extra_live_key()
        self._last_written_ts = time.monotonic()
        self.async_write_ha_state()

    @callback
    def _on_live_update(self, _live: dict[str, Any] | None) -> None:
        val = self.native_value
        extra = self._extra_live_key()
        now = time.monotonic()
        if not self._should_write_live(val, extra, now):
            return
        self._last_written_value = val
        self._last_written_extra = extra
        self._last_written_ts = now
        self.async_write_ha_state()


class RoomEstimatedPowerSensor(_LivePowerSensorBase):
    """Live estimated power (W) for a single Home Assistant area/room."""

    _attr_translation_key = "room_power"
    _unrecorded_attributes = frozenset({"learned_devices", "wattology_role", "area_slug"})

    def __init__(self, coordinator: WattologyCoordinator, entry_id: str, area: str) -> None:
        super().__init__(coordinator, entry_id)
        self._area = area
        slug = slugify_area(area)
        self._attr_unique_id = f"{entry_id}_room_{slug}_estimated_power"
        self._attr_name = f"{area} Estimated Power"

    @property
    def native_value(self) -> int | None:
        live = self.coordinator.compute_live_rooms()
        if not live:
            return None
        return round(float(live["rooms"].get(self._area, 0.0)))

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        model = self.coordinator.model or {}
        devices = [
            {
                "name": f.get("name"),
                "watts_total": f.get("watts_total"),
                "model_type": f.get("model_type", "binary"),
                "phases": f.get("dominant_phases", []),
            }
            for f in (model.get("features") or [])
            if str(f.get("area") or "Unassigned") == self._area and float(f.get("watts_total") or 0.0) >= 1.0
        ]
        return {
            "wattology_role": "room_power",
            "area": self._area,
            "area_slug": slugify_area(self._area),
            "learned_devices": devices,
        }


class ChannelResidualPowerSensor(_LivePowerSensorBase):
    """Live unexplained residual power (W) for a single AC phase or monitored circuit."""

    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_translation_key = "channel_residual"
    _write_deadband_w = RESIDUAL_POWER_DEADBAND_W
    _unrecorded_attributes = frozenset(
        {"pre_dark_residual_w", "wattology_role", "channel_entity_id", "channel_label"}
    )

    def __init__(
        self,
        coordinator: WattologyCoordinator,
        entry_id: str,
        channel_entity_id: str,
        channel_label: str,
    ) -> None:
        super().__init__(coordinator, entry_id)
        self._channel_entity_id = channel_entity_id
        self._channel_label = channel_label
        self._attr_unique_id = channel_residual_unique_id(entry_id, channel_entity_id)
        self._attr_name = f"{channel_label} Residual Power"

    @property
    def native_value(self) -> int | None:
        live = self.coordinator.compute_live_rooms()
        if not live:
            return None
        val = (live.get("channel_residuals") or {}).get(self._channel_entity_id)
        return round(float(val)) if val is not None else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        live = self.coordinator.compute_live_rooms() or {}
        attrs: dict[str, Any] = {
            "wattology_role": "channel_residual",
            "channel_entity_id": self._channel_entity_id,
            "channel_label": self._channel_label,
        }
        pre_dark = (live.get("residual_by_phase") or {}).get(self._channel_entity_id)
        if pre_dark is not None:
            attrs["pre_dark_residual_w"] = round(float(pre_dark))
        return attrs


class AggregatePowerSensor(_LivePowerSensorBase):
    """Live aggregate sensor for House Baseline, Estimated Total, or Unaccounted Power."""

    _unrecorded_attributes = frozenset(
        {"top_consumers", "top_consumers_by_kwh", "hypothesized_dark_loads", "wattology_role"}
    )

    def __init__(
        self,
        coordinator: WattologyCoordinator,
        entry_id: str,
        field_key: str,
        name: str,
        uid_suffix: str,
    ) -> None:
        super().__init__(coordinator, entry_id)
        self._field_key = field_key
        self._uid_suffix = uid_suffix
        self._attr_unique_id = f"{entry_id}_{uid_suffix}"
        self._attr_translation_key = uid_suffix
        self._attr_name = name
        if uid_suffix == "unaccounted_power":
            self._write_deadband_w = RESIDUAL_POWER_DEADBAND_W

    @property
    def native_value(self) -> int | None:
        live = self.coordinator.compute_live_rooms()
        if not live:
            return None
        val = live.get(self._field_key)
        return round(float(val)) if val is not None else None

    def _extra_live_key(self) -> Any:
        if self._uid_suffix != "estimated_total_power":
            return None
        live = self.coordinator.compute_live_rooms()
        if not live:
            return None
        top = tuple(
            (
                str(c.get("name") or ""),
                round(float(c.get("watts") or 0.0) / 2.0),
                round(float(c.get("kwh") or 0.0), 2),
                str(c.get("kind") or ""),
            )
            for c in (live.get("active_consumers") or [])
            if float(c.get("watts") or 0.0) >= 5.0
        )[:12]
        top_kwh = tuple(
            (
                str(c.get("name") or ""),
                round(float(c.get("kwh") or 0.0), 2),
                round(float(c.get("watts") or 0.0) / 2.0),
            )
            for c in (live.get("top_consumers_by_kwh") or [])
        )[:12]
        hyps = tuple(
            (str(h.get("sig") or ""), bool(h.get("active_now")), round(float(h.get("watts_total") or 0.0) / 25.0))
            for h in (live.get("hypothesized_dark_loads") or [])
        )
        return (top, top_kwh, hyps)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        attrs: dict[str, Any] = {"wattology_role": self._uid_suffix}
        if self._uid_suffix == "estimated_total_power":
            live = self.coordinator.compute_live_rooms()
            if live:
                attrs["top_consumers"] = [
                    c for c in (live.get("active_consumers") or []) if float(c.get("watts") or 0.0) >= 5.0
                ][:12]
                attrs["top_consumers_by_kwh"] = list(live.get("top_consumers_by_kwh") or [])[:12]
                attrs["hypothesized_dark_loads"] = list(live.get("hypothesized_dark_loads") or [])
        return attrs


class CumulativeEnergySensor(CoordinatorEntity[WattologyCoordinator], RestoreSensor):
    """Native trapezoidal-integrated cumulative Energy (kWh) sensor for a room or House Baseline.

    Persists across Home Assistant restarts via `RestoreSensor` and resets cleanly to
    0.0 kWh when the Wattology `Reset Cumulative Energy` button is pressed—no external
    Riemann-sum or utility_meter helpers required.
    """

    _attr_device_class = SensorDeviceClass.ENERGY
    _attr_state_class = SensorStateClass.TOTAL_INCREASING
    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_suggested_display_precision = ENERGY_PRECISION_DECIMALS
    _unrecorded_attributes = frozenset({"wattology_role", "area_slug"})

    def __init__(
        self,
        coordinator: WattologyCoordinator,
        entry_id: str,
        *,
        area: str | None,
    ) -> None:
        super().__init__(coordinator)
        self._entry_id = entry_id
        self._area = area
        self._attr_device_info = _device_info(entry_id)
        if area is None:
            self._attr_unique_id = f"{entry_id}_house_baseline_energy"
            self._attr_translation_key = "house_baseline_energy"
            self._attr_name = "House Baseline Energy"
        else:
            slug = slugify_area(area)
            self._attr_unique_id = f"{entry_id}_room_{slug}_estimated_energy"
            self._attr_translation_key = "room_energy"
            self._attr_name = f"{area} Estimated Energy"

        self._energy_kwh: float = 0.0
        self._last_power_w: float | None = None
        self._last_ts: float | None = None
        self._last_reset: dt.datetime | None = None
        self._last_written_key: tuple[float, dt.datetime | None] | None = None
        self._unsub_live: Any = None
        self._unsub_reset: Any = None

    def _extract_power_w(self, live: dict[str, Any] | None) -> float | None:
        if not live:
            return None
        if self._area is None:
            val = live.get("baseline_w")
            return max(0.0, float(val)) if val is not None else None
        return max(0.0, float((live.get("rooms") or {}).get(self._area, 0.0)))

    def integrate_sample(self, power_w: float | None, now_monotonic: float | None = None) -> float:
        """Integrate a live power sample (W) using left-Riemann sum into kWh.

        Left-Riemann matches piecewise-constant (step-function) smart loads so turning
        a high-power load ON after an idle period never charges phantom energy for the
        preceding idle interval.
        """
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        if power_w is None:
            self._last_power_w = None
            self._last_ts = None
            return round(self._energy_kwh, ENERGY_PRECISION_DECIMALS)
        w = max(0.0, float(power_w))
        if self._last_ts is not None and self._last_power_w is not None:
            dt_s = now - self._last_ts
            # Guard against huge jumps or clock glitches (ignore steps > 1h)
            if 0.0 < dt_s <= 3600.0:
                self._energy_kwh += self._last_power_w * dt_s / 3_600_000.0
        self._last_power_w = w
        self._last_ts = now
        return round(self._energy_kwh, ENERGY_PRECISION_DECIMALS)

    @callback
    def reset_energy(self) -> None:
        """Reset accumulated kWh back to 0.0."""
        self._energy_kwh = 0.0
        self._last_ts = time.monotonic()
        self._last_reset = dt.datetime.now(dt.timezone.utc)
        self._last_written_key = (self.native_value, self._last_reset)
        if self.hass is not None:
            self.async_write_ha_state()

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        last_data = await self.async_get_last_sensor_data()
        if last_data is not None and last_data.native_value is not None:
            try:
                self._energy_kwh = max(0.0, float(last_data.native_value))
            except (TypeError, ValueError):
                pass
        # Seed initial power sample so integration begins immediately
        self.integrate_sample(self._extract_power_w(self.coordinator.compute_live_rooms()))
        self._unsub_live = self.coordinator.async_add_live_listener(self._on_live_update)
        self._unsub_reset = self.coordinator.async_add_energy_reset_listener(self.reset_energy)

    async def async_will_remove_from_hass(self) -> None:
        if self._unsub_live is not None:
            self._unsub_live()
            self._unsub_live = None
        if self._unsub_reset is not None:
            self._unsub_reset()
            self._unsub_reset = None
        await super().async_will_remove_from_hass()

    @callback
    def _handle_coordinator_update(self) -> None:
        self.integrate_sample(self._extract_power_w(self.coordinator.compute_live_rooms()))
        self._last_written_key = (self.native_value, self._last_reset)
        self.async_write_ha_state()

    @callback
    def _on_live_update(self, live: dict[str, Any] | None) -> None:
        self.integrate_sample(self._extract_power_w(live))
        key = (self.native_value, self._last_reset)
        if key == self._last_written_key:
            return
        self._last_written_key = key
        self.async_write_ha_state()

    @property
    def native_value(self) -> float:
        return round(self._energy_kwh, ENERGY_PRECISION_DECIMALS)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        attrs: dict[str, Any] = {
            "wattology_role": "baseline_energy" if self._area is None else "room_energy",
        }
        if self._area is not None:
            attrs["area"] = self._area
            attrs["area_slug"] = slugify_area(self._area)
        if self._last_reset is not None:
            attrs["wattology_last_reset"] = self._last_reset.isoformat()
        return attrs


class WattologyStatusSensor(CoordinatorEntity[WattologyCoordinator], SensorEntity):
    """Diagnostic status sensor reporting detected meter topology, fit quality, and cold-start state."""

    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_translation_key = "status"
    _unrecorded_attributes = frozenset(
        {"audit_ai_report", "audit_top_findings", "wattology_role", "kwh_rate", "currency_symbol"}
    )

    def __init__(self, coordinator: WattologyCoordinator, entry_id: str) -> None:
        super().__init__(coordinator)
        self._attr_unique_id = f"{entry_id}_status"
        self._attr_name = "Wattology Status"
        self._attr_device_info = _device_info(entry_id)

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        if self.hass is not None and not getattr(self.hass, "is_running", True):
            from homeassistant.const import EVENT_HOMEASSISTANT_STARTED

            @callback
            def _on_started(_event: object) -> None:
                self.async_write_ha_state()

            self.async_on_remove(
                self.hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STARTED, _on_started)
            )

    @property
    def native_value(self) -> str:
        return self.coordinator.status

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        model = self.coordinator.model or {}
        topo = model.get("meter_topology") or {}
        fit = model.get("fit") or {}
        tot_m = (fit.get("total_metrics_sum_of_phases") or {}).get("test") or {}
        attrs: dict[str, Any] = {
            "wattology_role": "status",
            "version": INTEGRATION_VERSION,
            "last_error": self.coordinator.last_error,
            "topology": topo.get("topology"),
            "topology_description": topo.get("description"),
            "total_sensor": model.get("total_sensor"),
            "dependent_channels": len(model.get("phase_sensors") or []) or (1 if model.get("total_sensor") else 0),
            "active_features": sum(
                1 for f in (model.get("features") or []) if float(f.get("watts_total") or 0.0) >= 1.0
            ),
            "updated_at": model.get("updated_at"),
            "test_r2": tot_m.get("r2"),
            "test_mae_w": tot_m.get("mae_w"),
        }
        attrs["audit_running"] = bool(self.coordinator.audit_running)
        attrs["audit_updated_at"] = self.coordinator.audit_updated_at
        attrs["ai_task_available"] = self.coordinator.get_ai_task_entity_id() is not None
        # Expose current electricity tariff + currency symbol for live cost/hr in Whole House hero card
        try:
            from .config_flow import _current_assumed_rate
            from .core.audit import _CURRENCY_SYMBOLS

            entry = getattr(self.coordinator, "entry", None)
            opts = dict(getattr(entry, "options", None) or {}) if entry is not None else {}
            rate_val = _current_assumed_rate(self.hass, self.coordinator, opts)
            if rate_val and rate_val > 0:
                attrs["kwh_rate"] = round(float(rate_val), 4)
            cur_code = str(getattr(getattr(self.hass, "config", None), "currency", "USD") or "USD").upper()
            attrs["currency_symbol"] = _CURRENCY_SYMBOLS.get(cur_code, f"{cur_code} ")
        except Exception:
            pass
        if self.coordinator.last_audit:
            findings = self.coordinator.last_audit.get("findings") or []
            loc = self.coordinator.last_audit.get("location") or {}
            sym = str(loc.get("currency_symbol") or "$")
            attrs["audit_currency_symbol"] = sym
            attrs["audit_findings_count"] = len(findings)
            attrs["audit_monthly_kwh"] = (self.coordinator.last_audit.get("summary") or {}).get("total_kwh_month")
            attrs["audit_ai_report"] = str(self.coordinator.last_audit.get("ai_advice") or "").strip() or None
            attrs["audit_top_findings"] = [
                {
                    "summary": f.get("summary") or f.get("entity") or "Finding",
                    "area": f.get("area"),
                    "severity": f.get("severity"),
                    "potential_kwh_year": f.get("potential_kwh_year"),
                    "potential_savings_year": f.get("potential_savings_year"),
                }
                for f in findings[:5]
            ]
        return attrs

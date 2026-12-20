"""Native Home Assistant SensorEntity platform for Power Estimator.

Provides real-time live Wattage sensors (`SensorDeviceClass.POWER`,
`SensorStateClass.MEASUREMENT`) for every discovered room plus House Baseline,
Estimated Total, Unaccounted Power, and a diagnostic Status sensor—with zero
YAML or Jinja2 templates required.
"""

from __future__ import annotations

from typing import Any

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory, UnitOfPower
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.event import async_track_state_change_event
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import DOMAIN
from .coordinator import PowerEstimatorCoordinator
from .core.model import slugify_area


def _device_info(entry_id: str) -> DeviceInfo:
    return DeviceInfo(
        identifiers={(DOMAIN, entry_id)},
        name="Power Estimator",
        manufacturer="Power Estimator",
        model="Passive NNLS Disaggregator",
    )


def _discover_model_areas(model: dict[str, Any] | None) -> list[str]:
    if not model:
        return []
    areas: set[str] = set()
    for f in model.get("features") or []:
        if float(f.get("watts_total") or 0.0) >= 1.0:
            areas.add(str(f.get("area") or "Unassigned"))
    for mc in model.get("metered_consumers") or []:
        if float(mc.get("max_w") or 0.0) >= 1.0:
            areas.add(str(mc.get("area") or "Unassigned"))
    return sorted(areas)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Power Estimator sensors and dynamically add room sensors as they are learned."""
    coordinator: PowerEstimatorCoordinator = hass.data[DOMAIN][entry.entry_id]

    known_areas: set[str] = set()
    initial_entities: list[SensorEntity] = [
        PowerEstimatorStatusSensor(coordinator, entry.entry_id),
        AggregatePowerSensor(coordinator, entry.entry_id, "baseline_w", "House Baseline Power", "house_baseline_power"),
        AggregatePowerSensor(coordinator, entry.entry_id, "estimated_total_w", "Estimated Total Power", "estimated_total_power"),
        AggregatePowerSensor(coordinator, entry.entry_id, "unaccounted_w", "Unaccounted Power", "unaccounted_power"),
    ]

    for area in _discover_model_areas(coordinator.model):
        known_areas.add(area)
        initial_entities.append(RoomEstimatedPowerSensor(coordinator, entry.entry_id, area))

    async_add_entities(initial_entities)

    @callback
    def _on_coordinator_update() -> None:
        new_entities: list[SensorEntity] = []
        for area in _discover_model_areas(coordinator.model):
            if area not in known_areas:
                known_areas.add(area)
                new_entities.append(RoomEstimatedPowerSensor(coordinator, entry.entry_id, area))
        if new_entities:
            async_add_entities(new_entities)

    entry.async_on_unload(coordinator.async_add_listener(_on_coordinator_update))


class _LivePowerSensorBase(CoordinatorEntity[PowerEstimatorCoordinator], SensorEntity):
    """Base class for live Wattage sensors that recompute on tracked HA state changes."""

    _attr_device_class = SensorDeviceClass.POWER
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_native_unit_of_measurement = UnitOfPower.WATT
    _attr_suggested_display_precision = 0

    def __init__(self, coordinator: PowerEstimatorCoordinator, entry_id: str) -> None:
        super().__init__(coordinator)
        self._entry_id = entry_id
        self._attr_device_info = _device_info(entry_id)
        self._unsub_state_listener: Any = None
        self._tracked_ids: set[str] = set()

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self._refresh_state_subscription()

    async def async_will_remove_from_hass(self) -> None:
        if self._unsub_state_listener is not None:
            self._unsub_state_listener()
            self._unsub_state_listener = None
        await super().async_will_remove_from_hass()

    @callback
    def _handle_coordinator_update(self) -> None:
        self._refresh_state_subscription()
        self.async_write_ha_state()

    @callback
    def _refresh_state_subscription(self) -> None:
        new_ids = self.coordinator.get_tracked_entity_ids()
        if new_ids == self._tracked_ids and self._unsub_state_listener is not None:
            return
        if self._unsub_state_listener is not None:
            self._unsub_state_listener()
            self._unsub_state_listener = None
        self._tracked_ids = set(new_ids)
        if new_ids and self.hass is not None:
            self._unsub_state_listener = async_track_state_change_event(
                self.hass, sorted(new_ids), self._on_tracked_state_change
            )

    @callback
    def _on_tracked_state_change(self, _event: Any) -> None:
        self.async_write_ha_state()


class RoomEstimatedPowerSensor(_LivePowerSensorBase):
    """Live estimated power (W) for a single Home Assistant area/room."""

    def __init__(self, coordinator: PowerEstimatorCoordinator, entry_id: str, area: str) -> None:
        super().__init__(coordinator, entry_id)
        self._area = area
        slug = slugify_area(area)
        self._attr_unique_id = f"{entry_id}_room_{slug}_estimated_power"
        self._attr_name = f"{area} Estimated Power"

    @property
    def native_value(self) -> float | None:
        live = self.coordinator.compute_live_rooms()
        if not live:
            return None
        return round(float(live["rooms"].get(self._area, 0.0)), 1)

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
        return {"area": self._area, "learned_devices": devices}


class AggregatePowerSensor(_LivePowerSensorBase):
    """Live aggregate sensor for House Baseline, Estimated Total, or Unaccounted Power."""

    def __init__(
        self,
        coordinator: PowerEstimatorCoordinator,
        entry_id: str,
        field_key: str,
        name: str,
        uid_suffix: str,
    ) -> None:
        super().__init__(coordinator, entry_id)
        self._field_key = field_key
        self._attr_unique_id = f"{entry_id}_{uid_suffix}"
        self._attr_name = name

    @property
    def native_value(self) -> float | None:
        live = self.coordinator.compute_live_rooms()
        if not live:
            return None
        val = live.get(self._field_key)
        return round(float(val), 1) if val is not None else None


class PowerEstimatorStatusSensor(CoordinatorEntity[PowerEstimatorCoordinator], SensorEntity):
    """Diagnostic status sensor reporting detected meter topology, fit quality, and cold-start state."""

    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, coordinator: PowerEstimatorCoordinator, entry_id: str) -> None:
        super().__init__(coordinator)
        self._attr_unique_id = f"{entry_id}_status"
        self._attr_name = "Power Estimator Status"
        self._attr_device_info = _device_info(entry_id)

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
            "last_error": self.coordinator.last_error,
            "topology": topo.get("topology"),
            "topology_description": topo.get("description"),
            "total_sensor": model.get("total_sensor"),
            "dependent_channels": len(model.get("phase_sensors") or []) or (1 if model.get("total_sensor") else 0),
            "active_features": len(model.get("features") or []),
            "updated_at": model.get("updated_at"),
            "test_r2": tot_m.get("r2"),
            "test_mae_w": tot_m.get("mae_w"),
        }
        if self.coordinator.last_audit:
            attrs["audit_findings_count"] = len(self.coordinator.last_audit.get("findings") or [])
            attrs["audit_monthly_kwh"] = (self.coordinator.last_audit.get("summary") or {}).get("total_kwh_month")
        return attrs

"""Switch entity for Wattology dashboard UI state (expand/collapse AC Phases section)."""

from __future__ import annotations

from typing import Any

from homeassistant.components.switch import SwitchEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import DOMAIN
from .coordinator import WattologyCoordinator


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Wattology UI helper switches."""
    coordinator: WattologyCoordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities([ShowACPhasesSwitch(coordinator, entry.entry_id)])


class ShowACPhasesSwitch(SwitchEntity):
    """Toggle visibility of the expandable AC Phases / Circuits section on the Wattology dashboard."""

    _attr_entity_category = EntityCategory.CONFIG
    _attr_icon = "mdi:sine-wave"
    _attr_should_poll = False

    def __init__(self, coordinator: WattologyCoordinator, entry_id: str) -> None:
        self._coordinator = coordinator
        self._attr_unique_id = f"{entry_id}_show_ac_phases"
        self._attr_name = "Show AC Phases"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry_id)},
            name="Wattology",
            manufacturer="Wattology",
            model="Passive NNLS Disaggregator",
        )

    @property
    def is_on(self) -> bool:
        return bool(self._coordinator.show_ac_phases)

    async def async_turn_on(self, **kwargs: Any) -> None:
        self._coordinator.show_ac_phases = True
        self.async_write_ha_state()

    async def async_turn_off(self, **kwargs: Any) -> None:
        self._coordinator.show_ac_phases = False
        self.async_write_ha_state()

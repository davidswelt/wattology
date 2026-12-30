"""Switch entities for Wattology dashboard UI state (expand AC Phases & toggle residuals view)."""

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
    residuals_sw = ShowPhaseResidualsSwitch(coordinator, entry.entry_id)
    phases_sw = ShowACPhasesSwitch(coordinator, entry.entry_id, residuals_switch=residuals_sw)
    async_add_entities([phases_sw, residuals_sw])


class ShowACPhasesSwitch(SwitchEntity):
    """Toggle visibility of the expandable AC Phases / Circuits section on the Wattology dashboard."""

    _attr_entity_category = EntityCategory.CONFIG
    _attr_translation_key = "show_ac_phases"
    _attr_should_poll = False

    def __init__(
        self,
        coordinator: WattologyCoordinator,
        entry_id: str,
        *,
        residuals_switch: ShowPhaseResidualsSwitch | None = None,
    ) -> None:
        self._coordinator = coordinator
        self._residuals_switch = residuals_switch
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
        # Reset temporary Residuals mode whenever the AC Phases / Circuits section is hidden
        if getattr(self._coordinator, "show_phase_residuals", False):
            self._coordinator.show_phase_residuals = False
            if self._residuals_switch is not None and getattr(self._residuals_switch, "hass", None) is not None:
                self._residuals_switch.async_write_ha_state()


class ShowPhaseResidualsSwitch(SwitchEntity):
    """Temporarily toggle AC Phases / Circuits cards between Measured power and Unaccounted Residuals."""

    _attr_entity_category = EntityCategory.CONFIG
    _attr_translation_key = "show_phase_residuals"
    _attr_should_poll = False

    def __init__(self, coordinator: WattologyCoordinator, entry_id: str) -> None:
        self._coordinator = coordinator
        self._attr_unique_id = f"{entry_id}_show_phase_residuals"
        self._attr_name = "Show Phase Residuals"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry_id)},
            name="Wattology",
            manufacturer="Wattology",
            model="Passive NNLS Disaggregator",
        )

    @property
    def is_on(self) -> bool:
        return bool(getattr(self._coordinator, "show_phase_residuals", False))

    async def async_turn_on(self, **kwargs: Any) -> None:
        self._coordinator.show_phase_residuals = True
        self.async_write_ha_state()

    async def async_turn_off(self, **kwargs: Any) -> None:
        self._coordinator.show_phase_residuals = False
        self.async_write_ha_state()

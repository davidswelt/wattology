"""Button entities for manual Wattology model refit and energy audit."""

from __future__ import annotations

from homeassistant.components.button import ButtonEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import DOMAIN
from .coordinator import WattologyCoordinator


def _device_info(entry_id: str) -> DeviceInfo:
    return DeviceInfo(
        identifiers={(DOMAIN, entry_id)},
        name="Wattology",
        manufacturer="Wattology",
        model="Passive NNLS Disaggregator",
    )


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Wattology action buttons."""
    coordinator: WattologyCoordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities([
        RefitModelButton(coordinator, entry.entry_id),
        RunEnergyAuditButton(coordinator, entry.entry_id),
    ])


class RefitModelButton(ButtonEntity):
    """Trigger an immediate background refit of the NNLS power model."""

    _attr_entity_category = EntityCategory.CONFIG

    def __init__(self, coordinator: WattologyCoordinator, entry_id: str) -> None:
        self._coordinator = coordinator
        self._attr_unique_id = f"{entry_id}_refit_model"
        self._attr_name = "Refit Power Model Now"
        self._attr_device_info = _device_info(entry_id)

    async def async_press(self) -> None:
        await self._coordinator.async_request_refresh()


class RunEnergyAuditButton(ButtonEntity):
    """Trigger an immediate deterministic energy audit."""

    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, coordinator: WattologyCoordinator, entry_id: str) -> None:
        self._coordinator = coordinator
        self._attr_unique_id = f"{entry_id}_run_energy_audit"
        self._attr_name = "Run Energy Audit"
        self._attr_device_info = _device_info(entry_id)

    async def async_press(self) -> None:
        await self._coordinator.async_run_audit()

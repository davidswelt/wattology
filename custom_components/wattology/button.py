"""Button entities for Wattology: Refit Model, Run Audit, Reset Energy, and Sync Dashboard."""

from __future__ import annotations

from homeassistant.components.button import ButtonEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant, callback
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
        ResetEnergyTotalsButton(coordinator, entry.entry_id),
        SyncDashboardButton(hass, coordinator, entry.entry_id),
    ])


class RefitModelButton(ButtonEntity):
    """Trigger an immediate background estimation of the NNLS power model."""

    _attr_entity_category = EntityCategory.CONFIG
    _attr_icon = "mdi:auto-fix"

    def __init__(self, coordinator: WattologyCoordinator, entry_id: str) -> None:
        self._coordinator = coordinator
        self._attr_unique_id = f"{entry_id}_refit_model"
        self._attr_name = "Learn Power Loads"
        self._attr_device_info = _device_info(entry_id)

    async def async_press(self) -> None:
        if self.hass is not None and hasattr(self.hass, "async_create_task"):
            self.hass.async_create_task(self._coordinator.async_request_refresh())
        else:
            await self._coordinator.async_request_refresh()


class RunEnergyAuditButton(ButtonEntity):
    """Trigger an AI-powered energy audit (unavailable/greyed out unless an AI Task is configured)."""

    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_icon = "mdi:creation"

    def __init__(self, coordinator: WattologyCoordinator, entry_id: str) -> None:
        self._coordinator = coordinator
        self._attr_unique_id = f"{entry_id}_run_energy_audit"
        self._attr_name = "Run AI Audit"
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
    def available(self) -> bool:
        return self._coordinator.get_ai_task_entity_id() is not None

    async def async_press(self) -> None:
        if self.hass is not None and hasattr(self.hass, "async_create_task"):
            self.hass.async_create_task(self._coordinator.async_run_audit())
        else:
            await self._coordinator.async_run_audit()


class ResetEnergyTotalsButton(ButtonEntity):
    """Reset all native Wattology cumulative room & baseline kWh sensors to 0."""

    _attr_icon = "mdi:restart"

    def __init__(self, coordinator: WattologyCoordinator, entry_id: str) -> None:
        self._coordinator = coordinator
        self._attr_unique_id = f"{entry_id}_reset_energy_totals"
        self._attr_name = "Reset Cumulative Energy"
        self._attr_device_info = _device_info(entry_id)

    async def async_press(self) -> None:
        self._coordinator.async_reset_cumulative_energy()


class SyncDashboardButton(ButtonEntity):
    """Create or refresh the auto-generated Wattology Lovelace dashboard."""

    _attr_entity_category = EntityCategory.CONFIG
    _attr_icon = "mdi:view-dashboard-edit-outline"

    def __init__(
        self,
        hass: HomeAssistant,
        coordinator: WattologyCoordinator,
        entry_id: str,
    ) -> None:
        self._hass = hass
        self._coordinator = coordinator
        self._entry_id = entry_id
        self._attr_unique_id = f"{entry_id}_sync_dashboard"
        self._attr_name = "Create or Refresh Dashboard"
        self._attr_device_info = _device_info(entry_id)

    async def async_press(self) -> None:
        from .dashboard import async_ensure_wattology_dashboard

        await async_ensure_wattology_dashboard(
            self._hass, self._coordinator, self._entry_id, force_update=True
        )

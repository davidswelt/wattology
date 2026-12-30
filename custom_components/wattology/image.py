"""Native ImageEntity serving the dual-axis Long-Term Energy & Outside Temperature SVG chart."""

from __future__ import annotations

import datetime as dt
from typing import Any

from homeassistant.components.image import ImageEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import DOMAIN
from .coordinator import WattologyCoordinator
from .core.trends import render_long_term_energy_svg


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the Wattology long-term energy chart image entity."""
    coordinator: WattologyCoordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities([LongTermEnergyImageEntity(hass, coordinator, entry.entry_id)])


class LongTermEnergyImageEntity(CoordinatorEntity[WattologyCoordinator], ImageEntity):
    """Serves a self-contained dual-axis SVG chart (Monthly kWh + smooth Outside Temp)."""

    _attr_content_type = "image/svg+xml"
    _attr_translation_key = "long_term_energy"
    _unrecorded_attributes = frozenset({"months", "peak_month", "low_month"})

    def __init__(
        self,
        hass: HomeAssistant,
        coordinator: WattologyCoordinator,
        entry_id: str,
    ) -> None:
        CoordinatorEntity.__init__(self, coordinator)
        ImageEntity.__init__(self, hass)
        self._attr_unique_id = f"{entry_id}_long_term_energy_chart"
        self._attr_name = "Wattology Long-Term Energy"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry_id)},
            name="Wattology",
            manufacturer="Wattology",
            model="Passive NNLS Disaggregator",
        )
        self._attr_image_last_updated = coordinator.long_term_updated_at or dt.datetime.now(dt.timezone.utc)

    @callback
    def _handle_coordinator_update(self) -> None:
        if self.coordinator.long_term_updated_at is not None:
            self._attr_image_last_updated = self.coordinator.long_term_updated_at
        self.async_write_ha_state()

    async def async_image(self) -> bytes | None:
        if self.coordinator.long_term_svg is not None:
            return self.coordinator.long_term_svg
        return render_long_term_energy_svg({"months": []})

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        trend = self.coordinator.long_term_trend or {}
        return {
            "total_kwh": trend.get("total_kwh"),
            "temp_unit": trend.get("temp_unit"),
            "peak_month": trend.get("peak_month"),
            "low_month": trend.get("low_month"),
            "temp_corr": trend.get("temp_corr"),
            "months": trend.get("months") or [],
        }

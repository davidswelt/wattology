"""Native Home Assistant BinarySensorEntity platform for Wattology unmonitored ("dark") loads.

Each user-configured unmonitored appliance (e.g. Dishwasher, Oven, Kettle) is exposed
as a live virtual binary_sensor switched ON/OFF by residual power matching. That gives
it full Home Assistant history/logbook, automation triggers, room attribution, and
clickable links from Wattology's Top Consumers card—with zero external helpers needed.
"""

from __future__ import annotations

from typing import Any

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import CONF_DARK_LOADS, DOMAIN
from .coordinator import WattologyCoordinator
from .core.dark_loads import normalize_dark_loads_list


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
    """Set up dynamic virtual binary sensors for configured dark loads."""
    coordinator: WattologyCoordinator = hass.data[DOMAIN][entry.entry_id]
    active_entities: dict[str, DarkLoadBinarySensor] = {}

    def _current_dark_loads() -> dict[str, dict[str, Any]]:
        raw = (entry.options or {}).get(CONF_DARK_LOADS) if getattr(entry, "options", None) else None
        return {dl["id"]: dl for dl in normalize_dark_loads_list(raw)}

    initial_map = _current_dark_loads()
    if initial_map:
        initial_list: list[DarkLoadBinarySensor] = []
        for dl_id, dl in initial_map.items():
            ent = DarkLoadBinarySensor(coordinator, entry.entry_id, dl)
            active_entities[dl_id] = ent
            initial_list.append(ent)
        async_add_entities(initial_list)

    @callback
    def _sync_dark_load_entities() -> None:
        desired = _current_dark_loads()
        to_add: list[DarkLoadBinarySensor] = []
        for dl_id, dl in desired.items():
            existing = active_entities.get(dl_id)
            if existing is None:
                ent = DarkLoadBinarySensor(coordinator, entry.entry_id, dl)
                active_entities[dl_id] = ent
                to_add.append(ent)
            else:
                existing.update_definition(dl)
        if to_add:
            async_add_entities(to_add)

        # Remove entities whose dark load was deleted by the user
        removed_ids = [dl_id for dl_id in list(active_entities.keys()) if dl_id not in desired]
        if removed_ids:
            ent_reg = None
            try:
                from homeassistant.helpers import entity_registry as er

                ent_reg = er.async_get(hass)
            except Exception:
                ent_reg = None
            for dl_id in removed_ids:
                ent = active_entities.pop(dl_id)
                ent_id = getattr(ent, "entity_id", None)
                if ent_reg is not None and ent_id and hasattr(ent_reg, "async_remove"):
                    try:
                        ent_reg.async_remove(ent_id)
                    except Exception:
                        pass
                elif hasattr(ent, "async_remove"):
                    try:
                        hass.async_create_task(ent.async_remove())
                    except Exception:
                        pass

    entry.async_on_unload(coordinator.async_add_listener(_sync_dark_load_entities))


class DarkLoadBinarySensor(CoordinatorEntity[WattologyCoordinator], BinarySensorEntity):
    """Virtual live ON/OFF entity for a user-defined unmonitored ("dark") appliance."""

    _attr_device_class = BinarySensorDeviceClass.POWER
    _attr_translation_key = "dark_load"
    _attr_should_poll = False
    _unrecorded_attributes = frozenset(
        {
            "signatures",
            "watts_signatures",
            "watts_by_phase",
            "all_phases",
            "start_triggers",
            "wattology_role",
            "dark_load_id",
            "phase_label",
        }
    )

    def __init__(
        self,
        coordinator: WattologyCoordinator,
        entry_id: str,
        dark_load: dict[str, Any],
    ) -> None:
        super().__init__(coordinator)
        self._entry_id = entry_id
        self._dl_id = str(dark_load["id"])
        self._dl = dict(dark_load)
        self._attr_unique_id = f"{entry_id}_dark_{self._dl_id}"
        self._attr_name = str(dark_load.get("name") or self._dl_id)
        self._attr_device_info = _device_info(entry_id)
        self._unsub_live: Any = None
        self._last_written_key: Any = None

    def update_definition(self, dark_load: dict[str, Any]) -> None:
        self._dl = dict(dark_load)
        self._attr_name = str(dark_load.get("name") or self._dl_id)
        self._last_written_key = None
        if getattr(self, "hass", None) is not None:
            self.async_write_ha_state()

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self._unsub_live = self.coordinator.async_add_live_listener(self._on_live_update)

    async def async_will_remove_from_hass(self) -> None:
        if self._unsub_live is not None:
            self._unsub_live()
            self._unsub_live = None
        await super().async_will_remove_from_hass()

    def _live_watts(self) -> float:
        live = self.coordinator.compute_live_rooms()
        if not live:
            return 0.0
        active = live.get("active_dark_loads") or {}
        return round(float(active.get(self._dl_id, 0.0)), 1)

    @property
    def is_on(self) -> bool:
        return self._live_watts() > 0.0

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        sigs = list(self._dl.get("signatures") or [])
        return {
            "wattology_role": "dark_load",
            "dark_load_id": self._dl_id,
            "area": str(self._dl.get("area") or "Unassigned"),
            "watts_live": self._live_watts(),
            "watts_signature": float(self._dl.get("watts_total") or 0.0),
            "watts_signatures": [round(float(s.get("watts_total") or 0.0)) for s in sigs],
            "signatures": sigs,
            "watts_by_phase": dict(self._dl.get("watts_by_phase") or {}),
            "phase_label": str(self._dl.get("phase_label") or ""),
            "all_phases": list(self._dl.get("all_phases") or self._dl.get("phases") or []),
            "start_triggers": list(self._dl.get("start_triggers") or []),
        }

    def _state_write_key(self) -> Any:
        return (
            self.is_on,
            round(self._live_watts()),
            self._dl.get("area"),
            self._dl.get("name"),
            len(self._dl.get("signatures") or []),
        )

    @callback
    def _handle_coordinator_update(self) -> None:
        self._last_written_key = self._state_write_key()
        self.async_write_ha_state()

    @callback
    def _on_live_update(self, _live: dict[str, Any] | None) -> None:
        key = self._state_write_key()
        if key == self._last_written_key:
            return
        self._last_written_key = key
        self.async_write_ha_state()

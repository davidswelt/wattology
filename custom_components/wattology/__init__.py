"""Wattology Home Assistant integration entry point (zero-conf startup)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .const import DASHBOARD_SCHEMA_VERSION, DOMAIN, PLATFORMS

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Wattology from a config entry with instant persisted boot."""
    from .coordinator import WattologyCoordinator
    from .dashboard import (
        async_ensure_wattology_dashboard,
        async_register_settings_card_frontend,
    )
    from .websocket_api import async_register_websocket_commands

    async_register_websocket_commands(hass)
    await async_register_settings_card_frontend(hass)

    coordinator = WattologyCoordinator(hass, entry)

    # 1. Load persisted model immediately so sensors have values at boot without waiting.
    has_saved = await coordinator.async_load_persisted()

    # 2. Only auto-fit on initial install (when no persisted model exists yet).
    #    Once fitted and stored in `.storage`, startups reuse the saved model
    #    immediately and refits are triggered manually via the Refit button.
    if not has_saved:
        if getattr(hass, "is_running", True):
            await coordinator.async_refresh()
        else:
            from homeassistant.const import EVENT_HOMEASSISTANT_STARTED
            from homeassistant.core import callback

            @callback
            def _on_ha_started(_event: object) -> None:
                hass.async_create_task(coordinator.async_request_refresh())

            entry.async_on_unload(
                hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STARTED, _on_ha_started)
            )

    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = coordinator
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    # 3. Auto-create the sidebar Wattology dashboard once entities are registered,
    #    and refresh it automatically if a subsequent refit changes meter topology/phases.
    def _topo_sig() -> tuple[str, tuple[str, ...]] | None:
        m = coordinator.model
        if not m:
            return None
        topo = str((m.get("meter_topology") or {}).get("topology") or "")
        phases = tuple(str(p) for p in (m.get("phase_sensors") or []))
        return (topo, phases)

    last_sig = _topo_sig()

    async def _sync_initial_dashboard() -> None:
        ok = await async_ensure_wattology_dashboard(
            hass, coordinator, entry.entry_id, force_update=True
        )
        if ok and isinstance(coordinator.model, dict):
            coordinator.model["_dashboard_version"] = DASHBOARD_SCHEMA_VERSION

    hass.async_create_task(_sync_initial_dashboard())

    def _on_coord_topology_change() -> None:
        nonlocal last_sig
        new_sig = _topo_sig()
        if new_sig is not None and new_sig != last_sig:
            last_sig = new_sig
            hass.async_create_task(
                async_ensure_wattology_dashboard(hass, coordinator, entry.entry_id, force_update=True)
            )

    entry.async_on_unload(coordinator.async_add_listener(_on_coord_topology_change))

    entry.async_on_unload(entry.add_update_listener(_async_reload_entry))
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a Wattology config entry."""
    coordinator = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    if coordinator is not None:
        coordinator.async_shutdown_listeners()
    unload_ok = await hass.config_entries.async_unload_entry_platforms(entry, PLATFORMS)
    if unload_ok:
        hass.data.get(DOMAIN, {}).pop(entry.entry_id, None)
    return unload_ok


async def _async_reload_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Refresh live room estimates immediately when options change (no entity flicker)."""
    coordinator = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    if coordinator is not None:
        coordinator.compute_live_rooms(force=True)
        coordinator.async_set_updated_data(coordinator._build_payload())
    else:
        await hass.config_entries.async_reload(entry.entry_id)

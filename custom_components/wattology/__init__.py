"""Wattology Home Assistant integration entry point (zero-conf startup)."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
from typing import TYPE_CHECKING, Any

from .const import DASHBOARD_SCHEMA_VERSION, DOMAIN, INTEGRATION_VERSION, PLATFORMS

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
    from .repairs import (
        SERVICE_NOTIFY_RESTART_REQUIRED,
        async_check_disk_version_mismatch,
        async_clear_restart_required_issue,
        async_create_restart_required_issue,
    )
    from .websocket_api import async_register_websocket_commands

    async_register_websocket_commands(hass)
    await async_register_settings_card_frontend(hass)
    async_clear_restart_required_issue(hass)

    services = getattr(hass, "services", None)
    if (
        services is not None
        and hasattr(services, "async_register")
        and not (hasattr(services, "has_service") and services.has_service(DOMAIN, SERVICE_NOTIFY_RESTART_REQUIRED))
    ):
        async def _handle_notify_restart(call: Any) -> None:
            data = getattr(call, "data", None) or {}
            new_ver = str(data.get("version") or "").strip() if isinstance(data, dict) else ""
            if not new_ver:
                await async_check_disk_version_mismatch(hass, running_version=INTEGRATION_VERSION)
            else:
                async_create_restart_required_issue(
                    hass,
                    installed_version=new_ver,
                    running_version=INTEGRATION_VERSION,
                )

        services.async_register(DOMAIN, SERVICE_NOTIFY_RESTART_REQUIRED, _handle_notify_restart)

    coordinator = WattologyCoordinator(hass, entry)
    entry.async_on_unload(coordinator.async_shutdown_listeners)

    # 1. Load persisted model immediately so sensors have values at boot without waiting.
    has_saved = await coordinator.async_load_persisted()

    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = coordinator
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    # 2. Auto-fit in the background on initial install (no persisted model yet) OR right
    #    after Reconfigure (fresh_start=True so stale priors from an old meter don't carry over).
    #    Running in the background ensures `async_setup_entry` never hits HA's setup timeout.
    pending_fresh = hass.data.get(DOMAIN, {}).pop("_pending_fresh_refit", None) == entry.entry_id
    if not has_saved or pending_fresh:
        fit_coro_fn = (
            coordinator.async_request_fresh_refresh
            if pending_fresh
            else coordinator.async_request_refresh
        )
        task_name = f"{DOMAIN}_reconfigure_fit" if pending_fresh else f"{DOMAIN}_initial_fit"
        if getattr(hass, "is_running", True):
            coordinator.create_background_task(fit_coro_fn(), task_name)
        else:
            from homeassistant.const import EVENT_HOMEASSISTANT_STARTED
            from homeassistant.core import callback

            @callback
            def _on_ha_started(_event: object) -> None:
                coordinator.create_background_task(fit_coro_fn(), task_name)

            entry.async_on_unload(
                hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STARTED, _on_ha_started)
            )
    elif has_saved:
        # Backfill the last ~60 min of residuals from Recorder so "Unidentified Loads
        # (Last Hour)" survives Home Assistant restarts immediately.
        if getattr(hass, "is_running", True):
            coordinator.create_background_task(
                coordinator.async_seed_residual_history(), f"{DOMAIN}_seed_residual_history"
            )
        else:
            from homeassistant.const import EVENT_HOMEASSISTANT_STARTED
            from homeassistant.core import callback

            @callback
            def _on_ha_started_seed(_event: object) -> None:
                coordinator.create_background_task(
                    coordinator.async_seed_residual_history(), f"{DOMAIN}_seed_residual_history"
                )

            entry.async_on_unload(
                hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STARTED, _on_ha_started_seed)
            )

    # 3. Auto-create the sidebar Wattology dashboard once entities are registered,
    #    and refresh it automatically if a subsequent refit changes meter topology/total/phases.
    def _topo_sig() -> tuple[str, str, tuple[str, ...]] | None:
        m = coordinator.model
        if not m:
            return None
        topo = str((m.get("meter_topology") or {}).get("topology") or "")
        total = str(m.get("total_sensor") or "")
        phases = tuple(str(p) for p in (m.get("phase_sensors") or []))
        return (topo, total, phases)

    last_sig = _topo_sig()

    async def _sync_dashboard(*, force: bool) -> None:
        # Yield once so any newly added room/channel entities finish registering in entity_registry
        await asyncio.sleep(0)
        ok = await async_ensure_wattology_dashboard(
            hass, coordinator, entry.entry_id, force_update=force
        )
        if ok and isinstance(coordinator.model, dict) and force:
            coordinator.model["_dashboard_version"] = DASHBOARD_SCHEMA_VERSION
            try:
                await coordinator.async_save_model()
            except Exception as exc:
                _LOGGER.debug("Could not persist _dashboard_version: %s", exc)

    async def _sync_initial_dashboard() -> None:
        needs_force = True
        if isinstance(coordinator.model, dict):
            needs_force = coordinator.model.get("_dashboard_version") != DASHBOARD_SCHEMA_VERSION
        await _sync_dashboard(force=needs_force)

    coordinator.create_background_task(_sync_initial_dashboard(), f"{DOMAIN}_sync_dashboard")

    def _on_coord_topology_change() -> None:
        nonlocal last_sig
        new_sig = _topo_sig()
        if new_sig is not None and new_sig != last_sig:
            last_sig = new_sig
            coordinator.create_background_task(_sync_dashboard(force=True), f"{DOMAIN}_refresh_dashboard")

    entry.async_on_unload(coordinator.async_add_listener(_on_coord_topology_change))

    # 4. Periodically check if manifest.json on disk was updated (e.g. via HACS or rsync)
    #    so Home Assistant surfaces a native Settings -> Repairs restart prompt.
    try:
        from homeassistant.core import callback as _ha_callback
        from homeassistant.helpers.event import async_track_time_interval

        @_ha_callback
        def _on_version_check(_now: Any) -> None:
            coordinator.create_background_task(
                async_check_disk_version_mismatch(hass, running_version=INTEGRATION_VERSION),
                f"{DOMAIN}_check_disk_version",
            )

        entry.async_on_unload(
            async_track_time_interval(hass, _on_version_check, dt.timedelta(minutes=15))
        )
    except Exception:
        pass

    entry.async_on_unload(entry.add_update_listener(_async_reload_entry))
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a Wattology config entry."""
    coordinator = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unload_ok:
        if coordinator is not None:
            if hasattr(coordinator, "async_shutdown"):
                await coordinator.async_shutdown()
            else:
                coordinator.async_shutdown_listeners()
        hass.data.get(DOMAIN, {}).pop(entry.entry_id, None)
    return unload_ok


async def async_remove_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Clean up persisted model storage, auto-created dashboard, and Lovelace resource on uninstall."""
    from .const import DASHBOARD_URL_PATH, SETTINGS_CARD_URL
    from .dashboard import _remove_tracked_extra_js_urls
    from .ha_native import create_ha_store

    _remove_tracked_extra_js_urls(hass)

    try:
        store = create_ha_store(hass, entry.entry_id)
        if hasattr(store, "async_remove"):
            await store.async_remove()
    except Exception as exc:
        _LOGGER.debug("Could not remove Wattology storage on uninstall: %s", exc)

    try:
        lovelace_data = hass.data.get("lovelace")
        resources = (
            lovelace_data.get("resources")
            if isinstance(lovelace_data, dict)
            else getattr(lovelace_data, "resources", None)
        )
        if resources is not None and hasattr(resources, "async_delete_item") and hasattr(resources, "async_items"):
            if hasattr(resources, "loaded") and not resources.loaded and hasattr(resources, "async_load"):
                await resources.async_load()
            for item in list(resources.async_items()):
                if str(item.get("url") or "").startswith(SETTINGS_CARD_URL):
                    await resources.async_delete_item(item["id"])

        dashboards = (
            lovelace_data.get("dashboards")
            if isinstance(lovelace_data, dict)
            else getattr(lovelace_data, "dashboards", None)
        )
        if dashboards is not None and DASHBOARD_URL_PATH in dashboards:
            popped = dashboards.pop(DASHBOARD_URL_PATH, None)
            if popped is not None and hasattr(popped, "async_delete"):
                try:
                    await popped.async_delete()
                except Exception:
                    pass
        try:
            from homeassistant.components import frontend

            if hasattr(frontend, "async_remove_panel"):
                frontend.async_remove_panel(hass, DASHBOARD_URL_PATH)
        except Exception:
            pass
        from homeassistant.components.lovelace.const import CONF_URL_PATH
        from homeassistant.components.lovelace.dashboard import DashboardsCollection

        collection = DashboardsCollection(hass)
        await collection.async_load()
        for item in list(collection.async_items()):
            if item.get(CONF_URL_PATH) == DASHBOARD_URL_PATH:
                await collection.async_delete_item(item["id"])
    except Exception as exc:
        _LOGGER.debug("Could not remove Wattology dashboard/resource on uninstall: %s", exc)


async def _async_reload_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Refresh live room estimates & subscriptions immediately when options change."""
    coordinator = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    if coordinator is not None:
        coordinator._refresh_live_subscription()
        coordinator.compute_live_rooms(force=True)
        coordinator.async_set_updated_data(coordinator._build_payload())
    else:
        await hass.config_entries.async_reload(entry.entry_id)

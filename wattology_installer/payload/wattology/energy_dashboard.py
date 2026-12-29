"""Home Assistant Energy Dashboard integration (import hints & opt-in export).

Reads Home Assistant's Energy Dashboard configuration (`homeassistant.components.energy`)
when available:
  1. **Import hints (read-only)**:
     - Configured `solar` and `battery` power sensors (`stat_rate` / `power_config.stat_rate`)
       are automatically excluded from whole-house meter dominance and metered consumer
       discovery — even when renamed (e.g. `"Power Now"`).
     - Configured `grid` power sensors provide a fallback suggestion in setup/reconfigure
       when recorder history is empty or auto-detection finds no meter yet.
  2. **Opt-in export (explicit user action only)**:
     - Appends Wattology's room `CumulativeEnergySensor` entities (and `House Baseline Energy`)
       to `energy_manager.data["device_consumption"]` without ever removing or altering
       existing Energy Dashboard entries.
"""

from __future__ import annotations

import logging
from typing import Any

from .const import CONF_DARK_LOADS, CONF_DEVICE_OVERRIDES, DOMAIN
from .core.model import slugify_area

_LOGGER = logging.getLogger(__name__)


def _extract_source_power_sensors(src: dict[str, Any]) -> list[str]:
    """Extract all `sensor.*` power entity IDs referenced by one HA energy_sources entry."""
    found: list[str] = []
    if not isinstance(src, dict):
        return found

    def _add(val: Any) -> None:
        s = str(val or "").strip()
        if s.startswith("sensor.") and s not in found:
            found.append(s)

    _add(src.get("stat_rate"))
    p_cfg = src.get("power_config")
    if isinstance(p_cfg, dict):
        _add(p_cfg.get("stat_rate"))

    # HA 2025+ grid sources may list multiple power sensors under `power: [{stat_rate: ...}]`
    power_list = src.get("power")
    if isinstance(power_list, list):
        for item in power_list:
            if isinstance(item, dict):
                _add(item.get("stat_rate"))
            elif isinstance(item, str):
                _add(item)

    # Some grid configs attach power rate per flow entry
    for flow_key in ("flow_from", "flow_to"):
        flows = src.get(flow_key)
        if isinstance(flows, list):
            for fl in flows:
                if not isinstance(fl, dict):
                    continue
                _add(fl.get("stat_rate"))
                fl_pcfg = fl.get("power_config")
                if isinstance(fl_pcfg, dict):
                    _add(fl_pcfg.get("stat_rate"))

    return found


def extract_energy_dashboard_hints(energy_prefs: dict[str, Any] | None) -> dict[str, list[str]]:
    """Extract power-sensor and device-consumption hints from HA Energy Dashboard prefs."""
    grid_power: list[str] = []
    solar_power: list[str] = []
    battery_power: list[str] = []
    device_energy_ids: list[str] = []

    if not isinstance(energy_prefs, dict):
        return {
            "grid_power": grid_power,
            "solar_power": solar_power,
            "battery_power": battery_power,
            "device_energy_ids": device_energy_ids,
        }

    for src in energy_prefs.get("energy_sources") or []:
        if not isinstance(src, dict):
            continue
        kind = str(src.get("type") or "").strip().lower()
        eids = _extract_source_power_sensors(src)
        if not eids:
            continue
        if kind == "grid":
            for e in eids:
                if e not in grid_power:
                    grid_power.append(e)
        elif kind == "solar":
            for e in eids:
                if e not in solar_power:
                    solar_power.append(e)
        elif kind == "battery":
            for e in eids:
                if e not in battery_power:
                    battery_power.append(e)

    for dev in energy_prefs.get("device_consumption") or []:
        if not isinstance(dev, dict):
            continue
        stat = str(dev.get("stat_consumption") or "").strip()
        if stat and stat not in device_energy_ids:
            device_energy_ids.append(stat)

    return {
        "grid_power": grid_power,
        "solar_power": solar_power,
        "battery_power": battery_power,
        "device_energy_ids": device_energy_ids,
    }


def get_energy_prefs_sync(hass: Any) -> dict[str, Any] | None:
    """Read HA Energy Dashboard preferences synchronously from `hass.data`, if loaded."""
    if hass is None:
        return None
    hdata = getattr(hass, "data", None)
    if not isinstance(hdata, dict):
        return None
    for key in ("energy", "energy_manager"):
        mgr = hdata.get(key)
        if mgr is None:
            continue
        if isinstance(mgr, dict) and ("energy_sources" in mgr or "device_consumption" in mgr):
            return mgr
        mgr_data = getattr(mgr, "data", None)
        if isinstance(mgr_data, dict):
            return mgr_data
    return None


async def async_get_energy_manager(hass: Any) -> Any:
    """Return HA's `EnergyManager` instance if available, else `None`."""
    if hass is None:
        return None
    try:
        from homeassistant.components.energy.data import async_get_manager

        mgr = await async_get_manager(hass)
        if mgr is not None:
            return mgr
    except Exception as exc:
        _LOGGER.debug("HA Energy Dashboard manager not available via import: %s", exc)

    # Fallback for test doubles / custom hass.data wiring
    hdata = getattr(hass, "data", None)
    if isinstance(hdata, dict):
        for key in ("energy", "energy_manager"):
            mgr = hdata.get(key)
            if mgr is not None and hasattr(mgr, "data") and hasattr(mgr, "async_update"):
                return mgr
    return None


async def async_read_energy_dashboard_prefs(hass: Any) -> dict[str, Any] | None:
    """Read HA Energy Dashboard preferences asynchronously (safe when Energy is disabled)."""
    mgr = await async_get_energy_manager(hass)
    if mgr is not None and isinstance(getattr(mgr, "data", None), dict):
        return mgr.data
    return get_energy_prefs_sync(hass)


def list_exportable_wattology_energy_entities(
    hass: Any,
    entry_id: str,
    model: dict[str, Any] | None,
    opts: dict[str, Any] | None = None,
) -> list[tuple[str, str]]:
    """Return `[(entity_id, display_name), ...]` for Wattology's cumulative kWh sensors."""
    from .sensor import _discover_model_areas

    if hass is None or not entry_id:
        return []

    overrides = (opts or {}).get(CONF_DEVICE_OVERRIDES) if isinstance(opts, dict) else None
    dark_loads = (opts or {}).get(CONF_DARK_LOADS) if isinstance(opts, dict) else None
    areas = _discover_model_areas(model, overrides, dark_loads)

    wanted: list[tuple[str, str]] = [
        (f"{entry_id}_room_{slugify_area(area)}_estimated_energy", f"{area} (Wattology)")
        for area in areas
    ]
    if model:
        wanted.append((f"{entry_id}_house_baseline_energy", "House Baseline (Wattology)"))

    out: list[tuple[str, str]] = []
    seen_eids: set[str] = set()

    # 1. Primary lookup via Home Assistant entity_registry
    try:
        from homeassistant.helpers import entity_registry as er

        ent_reg = er.async_get(hass)
        if ent_reg is not None:
            by_uid: dict[str, str] = {}
            if hasattr(ent_reg, "entities") and isinstance(ent_reg.entities, dict):
                for ent in ent_reg.entities.values():
                    uid = str(getattr(ent, "unique_id", "") or "")
                    eid = str(getattr(ent, "entity_id", "") or "")
                    if uid and eid.startswith("sensor."):
                        by_uid[uid] = eid

            for uid, label in wanted:
                eid = None
                if hasattr(ent_reg, "async_get_entity_id"):
                    eid = ent_reg.async_get_entity_id("sensor", DOMAIN, uid)
                if not eid:
                    eid = by_uid.get(uid)
                if eid and eid not in seen_eids:
                    seen_eids.add(eid)
                    out.append((str(eid), label))
    except Exception as exc:
        _LOGGER.debug("Entity registry lookup for energy export skipped: %s", exc)

    if out:
        return out

    # 2. Fallback: scan live states for Wattology cumulative energy sensors
    states_mgr = getattr(hass, "states", None)
    if states_mgr is not None and hasattr(states_mgr, "async_all"):
        room_hits: list[tuple[str, str]] = []
        base_hits: list[tuple[str, str]] = []
        for st in states_mgr.async_all():
            eid = str(getattr(st, "entity_id", st.get("entity_id", "") if isinstance(st, dict) else ""))
            if not eid.startswith("sensor.") or eid in seen_eids:
                continue
            attrs = getattr(st, "attributes", None) if not isinstance(st, dict) else st.get("attributes")
            attrs = attrs or {}
            role = str(attrs.get("wattology_role") or "")
            if role == "room_energy":
                area_name = str(attrs.get("area") or attrs.get("friendly_name") or eid).strip()
                room_hits.append((eid, f"{area_name} (Wattology)"))
                seen_eids.add(eid)
            elif role == "baseline_energy":
                base_hits.append((eid, "House Baseline (Wattology)"))
                seen_eids.add(eid)
        room_hits.sort(key=lambda x: x[1].lower())
        out.extend(room_hits)
        out.extend(base_hits)

    return out


def get_energy_dashboard_status_sync(
    hass: Any,
    entry: Any,
    coord: Any,
    energy_prefs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a UI-ready summary of Energy Dashboard availability and export state."""
    prefs = energy_prefs if energy_prefs is not None else get_energy_prefs_sync(hass)
    available = isinstance(prefs, dict)
    if not available or entry is None:
        return {
            "available": False,
            "exportable_count": 0,
            "already_exported_count": 0,
            "remaining_count": 0,
        }

    model = getattr(coord, "model", None) if coord is not None else None
    opts = dict(getattr(entry, "options", None) or {})
    exportable = list_exportable_wattology_energy_entities(hass, str(entry.entry_id), model, opts)
    present = {
        str(d.get("stat_consumption") or "").strip()
        for d in (prefs.get("device_consumption") or [])
        if isinstance(d, dict) and d.get("stat_consumption")
    }
    already = sum(1 for eid, _ in exportable if eid in present)
    return {
        "available": True,
        "exportable_count": len(exportable),
        "already_exported_count": already,
        "remaining_count": max(0, len(exportable) - already),
    }


async def async_export_wattology_energy_to_dashboard(
    hass: Any,
    entry: Any,
    coord: Any,
) -> dict[str, Any]:
    """Append Wattology's room & baseline energy sensors to HA Energy Dashboard (idempotent).

    Existing entries in `device_consumption` are never removed or modified.
    """
    mgr = await async_get_energy_manager(hass)
    if mgr is None or not isinstance(getattr(mgr, "data", None), dict) or entry is None:
        return {
            "available": False,
            "added": [],
            "already_present": [],
            "status": {
                "available": False,
                "exportable_count": 0,
                "already_exported_count": 0,
                "remaining_count": 0,
            },
        }

    model = getattr(coord, "model", None) if coord is not None else None
    opts = dict(getattr(entry, "options", None) or {})
    exportable = list_exportable_wattology_energy_entities(hass, str(entry.entry_id), model, opts)

    devices = list(mgr.data.get("device_consumption") or [])
    present = {
        str(d.get("stat_consumption") or "").strip()
        for d in devices
        if isinstance(d, dict) and d.get("stat_consumption")
    }
    added: list[str] = []
    already_present: list[str] = []
    for eid, display_name in exportable:
        if eid in present:
            already_present.append(display_name)
        else:
            devices.append({"stat_consumption": eid, "name": display_name})
            present.add(eid)
            added.append(display_name)

    if added:
        await mgr.async_update({"device_consumption": devices})

    updated_prefs = mgr.data if isinstance(getattr(mgr, "data", None), dict) else {
        **mgr.data,
        "device_consumption": devices,
    }
    status = get_energy_dashboard_status_sync(hass, entry, coord, energy_prefs=updated_prefs)
    return {
        "available": True,
        "added": added,
        "already_present": already_present,
        "status": status,
    }

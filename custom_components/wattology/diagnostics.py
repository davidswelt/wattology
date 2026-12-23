"""Anonymized Diagnostics export for Wattology (HA Download Diagnostics button).

Strips all personal entity IDs, room/area names, and GPS coordinates while
preserving meter topology verification metrics, dataset stats, fit R²/MAE,
and anonymized feature wattage distributions for debugging beta reports.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from .const import DOMAIN
from .coordinator import WattologyCoordinator


def _anon_id(raw: str) -> str:
    if not raw:
        return ""
    prefix = raw.split(".", 1)[0] if "." in raw else "id"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


_ENTITY_ID_RE = re.compile(r"\b[a-z_]+\.[a-z0-9_]+\b")


def _redact_error(err: str | None) -> str | None:
    if not err:
        return err
    return _ENTITY_ID_RE.sub(lambda m: _anon_id(m.group(0)), str(err))


def build_anonymized_diagnostics(coordinator: WattologyCoordinator) -> dict[str, Any]:
    """Build a privacy-safe diagnostic payload with zero personal names or coordinates."""
    model = coordinator.model or {}
    topo = model.get("meter_topology") or {}
    fit = model.get("fit") or {}

    anon_features = [
        {
            "id": _anon_id(str(f.get("name") or "")),
            "area": _anon_id(str(f.get("area") or "Unassigned")),
            "member_count": len(f.get("members") or []),
            "is_colinear_group": bool(f.get("is_colinear_group")),
            "model_type": f.get("model_type", "binary"),
            "unrecorded_brightness": bool(f.get("unrecorded_brightness")),
            "watts_total": f.get("watts_total"),
            "phase_count": len(f.get("dominant_phases") or []),
            "transition_count": f.get("transition_count", 0),
        }
        for f in (model.get("features") or [])
    ]

    return {
        "status": coordinator.status,
        "last_error": _redact_error(coordinator.last_error),
        "topology": {
            "type": topo.get("topology"),
            "channel_count": len(model.get("phase_sensors") or []) or (1 if model.get("total_sensor") else 0),
            "verification": topo.get("verification"),
        },
        "history_span": model.get("history_span"),
        "dataset_stats": model.get("dataset_stats"),
        "regression": model.get("regression"),
        "baseline_total_w": model.get("baseline_total"),
        "metrics": {
            "total_sum_of_phases": fit.get("total_metrics_sum_of_phases"),
            "total_direct": fit.get("total_metrics_direct"),
            "transition_rows": fit.get("transition_rows"),
            "train_samples": fit.get("train_samples"),
            "test_samples": fit.get("test_samples"),
        },
        "metered_sensor_count": len(model.get("metered_sensors") or []),
        "unobserved_device_count": len(model.get("unobserved_devices") or []),
        "features": anon_features,
    }


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant,
    entry: ConfigEntry,
) -> dict[str, Any]:
    """Return anonymized diagnostics for the Wattology config entry."""
    coordinator: WattologyCoordinator = hass.data[DOMAIN][entry.entry_id]
    return build_anonymized_diagnostics(coordinator)

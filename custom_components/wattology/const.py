"""Constants for the Wattology Home Assistant integration."""

from __future__ import annotations

import json
from pathlib import Path

DOMAIN = "wattology"
PLATFORMS: tuple[str, ...] = ("sensor", "button", "image", "switch")


def _read_manifest_version() -> str:
    try:
        data = json.loads((Path(__file__).parent / "manifest.json").read_text(encoding="utf-8"))
        return str(data.get("version") or "0.0.0")
    except Exception:
        return "0.0.0"


INTEGRATION_VERSION = _read_manifest_version()

DASHBOARD_URL_PATH = "wattology-power"
DASHBOARD_TITLE = "Wattology"
DASHBOARD_ICON = "mdi:flash"
DASHBOARD_SCHEMA_VERSION = 15
SETTINGS_CARD_URL = f"/{DOMAIN}/wattology-settings-card.js"

STORAGE_VERSION = 1
STORAGE_KEY_PREFIX = f"{DOMAIN}_model"

# Configuration & Options keys (all optional — zero-conf defaults work out of the box)
CONF_TOTAL_SENSOR = "total_sensor"
CONF_PHASE_SENSORS = "phase_sensors"
CONF_CIRCUIT_SENSORS = "circuit_sensors"
CONF_METERED_SENSORS = "metered_sensors"
CONF_HOURS = "hours"
CONF_REFIT_INTERVAL_HOURS = "refit_interval_hours"
CONF_DOMAINS = "domains"
CONF_HALF_LIFE_HOURS = "half_life_hours"
CONF_DIMMER_GAMMA = "dimmer_gamma"
CONF_KWH_RATE = "kwh_rate"
CONF_DEVICE_OVERRIDES = "device_overrides"

# Zero-conf defaults
DEFAULT_TOTAL_SENSOR = "auto"
DEFAULT_PHASE_SENSORS = "auto"
DEFAULT_HOURS = 720.0  # 30 days (capped at MAX_TRANSITION_EVENTS = 20,000 transitions)
MAX_TRANSITION_EVENTS = 20000
DEFAULT_REFIT_INTERVAL_HOURS = 0.0
DEFAULT_DOMAINS = "light,switch,humidifier,fan,climate,media_player"
DEFAULT_HALF_LIFE_HOURS = 0.0
DEFAULT_DIMMER_GAMMA = 1.0

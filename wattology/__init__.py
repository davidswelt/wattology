"""Compatibility shim re-exporting `custom_components.wattology.core`.

Keeps `import wattology` and `python3 -m wattology` working with
zero code duplication while `custom_components/wattology/core/` remains
the single source of truth shipped to Home Assistant / HACS.
"""

from custom_components.wattology.core import *  # noqa: F401,F403
from custom_components.wattology.core import (
    _channel_short_label,
    _extract_watts_series,
    _state_to_feature,
)

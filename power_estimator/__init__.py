"""Compatibility shim re-exporting `custom_components.power_estimator.core`.

Keeps `import power_estimator` and `python3 -m power_estimator` working with
zero code duplication while `custom_components/power_estimator/core/` remains
the single source of truth shipped to Home Assistant / HACS.
"""

from custom_components.power_estimator.core import *  # noqa: F401,F403
from custom_components.power_estimator.core import (
    _channel_short_label,
    _extract_watts_series,
    _state_to_feature,
)

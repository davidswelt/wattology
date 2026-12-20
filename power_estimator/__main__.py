"""Module entry point for `python3 -m power_estimator`."""

from __future__ import annotations

import sys

from custom_components.power_estimator.core.cli import main

if __name__ == "__main__":
    sys.exit(main())

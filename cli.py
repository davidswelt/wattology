#!/usr/bin/env python3
"""Single terminal entry point for the Home Assistant Power Estimator."""

from __future__ import annotations

import sys

from custom_components.power_estimator.core.cli import main

if __name__ == "__main__":
    sys.exit(main())

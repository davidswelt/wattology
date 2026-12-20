#!/usr/bin/env python3
"""Single terminal entry point for the Wattology."""

from __future__ import annotations

import sys

from custom_components.wattology.core.cli import main

if __name__ == "__main__":
    sys.exit(main())

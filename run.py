#!/usr/bin/env python3
"""Zero-install launcher for Aegis SecOps & GRC Autonomous Multi-Agent System."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aegis_secops.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

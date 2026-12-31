#!/usr/bin/env python3
"""Convenience entrypoint to run a DensityFlow experiment from the repository root."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from densityflow.cli import main  # noqa: E402

if __name__ == "__main__":
    main()

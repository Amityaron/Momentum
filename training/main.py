"""Standalone Momentum training entry point."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "common"))

from momentum_common.cli import main

if __name__ == "__main__":
    raise SystemExit(main("training"))

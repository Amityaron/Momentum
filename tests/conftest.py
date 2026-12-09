"""Local test support is excluded from installed application packages."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "tests", ROOT / "common"):
    sys.path.insert(0, str(directory))

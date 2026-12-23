"""Folder locations, worked out from where this file sits."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
SAMPLE = DATASETS / "sample"
SYNTHETIC = DATASETS / "synthetic"
CACHE = DATASETS / "cache"


def week(number: int) -> Path:
    """Folder of one week, for example ``week(3)`` gives ``.../week-03``."""
    return ROOT / f"week-{number:02d}"

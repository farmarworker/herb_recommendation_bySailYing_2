"""Resolve project paths from this file, independently of the working directory."""
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data/raw'
OUTPUT_DIR = ROOT / 'outputs'


def new_output(prefix):
    path = OUTPUT_DIR / f'{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    path.mkdir(parents=True, exist_ok=False)
    return path

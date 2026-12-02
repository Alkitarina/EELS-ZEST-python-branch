"""Versioned fit checkpoints, separate from live previews and final exports."""

from pathlib import Path
from .storage import load_pixel, save_pixel


def read(folder, phase, i):
    if folder is None:
        return None
    path = Path(folder) / phase / f"{i:06d}.json.gz"
    return load_pixel(path) if path.is_file() else None


def save_first(folder, phase, i, result):
    path = Path(folder) / phase / f"{i:06d}.json.gz"
    if not path.exists():
        save_pixel(path, result)

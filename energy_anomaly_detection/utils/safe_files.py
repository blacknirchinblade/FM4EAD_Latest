"""Save files so that they survive a crash of the computer, and find those that did not.

Linux writes to the disk some seconds later. When a computer crashes before that, a file that was
already saved can be empty or hold zero bytes afterwards.
"""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import os
from pathlib import Path
from typing import Any

NEEDED = ("predictions_detailed.csv", "window_predictions.jsonl", "windows.csv")  # Never empty in a finished building
EDGE = 4096  # Bytes to look at on both ends of a file


def write_to_disk(path: Path) -> None:
    """Wait until a file, or the list of files in a folder, is on the disk."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save_json(path: Path, content: Any) -> None:
    """Replace a file in one step. After a crash, the old or the new one is there, and it is complete."""
    new = path.with_name(path.name + ".tmp")
    new.write_text(json.dumps(content, indent=2, default=str))
    write_to_disk(new)
    os.replace(new, path)
    write_to_disk(path.parent)


def _broken(path: Path) -> bool:
    size = path.stat().st_size
    with open(path, "rb") as file:
        start = file.read(EDGE)
        file.seek(max(0, size - EDGE))
        return b"\0" in start + file.read()


def is_damaged(building: Path) -> bool:
    """Tell if a finished building lost a part of its files in a crash."""
    try:
        summary = json.loads((building / "building_summary.json").read_text())
        needed = [*NEEDED, *(["llm_interactions.jsonl"] if summary.get("total_llm_calls") else [])]
        files = [building / name for name in needed if (building / name).exists()]
        return any(not path.stat().st_size or _broken(path) for path in files)
    except (OSError, ValueError, AttributeError):
        return True

"""Save timestamped snapshots when a person is detected."""
from __future__ import annotations

import re
import threading
from datetime import datetime
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOT_DIR = PROJECT_ROOT / "snapshots"


class SnapshotAlerter:
    def __init__(self, directory=DEFAULT_SNAPSHOT_DIR, cooldown_seconds: float = 5.0):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cooldown_seconds = float(cooldown_seconds)
        self._last_saved = 0.0
        self._lock = threading.Lock()

    def save_if_person(self, frame, detections):
        """Save a frame if detections exist and cooldown elapsed; else return None."""
        if frame is None or not detections:
            return None
        import time
        with self._lock:
            now = time.monotonic()
            if now - self._last_saved < self.cooldown_seconds:
                return None
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"person_{stamp}.jpg"
            path = self.directory / filename
            if not cv2.imwrite(str(path), frame):
                return None
            self._last_saved = now
            return filename


def safe_snapshot_name(name: str) -> str:
    """Validate a filename before serving a snapshot."""
    if not re.fullmatch(r"person_[0-9_]+\.jpg", name or ""):
        raise ValueError("Invalid snapshot filename")
    return name

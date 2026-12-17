"""
alerts.py - event log and snapshots (Stage 7)

Logs "person detected" events (time, count, best confidence, mode, optional
snapshot name). A cooldown stops one person standing in view from creating an
event every frame. No faces, no identities, no video is stored.
"""
import json
import logging
import re
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

log = logging.getLogger("shadowsense.alerts")

SNAPSHOT_NAME = re.compile(r"^(person|manual)_\d{8}_\d{6}_\d{3}\.jpg$")


class AlertError(Exception):
    pass


class AlertManager:
    def __init__(self, snapshot_dir, events_file, cooldown_s=10, snapshots_enabled=False,
                 max_events=500, max_snapshots=200):
        self.snapshot_dir = Path(snapshot_dir)
        self.events_file = Path(events_file)
        self.cooldown_s = cooldown_s
        self.snapshots_enabled = snapshots_enabled
        self.max_events = max_events
        self.max_snapshots = max_snapshots

        self._lock = threading.Lock()
        self._events = deque(maxlen=max_events)
        self._last_alert = None  # monotonic time
        self._next_id = 1
        self._file_lines = 0
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.events_file.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    # ---------------------------------------------------------------- setup
    def _load(self):
        if not self.events_file.exists():
            return
        try:
            with self.events_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self._events.append(json.loads(line))
                        self._file_lines += 1
                    except json.JSONDecodeError:
                        continue  # skip a damaged line
            if self._events:
                self._next_id = max(e.get("id", 0) for e in self._events) + 1
        except OSError as exc:
            log.error("Could not read the event log: %s", exc)

    def configure(self, cooldown_s=None, snapshots_enabled=None):
        with self._lock:
            if cooldown_s is not None:
                self.cooldown_s = cooldown_s
            if snapshots_enabled is not None:
                self.snapshots_enabled = snapshots_enabled

    # --------------------------------------------------------------- events
    def handle_detection(self, detections, mode, jpeg_bytes=None):
        """Called for every frame that contains people. Returns a new event, or None during cooldown."""
        if not detections:
            return None
        now = time.monotonic()
        with self._lock:
            if self._last_alert is not None and now - self._last_alert < self.cooldown_s:
                return None
            self._last_alert = now
            save_snapshot = self.snapshots_enabled and jpeg_bytes is not None
            event_id = self._next_id
            self._next_id += 1

        snapshot_name = None
        if save_snapshot:
            try:
                snapshot_name = self.save_snapshot(jpeg_bytes, "person")
            except AlertError as exc:
                log.error("Snapshot failed: %s", exc)

        event = {
            "id": event_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "persons": len(detections),
            "max_confidence": round(max(d["confidence"] for d in detections), 3),
            "mode": mode,
            "snapshot": snapshot_name,
        }
        with self._lock:
            self._events.append(event)
            self._append_to_file(event)
        return event

    def _append_to_file(self, event):
        try:
            with self.events_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event) + "\n")
            self._file_lines += 1
            if self._file_lines > self.max_events * 2:  # keep the file small
                with self.events_file.open("w", encoding="utf-8") as fh:
                    for item in self._events:
                        fh.write(json.dumps(item) + "\n")
                self._file_lines = len(self._events)
        except OSError as exc:
            log.error("Could not write the event log: %s", exc)

    def list_events(self, limit=50):
        with self._lock:
            return list(self._events)[-limit:][::-1]  # newest first

    @property
    def total_events(self):
        with self._lock:
            return len(self._events)

    def clear_events(self):
        with self._lock:
            count = len(self._events)
            self._events.clear()
            self._last_alert = None
            self._file_lines = 0
            try:
                self.events_file.write_text("", encoding="utf-8")
            except OSError as exc:
                raise AlertError(f"Could not clear the event log: {exc}")
        return count

    # ------------------------------------------------------------ snapshots
    def save_snapshot(self, jpeg_bytes, prefix="manual"):
        if prefix not in ("person", "manual"):
            raise AlertError("Invalid snapshot prefix.")
        if not jpeg_bytes:
            raise AlertError("No image data to save.")
        now = datetime.now()
        name = f"{prefix}_{now:%Y%m%d_%H%M%S}_{now.microsecond // 1000:03d}.jpg"
        try:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            (self.snapshot_dir / name).write_bytes(jpeg_bytes)
            self._prune_snapshots()
        except OSError as exc:
            raise AlertError(f"Could not save the snapshot: {exc}")
        return name

    def _snapshot_files(self):
        files = [p for p in self.snapshot_dir.glob("*.jpg") if SNAPSHOT_NAME.match(p.name)]
        return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)

    def _prune_snapshots(self):
        """Resource limit: keep only the newest max_snapshots pictures."""
        for old in self._snapshot_files()[self.max_snapshots:]:
            try:
                old.unlink()
            except OSError:
                pass

    def list_snapshots(self, limit=60):
        out = []
        for path in self._snapshot_files()[:limit]:
            info = path.stat()
            out.append({
                "name": path.name,
                "time": datetime.fromtimestamp(info.st_mtime).isoformat(timespec="seconds"),
                "size_kb": round(info.st_size / 1024, 1),
            })
        return out

    def snapshot_path(self, name):
        """Return the path of a snapshot if the name is valid and the file exists, else None."""
        if not SNAPSHOT_NAME.match(name or ""):
            return None
        path = self.snapshot_dir / name
        return path if path.is_file() else None

    def clear_snapshots(self):
        count = 0
        for path in self._snapshot_files():
            try:
                path.unlink()
                count += 1
            except OSError as exc:
                log.error("Could not delete %s: %s", path.name, exc)
        return count

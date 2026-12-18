"""MJPEG client for the ESP32-CAM stream."""
from __future__ import annotations

import os
import threading
import time
from typing import Optional

import cv2
import numpy as np
import requests

CAMERA_URL = os.getenv("SHADOWSENSE_CAMERA_URL", "http://10.83.31.162/stream")


class Camera:
    """Reads JPEG frames from an MJPEG HTTP endpoint using requests."""

    def __init__(self, url: str = CAMERA_URL, connect_timeout: float = 8.0):
        self.url = url
        self.connect_timeout = connect_timeout
        self._response: Optional[requests.Response] = None
        self._buffer = bytearray()
        self._iterator = None
        self._lock = threading.Lock()
        self.connected = False
        self.last_error: Optional[str] = None

    def connect(self) -> bool:
        self.release()
        try:
            response = requests.get(
                self.url, stream=True,
                timeout=(self.connect_timeout, None),
                headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
            )
            response.raise_for_status()
            self._response = response
            self._iterator = response.iter_content(chunk_size=2048)
            self._buffer.clear()
            self.connected = True
            self.last_error = None
            print(f"[camera] Connected to {self.url} ({response.headers.get('Content-Type', 'unknown content type')})")
            return True
        except requests.RequestException as exc:
            self.last_error = str(exc)
            self.connected = False
            print(f"[camera] Connection failed: {exc}")
            return False

    def read(self):
        """Return (True, BGR frame) when a complete JPEG arrives."""
        with self._lock:
            if not self.connected or self._iterator is None:
                return False, None
            try:
                while True:
                    start = self._buffer.find(b"\xff\xd8")
                    if start >= 0:
                        end = self._buffer.find(b"\xff\xd9", start + 2)
                        if end >= 0:
                            jpg = bytes(self._buffer[start:end + 2])
                            del self._buffer[:end + 2]
                            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                            if frame is not None:
                                return True, frame
                            continue
                        if start > 0:
                            del self._buffer[:start]
                    elif len(self._buffer) > 2 * 1024 * 1024:
                        self._buffer.clear()

                    chunk = next(self._iterator)
                    if chunk:
                        self._buffer.extend(chunk)
            except StopIteration:
                self.last_error = "The camera closed the MJPEG stream."
            except (requests.RequestException, OSError, ValueError) as exc:
                self.last_error = str(exc)
            except Exception as exc:  # protect the Flask stream from unexpected decoder/network errors
                self.last_error = str(exc)
            self.connected = False
            return False, None

    def release(self):
        with self._lock:
            if self._response is not None:
                self._response.close()
            self._response = None
            self._iterator = None
            self._buffer.clear()
            self.connected = False

    def reconnect(self, delay: float = 1.0) -> bool:
        self.release()
        time.sleep(delay)
        return self.connect()

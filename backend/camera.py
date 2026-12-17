"""
camera.py - ESP32-CAM MJPEG reader (Stage 2)

One background thread owns the single connection to the ESP32-CAM, keeps the
newest frame in memory and reconnects automatically if the stream drops.
Other code only calls get_latest(), so there is never more than one connection.
"""
import logging
import os
import threading
import time

# Give up on a dead network after 5 s instead of hanging (read when the first capture opens).
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "timeout;5000000")

import cv2  # noqa: E402

log = logging.getLogger("shadowsense.camera")


class CameraReader:
    def __init__(self, url="", stale_after=3.0, retry_min=1.0, retry_max=8.0):
        self._url = (url or "").strip()
        self._stale_after = stale_after
        self._retry_min = retry_min
        self._retry_max = retry_max

        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._frame_ts = 0.0
        self._fps = 0.0
        self._size = None
        self._state = "not_configured" if not self._url else "stopped"
        self._error = None

        self._thread = None
        self._stop = threading.Event()

    # ------------------------------------------------------------ public API
    def start(self):
        """Start the reader thread (does nothing if it is already running)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._run, args=(self._stop,), name="camera-reader", daemon=True
            )
            self._thread.start()

    def stop(self):
        """Stop the thread and release the connection."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=8)
        with self._lock:
            self._thread = None
            self._frame = None
            self._fps = 0.0
            self._error = None
            self._state = "not_configured" if not self._url else "stopped"

    def set_url(self, url):
        """Change the stream URL. The reader reconnects by itself."""
        with self._lock:
            self._url = (url or "").strip()
            self._frame = None
            if not self._url:
                self._state = "not_configured"
                self._error = None

    @property
    def url(self):
        return self._url

    def get_latest(self):
        """Return (frame_copy_or_None, frame_id, timestamp). frame_id increases with every new frame."""
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
            return frame, self._frame_id, self._frame_ts

    def status(self):
        with self._lock:
            age = (time.time() - self._frame_ts) if self._frame_ts else None
            state = self._state
            if state == "connected" and age is not None and age > self._stale_after:
                state = "stalled"
            return {
                "state": state,  # not_configured | stopped | connecting | connected | stalled | disconnected
                "url": self._url,
                "error": self._error,
                "fps": round(self._fps, 1),
                "frame_age_s": None if age is None else round(age, 2),
                "frame_size": self._size,
            }

    # ------------------------------------------------------------- internals
    def _set(self, **kw):
        with self._lock:
            for key, value in kw.items():
                setattr(self, "_" + key, value)

    def _run(self, stop_evt):
        delay = self._retry_min
        while not stop_evt.is_set():
            url = self._url
            if not url:
                self._set(state="not_configured", error=None)
                stop_evt.wait(0.5)
                continue

            self._set(state="connecting", error=None)
            cap = None
            try:
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                if not cap.isOpened():
                    raise ConnectionError(
                        "Could not open the stream. Check the URL, the Wi-Fi network and the ESP32-CAM power."
                    )
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:  # not every backend supports it
                    pass

                misses = 0
                last = None
                while not stop_evt.is_set() and url == self._url:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        misses += 1
                        if misses >= 5:
                            raise ConnectionError("The stream stopped delivering frames.")
                        time.sleep(0.05)
                        continue
                    misses = 0
                    delay = self._retry_min
                    now = time.time()
                    with self._lock:
                        self._frame = frame
                        self._frame_id += 1
                        self._frame_ts = now
                        self._size = [int(frame.shape[1]), int(frame.shape[0])]
                        self._state = "connected"
                        self._error = None
                        if last is not None and now > last:
                            inst = 1.0 / (now - last)
                            self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
                    last = now
            except Exception as exc:  # connection problems are expected, never crash the thread
                log.warning("Camera connection problem: %s", exc)
                self._set(state="disconnected", error=str(exc), fps=0.0)
            finally:
                if cap is not None:
                    cap.release()

            with self._lock:
                self._frame = None  # never serve a stale picture after a drop
            if stop_evt.is_set():
                break
            stop_evt.wait(delay)
            delay = min(delay * 1.5, self._retry_max)

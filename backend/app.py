"""ShadowSense Flask application: ESP32-CAM -> enhancement -> YOLO -> dashboard."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from camera import Camera
from detection import detect_people
from enhancement import enhance_low_light
from alerts import SnapshotAlerter, safe_snapshot_name


# Flask configuration
app = Flask(__name__)

camera = Camera()

alerter = SnapshotAlerter(
    cooldown_seconds=float(os.getenv("SHADOWSENSE_ALERT_COOLDOWN", "5"))
)

ENHANCEMENT_ENABLED = (
    os.getenv("SHADOWSENSE_ENHANCE", "true").lower()
    in {"1", "true", "yes"}
)

CONFIDENCE = float(os.getenv("SHADOWSENSE_CONFIDENCE", "0.40"))

_state_lock = threading.Lock()

_state = {
    "camera_connected": False,
    "person_detected": False,
    "detections": [],
    "last_snapshot": None,
    "last_frame_time": None,
    "error": None,
}


# Dashboard routes

@app.get("/")
def index():
    return send_from_directory(ROOT / "frontend", "index.html")


@app.get("/style.css")
def stylesheet():
    return send_from_directory(ROOT / "frontend", "style.css")


@app.get("/script.js")
def javascript():
    return send_from_directory(ROOT / "frontend", "script.js")


@app.get("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
        },
    )


@app.get("/api/status")
def api_status():
    with _state_lock:
        status = dict(_state)

    status["camera_connected"] = camera.connected
    status["confidence"] = CONFIDENCE
    status["enhancement_enabled"] = ENHANCEMENT_ENABLED

    return jsonify(status)


@app.get("/api/snapshots")
def api_snapshots():
    snapshot_dir = ROOT / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        file.name
        for file in snapshot_dir.iterdir()
        if file.is_file()
    )

    return jsonify({"snapshots": files})


@app.get("/snapshots/<name>")
def get_snapshot(name):
    safe_name = safe_snapshot_name(name)

    return send_from_directory(
        ROOT / "snapshots",
        safe_name
    )


# Camera processing pipeline

def generate_frames():
    """Generate annotated MJPEG frames."""

    while True:
        if not camera.connected:
            with _state_lock:
                _state["camera_connected"] = False
                _state["error"] = (
                    camera.last_error or "Camera is disconnected"
                )

            time.sleep(0.5)
            continue

        ok, frame = camera.read()

        print(
            "[DEBUG] Camera read completed:",
            ok,
            flush=True
        )

        if not ok:
            with _state_lock:
                _state["camera_connected"] = False
                _state["error"] = (
                    camera.last_error or "No frame received from camera"
                )

            break

        try:
            working = (
                enhance_low_light(frame)
                if ENHANCEMENT_ENABLED
                else frame
            )

            annotated, detections = detect_people(
                working,
                confidence=CONFIDENCE
            )

            print(
                "[DEBUG] YOLO completed:",
                len(detections),
                "detections",
                flush=True
            )

            snapshot = alerter.save_if_person(
                annotated,
                detections
            )

            success, encoded = cv2.imencode(
                ".jpg",
                annotated,
                [cv2.IMWRITE_JPEG_QUALITY, 82]
            )

            if not success:
                continue

            with _state_lock:
                _state.update({
                    "camera_connected": True,
                    "person_detected": bool(detections),
                    "detections": detections,
                    "last_snapshot": (
                        snapshot or _state["last_snapshot"]
                    ),
                    "last_frame_time": time.time(),
                    "error": None,
                })

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + encoded.tobytes()
                + b"\r\n"
            )

        except Exception as exc:
            with _state_lock:
                _state["error"] = str(exc)

            print(
                f"[app] Frame processing error: {exc}",
                flush=True
            )

            time.sleep(0.1)


# Application startup

def start_camera():
    print("Starting ShadowSense backend...", flush=True)

    if not camera.connect():
        print(
            "[WARNING] Camera connection failed:",
            camera.last_error,
            flush=True
        )

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True,
        use_reloader=False
    )


if __name__ == "__main__":
    start_camera()
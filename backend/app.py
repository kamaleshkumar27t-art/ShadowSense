"""
app.py - ShadowSense Flask backend (Stage 5)

Threads:
  * camera thread  (camera.py)  - reads the ESP32-CAM stream, keeps the newest frame
  * worker thread  (here)       - enhancement + YOLO + drawing + JPEG encoding, once per new frame
  * Flask threads               - answer API calls and stream the finished JPEGs to browsers

Browsers never trigger inference: they only receive frames the worker already produced.
Flask's built-in server is for local development only - do not use it for production
and do not expose this app to the internet.
"""
import atexit
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

from alerts import AlertError, AlertManager
from camera import CameraReader
from detection import PersonDetector, draw_detections
from enhancement import DEFAULTS as ENH_DEFAULTS
from enhancement import LowLightEnhancer, estimate_brightness
from evaluate import append_row

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("shadowsense")

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
SNAPSHOT_DIR = ROOT / "snapshots"
EVENTS_FILE = ROOT / "results" / "events.jsonl"

MAX_VIDEO_CLIENTS = 3          # resource limit: simultaneous browser video connections
MIN_FRAMES_TO_RECORD = 10      # need a few frames before a measurement means anything
LOW_LIGHT_LEVEL = 35           # mean grey level below this = "very dark" warning

# -------------------------------------------------------------- settings
# name: (type, allowed range / choices)
SETTINGS_SPEC = {
    "confidence": ("float", (0.10, 0.95)),
    "imgsz": ("choice", (320, 416, 480, 640)),
    "detection_enabled": ("bool", None),
    "gamma": ("float", (0.5, 3.0)),
    "clahe_clip": ("float", (1.0, 8.0)),
    "brightness": ("int", (-50, 100)),
    "contrast": ("float", (0.5, 2.0)),
    "denoise": ("bool", None),
    "strength": ("float", (0.0, 1.0)),
    "cooldown_s": ("int", (1, 3600)),
    "snapshots_enabled": ("bool", None),
    "jpeg_quality": ("int", (40, 95)),
    "camera_url": ("url", None),
}


def validate_settings(data):
    """Return (clean_values, errors). Unknown keys and out-of-range values are rejected."""
    clean, errors = {}, {}
    for key, value in data.items():
        if key not in SETTINGS_SPEC:
            errors[key] = "Unknown setting."
            continue
        kind, rule = SETTINGS_SPEC[key]
        if kind == "bool":
            if isinstance(value, bool):
                clean[key] = value
            else:
                errors[key] = "Must be true or false."
        elif kind in ("float", "int"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors[key] = "Must be a number."
            elif not rule[0] <= value <= rule[1]:
                errors[key] = f"Must be between {rule[0]} and {rule[1]}."
            else:
                clean[key] = int(round(value)) if kind == "int" else float(value)
        elif kind == "choice":
            if value in rule and not isinstance(value, bool):
                clean[key] = value
            else:
                errors[key] = f"Must be one of {list(rule)}."
        elif kind == "url":
            if not isinstance(value, str) or len(value) > 300:
                errors[key] = "Must be text (max 300 characters)."
            elif value.strip() and not value.strip().lower().startswith(("http://", "https://")):
                errors[key] = "Must start with http:// or https:// (or be empty)."
            else:
                clean[key] = value.strip()
    return clean, errors


class Settings:
    def __init__(self, initial):
        self._lock = threading.Lock()
        self._values = dict(initial)

    def snapshot(self):
        with self._lock:
            return dict(self._values)

    def update(self, values):
        with self._lock:
            self._values.update(values)


# ----------------------------------------------------------- shared state
class ModeStats:
    """Running measurements for one video mode (original / enhanced)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.frames = 0
        self.seconds = 0.0
        self.enhance_ms = 0.0
        self.inference_ms = 0.0
        self.detections = 0
        self.conf_sum = 0.0
        self.since = datetime.now().isoformat(timespec="seconds")

    def add(self, dt, enhance_ms, inference_ms, detections):
        self.frames += 1
        self.seconds += dt
        self.enhance_ms += enhance_ms
        self.inference_ms += inference_ms
        self.detections += len(detections)
        self.conf_sum += sum(d["confidence"] for d in detections)

    def summary(self):
        n = self.frames
        return {
            "frames": n,
            "fps": round(n / self.seconds, 2) if self.seconds > 0 else None,
            "avg_enhance_ms": round(self.enhance_ms / n, 1) if n else None,
            "avg_inference_ms": round(self.inference_ms / n, 1) if n else None,
            "avg_confidence": round(self.conf_sum / self.detections, 3) if self.detections else None,
            "detections": self.detections,
            "since": self.since,
        }


class State:
    def __init__(self):
        self.running = False
        self.mode = "original"
        self.cond = threading.Condition()
        self.latest_jpeg = None
        self.seq = 0
        self.fps = 0.0
        self.enhance_ms = 0.0
        self.inference_ms = 0.0
        self.persons_now = 0
        self.last_confidence = None
        self.brightness = None
        self.worker_error = None
        self.stats = {"original": ModeStats(), "enhanced": ModeStats()}


# ------------------------------------------------------------ components
settings = Settings({
    "confidence": 0.4, "imgsz": 640, "detection_enabled": True,
    **ENH_DEFAULTS,
    "cooldown_s": 10, "snapshots_enabled": False, "jpeg_quality": 80,
    "camera_url": os.environ.get("ESP32CAM_URL", "").strip(),
})
state = State()
camera = CameraReader(settings.snapshot()["camera_url"])
detector = PersonDetector()
enhancer = LowLightEnhancer()
alerts = AlertManager(SNAPSHOT_DIR, EVENTS_FILE, cooldown_s=settings.snapshot()["cooldown_s"],
                      snapshots_enabled=settings.snapshot()["snapshots_enabled"])
shutdown_evt = threading.Event()
video_slots = threading.BoundedSemaphore(MAX_VIDEO_CLIENTS)
_placeholder_cache = {}


def publish(jpeg):
    """Hand a finished JPEG (or None = 'no picture') to all video clients."""
    with state.cond:
        state.latest_jpeg = jpeg
        state.seq += 1
        state.cond.notify_all()


def placeholder_jpeg(text):
    if text not in _placeholder_cache:
        img = np.full((480, 640, 3), (26, 11, 5), dtype=np.uint8)  # dark navy (BGR)
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.putText(img, text, (max(10, (640 - tw) // 2), 245), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 229, 34), 2, cv2.LINE_AA)
        _placeholder_cache[text] = cv2.imencode(".jpg", img)[1].tobytes()
    return _placeholder_cache[text]


def placeholder_text():
    if not state.running:
        return "Processing stopped"
    return {
        "not_configured": "Camera URL not set",
        "stopped": "Camera stopped",
        "connecting": "Connecting to camera...",
        "stalled": "Camera stream stalled",
        "disconnected": "Camera disconnected",
    }.get(camera.status()["state"], "Waiting for video...")


# ----------------------------------------------------------------- worker
def worker_loop():
    last_fid, last_time = -1, None
    while not shutdown_evt.is_set():
        try:
            if not state.running:
                last_time = None
                time.sleep(0.1)
                continue

            frame, fid, ts = camera.get_latest()
            if frame is None or time.time() - ts > 3.0:
                if state.latest_jpeg is not None:
                    publish(None)
                last_time, last_fid = None, -1
                state.persons_now, state.fps = 0, 0.0
                time.sleep(0.1)
                continue
            if fid == last_fid:
                time.sleep(0.005)
                continue
            last_fid = fid

            cfg = settings.snapshot()
            mode = state.mode
            state.brightness = round(estimate_brightness(frame), 1)

            enhance_ms = 0.0
            view = frame
            if mode == "enhanced":
                t0 = time.perf_counter()
                view = enhancer.apply(frame, **{k: cfg[k] for k in ENH_DEFAULTS})
                enhance_ms = (time.perf_counter() - t0) * 1000.0

            detections, inference_ms = [], 0.0
            ran_detection = cfg["detection_enabled"] and detector.state == "ready"
            if ran_detection:
                detections, inference_ms = detector.detect(view, cfg["confidence"], cfg["imgsz"])
                draw_detections(view, detections)

            ok, buf = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, cfg["jpeg_quality"]])
            if not ok:
                continue
            jpeg = buf.tobytes()

            now = time.time()
            if last_time is not None:
                dt = min(now - last_time, 2.0)
                if dt > 0:
                    inst = 1.0 / dt
                    state.fps = inst if state.fps == 0 else 0.8 * state.fps + 0.2 * inst
                if ran_detection:
                    state.stats[mode].add(dt, enhance_ms, inference_ms, detections)
            last_time = now

            state.enhance_ms, state.inference_ms = enhance_ms, inference_ms
            state.persons_now = len(detections)
            state.last_confidence = max((d["confidence"] for d in detections), default=None)
            state.worker_error = None
            publish(jpeg)

            if detections:
                alerts.handle_detection(detections, mode, jpeg)
        except Exception as exc:  # keep the worker alive whatever happens
            state.worker_error = str(exc)
            log.exception("Processing error")
            time.sleep(0.5)


worker_thread = threading.Thread(target=worker_loop, name="worker", daemon=True)


def start_processing():
    state.running = True
    camera.start()
    if detector.state in ("unloaded", "error"):
        threading.Thread(target=detector.load, name="model-loader", daemon=True).start()


def stop_processing():
    state.running = False
    camera.stop()
    state.persons_now, state.fps = 0, 0.0
    publish(None)


def shutdown_all():
    if shutdown_evt.is_set():
        return
    shutdown_evt.set()
    with state.cond:
        state.cond.notify_all()
    camera.stop()
    log.info("ShadowSense stopped cleanly.")


atexit.register(shutdown_all)

# ------------------------------------------------------------------ Flask
app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # requests are small JSON documents only
app.json.sort_keys = False


def body_json():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def error(message, status):
    return jsonify({"error": message}), status


@app.errorhandler(404)
def not_found(_):
    return error("Not found.", 404)


@app.errorhandler(405)
def bad_method(_):
    return error("Method not allowed.", 405)


@app.errorhandler(413)
def too_large(_):
    return error("Request too large.", 413)


@app.errorhandler(500)
def server_error(_):
    return error("Internal server error.", 500)


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/api/status")
def api_status():
    cfg = settings.snapshot()
    ai_state = "disabled" if not cfg["detection_enabled"] else detector.state
    brightness = state.brightness
    return jsonify({
        "camera": camera.status(),
        "ai": {"state": ai_state, "error": detector.error, "model": detector.model_name,
               "device": detector.device, "detection_enabled": cfg["detection_enabled"]},
        "processing": {
            "running": state.running, "mode": state.mode, "fps": round(state.fps, 1),
            "enhance_ms": round(state.enhance_ms, 1), "inference_ms": round(state.inference_ms, 1),
            "latency_ms": round(state.enhance_ms + state.inference_ms, 1),
            "persons_now": state.persons_now, "last_confidence": state.last_confidence,
            "scene_brightness": brightness,
            "very_dark": brightness is not None and brightness < LOW_LIGHT_LEVEL,
            "error": state.worker_error,
        },
        "events": {"total": alerts.total_events},
        "server_time": datetime.now().isoformat(timespec="seconds"),
    })


@app.get("/api/video_feed")
def api_video_feed():
    if not video_slots.acquire(blocking=False):
        return error(f"Too many viewers (max {MAX_VIDEO_CLIENTS}).", 503)

    def generate():
        last_seq = -1
        try:
            while not shutdown_evt.is_set():
                with state.cond:
                    state.cond.wait_for(lambda: state.seq != last_seq or shutdown_evt.is_set(), timeout=1.0)
                    jpeg, seq = state.latest_jpeg, state.seq
                if shutdown_evt.is_set():
                    break
                if seq == last_seq and jpeg is not None:
                    continue  # nothing new
                last_seq = seq
                data = jpeg if jpeg is not None else placeholder_jpeg(placeholder_text())
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
        finally:
            video_slots.release()

    resp = Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/events")
def api_events():
    try:
        limit = int(request.args.get("limit", 50))
    except ValueError:
        return error("limit must be a whole number.", 400)
    return jsonify({"events": alerts.list_events(max(1, min(limit, 500))), "total": alerts.total_events})


@app.delete("/api/events")
def api_events_clear():
    try:
        return jsonify({"deleted": alerts.clear_events()})
    except AlertError as exc:
        return error(str(exc), 500)


@app.get("/api/settings")
def api_settings_get():
    limits = {k: {"type": t, "range": list(r) if r else None} for k, (t, r) in SETTINGS_SPEC.items()}
    return jsonify({"settings": settings.snapshot(), "limits": limits})


@app.post("/api/settings")
def api_settings_post():
    data = body_json()
    if not data:
        return error("Send a JSON object with the settings to change.", 400)
    clean, errors = validate_settings(data)
    if errors:
        return jsonify({"error": "Some settings are invalid.", "details": errors}), 400
    old_url = settings.snapshot()["camera_url"]
    settings.update(clean)
    alerts.configure(cooldown_s=clean.get("cooldown_s"), snapshots_enabled=clean.get("snapshots_enabled"))
    if "camera_url" in clean and clean["camera_url"] != old_url:
        camera.set_url(clean["camera_url"])
    return jsonify({"settings": settings.snapshot()})


@app.post("/api/mode")
def api_mode():
    data = body_json() or {}
    mode = data.get("mode")
    if mode not in ("original", "enhanced"):
        return error("mode must be 'original' or 'enhanced'.", 400)
    state.mode = mode
    return jsonify({"mode": mode})


@app.post("/api/control")
def api_control():
    action = (body_json() or {}).get("action")
    if action == "start":
        start_processing()
    elif action == "stop":
        stop_processing()
    elif action == "reload_model":
        if detector.state == "loading":
            return error("The model is already loading.", 409)
        threading.Thread(target=detector.load, name="model-loader", daemon=True).start()
    else:
        return error("action must be 'start', 'stop' or 'reload_model'.", 400)
    return jsonify({"running": state.running})


@app.post("/api/snapshot")
def api_snapshot():
    jpeg = state.latest_jpeg
    if jpeg is None:
        return error("There is no live video frame to save.", 409)
    try:
        return jsonify({"snapshot": alerts.save_snapshot(jpeg, "manual")}), 201
    except AlertError as exc:
        return error(str(exc), 500)


@app.get("/api/snapshots")
def api_snapshots():
    return jsonify({"snapshots": alerts.list_snapshots()})


@app.get("/api/snapshots/<name>")
def api_snapshot_file(name):
    path = alerts.snapshot_path(name)
    if path is None:
        return error("Snapshot not found.", 404)
    return send_from_directory(alerts.snapshot_dir, path.name, mimetype="image/jpeg")


@app.delete("/api/snapshots")
def api_snapshots_clear():
    return jsonify({"deleted": alerts.clear_snapshots()})


@app.get("/api/performance")
def api_performance():
    return jsonify({m: s.summary() for m, s in state.stats.items()})


@app.post("/api/performance/record")
def api_performance_record():
    data = body_json() or {}
    mode = data.get("mode", state.mode)
    notes = data.get("notes", "")
    if mode not in state.stats:
        return error("mode must be 'original' or 'enhanced'.", 400)
    if not isinstance(notes, str) or len(notes) > 200:
        return error("notes must be text up to 200 characters.", 400)
    summary = state.stats[mode].summary()
    if summary["frames"] < MIN_FRAMES_TO_RECORD:
        return error(f"Only {summary['frames']} measured frames so far; need at least {MIN_FRAMES_TO_RECORD}. "
                     "Measurements are only taken while the camera is connected and the AI model is ready.", 409)
    cfg = settings.snapshot()
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"), "source": "live", "mode": mode,
        "samples": summary["frames"], "fps": summary["fps"], "avg_enhance_ms": summary["avg_enhance_ms"],
        "avg_inference_ms": summary["avg_inference_ms"], "avg_confidence": summary["avg_confidence"] or "",
        "detections": summary["detections"],
        "notes": notes or f"conf={cfg['confidence']} imgsz={cfg['imgsz']}",
    }
    try:
        append_row(row)
    except OSError as exc:
        return error(f"Could not write the CSV file: {exc}", 500)
    return jsonify({"recorded": row}), 201


@app.post("/api/performance/reset")
def api_performance_reset():
    mode = (body_json() or {}).get("mode", "all")
    if mode == "all":
        for s in state.stats.values():
            s.reset()
    elif mode in state.stats:
        state.stats[mode].reset()
    else:
        return error("mode must be 'original', 'enhanced' or 'all'.", 400)
    return jsonify({m: s.summary() for m, s in state.stats.items()})


# ------------------------------------------------------------------- main
def main():
    host = os.environ.get("HOST", "127.0.0.1")  # localhost only by default (privacy)
    port = int(os.environ.get("PORT", "5000"))
    worker_thread.start()
    if os.environ.get("AUTOSTART", "1") != "0":
        start_processing()
    log.info("Dashboard: http://%s:%d   |   camera URL: %s", host, port, settings.snapshot()["camera_url"] or "(not set)")
    try:
        app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)
    finally:
        shutdown_all()


if __name__ == "__main__":
    main()

"""YOLO person detection. COCO class 0 is person."""
from __future__ import annotations

import os
from pathlib import Path

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("SHADOWSENSE_MODEL", str(BASE_DIR / "yolo11n.pt")))
CONFIDENCE = float(os.getenv("SHADOWSENSE_CONFIDENCE", "0.40"))

_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists() and str(MODEL_PATH) != "yolo11n.pt":
            raise FileNotFoundError(f"YOLO weights not found: {MODEL_PATH}")
        _model = YOLO(str(MODEL_PATH))
        print(f"[detection] Loaded model: {MODEL_PATH}")
    return _model


def detect_people(frame, confidence: float = CONFIDENCE):
    """Return an annotated frame and person detections (xyxy pixel boxes)."""
    if frame is None:
        raise ValueError("detect_people received an empty frame")
    result = get_model().predict(
        source=frame, conf=confidence, classes=[0], verbose=False
    )[0]
    annotated = result.plot()
    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            detections.append({
                "class": "person",
                "confidence": round(float(box.conf.item()), 4),
                "bbox": [round(float(v), 1) for v in box.xyxy[0].tolist()],
            })
    return annotated, detections

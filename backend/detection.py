"""
detection.py - YOLO person detection (Stage 3)

Uses a nano YOLO model (default: YOLO11n, COCO weights) on the CPU and keeps
ONLY the "person" class (COCO id 0). Nothing here identifies who a person is.

Licensing: Ultralytics YOLO11 and its pretrained weights are released under
AGPL-3.0 (an Enterprise licence exists for closed-source commercial use).
Fine for learning and personal projects; read the licence before distributing.
Weights: auto-downloaded on the first run (needs internet once) from
https://github.com/ultralytics/assets/releases  - or download yolo11n.pt by hand
and put it in the backend folder (or set YOLO_MODEL to its full path).
"""
import logging
import os
import threading
import time
from pathlib import Path

import cv2

log = logging.getLogger("shadowsense.detection")

BASE_DIR = Path(__file__).resolve().parent
PERSON_CLASS_ID = 0  # COCO


class PersonDetector:
    def __init__(self, model_path=None, device="cpu"):
        self.model_path = model_path or os.environ.get("YOLO_MODEL") or str(BASE_DIR / "yolo11n.pt")
        self.device = device
        self.state = "unloaded"  # unloaded | loading | ready | error
        self.error = None
        self._model = None
        self._load_lock = threading.Lock()

    @property
    def model_name(self):
        return Path(self.model_path).name

    def load(self):
        """Load the model (downloads weights on first use). Safe to call again to retry."""
        with self._load_lock:
            self.state, self.error = "loading", None
            try:
                try:
                    from ultralytics import YOLO
                except ImportError:
                    raise RuntimeError(
                        "The 'ultralytics' package is not installed. Run: pip install -r requirements.txt"
                    )
                model = YOLO(self.model_path)
                names = getattr(model, "names", {}) or {}
                if names.get(PERSON_CLASS_ID) != "person":
                    raise RuntimeError(
                        "This model does not have 'person' as class 0. Use a COCO-trained model such as yolo11n.pt."
                    )
                # Warm-up so the first real frame is not slow.
                import numpy as np
                model.predict(np.zeros((64, 64, 3), dtype="uint8"), imgsz=64, device=self.device, verbose=False)
                self._model = model
                self.state = "ready"
                log.info("YOLO model ready: %s on %s", self.model_path, self.device)
            except Exception as exc:
                self._model = None
                self.state = "error"
                self.error = str(exc)
                if "ultralytics' package" not in self.error:
                    self.error += (f". If the download failed, get yolo11n.pt manually "
                                   f"and place it at {self.model_path}")
                log.error("Model load failed: %s", exc)
        return self.state == "ready"

    def detect(self, frame, conf=0.4, imgsz=640):
        """
        Run inference on a BGR frame.
        Returns (detections, inference_ms). Each detection is
        {"bbox": [x1, y1, x2, y2], "confidence": 0..1}.
        Returns ([], 0.0) when the model is not ready - never fake detections.
        """
        if self.state != "ready" or self._model is None:
            return [], 0.0
        t0 = time.perf_counter()
        try:
            result = self._model.predict(
                frame, classes=[PERSON_CLASS_ID], conf=float(conf), imgsz=int(imgsz),
                device=self.device, verbose=False,
            )[0]
            detections = []
            for box in result.boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                detections.append({"bbox": [x1, y1, x2, y2], "confidence": round(float(box.conf[0]), 3)})
        except Exception as exc:
            self.state, self.error = "error", f"Inference failed: {exc}"
            log.error("Inference failed: %s", exc)
            return [], 0.0
        return detections, (time.perf_counter() - t0) * 1000.0


def draw_detections(frame, detections):
    """Draw boxes with 'Person NN%' labels on the frame (in place) and return it."""
    color = (255, 229, 34)  # cyan-ish, BGR
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"Person {det['confidence'] * 100:.0f}%"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, y1 - th - base - 4)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + base + 4), color, -1)
        cv2.putText(frame, label, (x1 + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return frame

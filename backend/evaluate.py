"""Run Ultralytics validation on the location-held-out test split and save metrics."""
from __future__ import annotations
import argparse
import csv
import os
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from detection import MODEL_PATH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "dataset" / "data.yaml"))
    parser.add_argument("--weights", default=str(MODEL_PATH))
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001, help="Low validation confidence threshold")
    args = parser.parse_args()

    from ultralytics import YOLO
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset YAML not found: {data_path}")
    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}")

    model = YOLO(str(weights))
    metrics = model.val(data=str(data_path), split=args.split, imgsz=args.imgsz, conf=args.conf, plots=True)
    box = metrics.box
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "weights": str(weights), "split": args.split,
        "precision": float(box.mp), "recall": float(box.mr),
        "map50": float(box.map50), "map50_95": float(box.map),
        "confidence_threshold": args.conf,
    }
    out = ROOT / "results" / "evaluation_metrics.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out.exists() or out.stat().st_size == 0
    with out.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if write_header: writer.writeheader()
        writer.writerow(row)
    print("Evaluation saved:", out)
    for key in ("precision", "recall", "map50", "map50_95"):
        print(f"{key}: {row[key]:.4f}")
    print("NOTE: This is standard dataset validation, not recall-at-fixed-false-alarm-rate. That project metric requires per-image predictions and negative-image false-alarm calibration on a held-out location.")

if __name__ == "__main__":
    main()

"""Calibrate a confidence threshold on validation negatives, then report test recall at that FAR.

Use a validation split from training locations for threshold calibration and a test split
from a completely unseen location for final reporting. YOLO-format labels, class 0=person.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import yaml
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def resolve_split(data_file: Path, split: str):
    cfg = yaml.safe_load(data_file.read_text(encoding="utf-8"))
    base = Path(cfg.get("path", data_file.parent))
    if not base.is_absolute():
        base = (data_file.parent / base).resolve()
    value = cfg[split]
    p = Path(value)
    return p if p.is_absolute() else (base / p).resolve()


def list_images(path: Path):
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if path.is_file() and path.suffix.lower() == ".txt":
        return [Path(line.strip()) for line in path.read_text().splitlines() if line.strip()]
    if path.is_file():
        return [path]
    raise FileNotFoundError(f"Split path does not exist: {path}")


def label_path(image: Path):
    # Standard YOLO dataset convention: images/... -> labels/... with .txt suffix.
    parts = list(image.parts)
    for i, part in enumerate(parts):
        if part == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")


def read_gt(image: Path, width: int, height: int):
    path = label_path(image)
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        vals = line.split()
        if len(vals) != 5 or int(float(vals[0])) != 0:
            continue
        _, xc, yc, w, h = map(float, vals)
        boxes.append([(xc-w/2)*width, (yc-h/2)*height, (xc+w/2)*width, (yc+h/2)*height])
    return boxes


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def collect(model, images, imgsz):
    rows = []
    for image_path in images:
        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"Skipping unreadable image: {image_path}")
            continue
        h, w = frame.shape[:2]
        gt = read_gt(image_path, w, h)
        pred = model.predict(frame, imgsz=imgsz, conf=0.001, classes=[0], verbose=False)[0]
        detections = []
        if pred.boxes is not None:
            for box in pred.boxes:
                detections.append((float(box.conf.item()), [float(v) for v in box.xyxy[0].tolist()]))
        rows.append({"image": str(image_path), "gt": gt, "pred": detections})
    return rows


def far_at_threshold(rows, threshold):
    negatives = [r for r in rows if not r["gt"]]
    if not negatives:
        raise ValueError("Validation split has no negative (person-free) images for FAR calibration.")
    false_images = sum(any(conf >= threshold for conf, _ in r["pred"]) for r in negatives)
    return false_images / len(negatives)


def recall_at_threshold(rows, threshold, iou_threshold=0.5):
    total_gt = 0
    true_positive = 0
    for row in rows:
        gt = row["gt"]
        total_gt += len(gt)
        preds = sorted((p for p in row["pred"] if p[0] >= threshold), key=lambda p: p[0], reverse=True)
        matched = set()
        for _, pred_box in preds:
            best_iou, best_idx = 0.0, None
            for idx, gt_box in enumerate(gt):
                if idx in matched:
                    continue
                score = iou(pred_box, gt_box)
                if score > best_iou:
                    best_iou, best_idx = score, idx
            if best_idx is not None and best_iou >= iou_threshold:
                matched.add(best_idx)
        true_positive += len(matched)
    return true_positive / total_gt if total_gt else 0.0, total_gt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "dataset" / "data.yaml"))
    parser.add_argument("--weights", default=str(ROOT / "yolo11n.pt"))
    parser.add_argument("--target-far", type=float, default=0.05, help="Maximum false-alarm fraction among negative validation images")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    if not 0 <= args.target_far <= 1:
        raise SystemExit("--target-far must be between 0 and 1")
    data_file, weights = Path(args.data).resolve(), Path(args.weights).resolve()
    if not data_file.exists() or not weights.exists():
        raise SystemExit("Dataset YAML or model weights not found.")
    val_images = list_images(resolve_split(data_file, "val"))
    test_images = list_images(resolve_split(data_file, "test"))
    if not val_images or not test_images:
        raise SystemExit("Both validation and test splits must contain images.")
    model = YOLO(str(weights))
    print(f"Collecting validation predictions ({len(val_images)} images)...")
    val_rows = collect(model, val_images, args.imgsz)
    print(f"Collecting held-out test predictions ({len(test_images)} images)...")
    test_rows = collect(model, test_images, args.imgsz)

    candidates = sorted({0.001, 1.0, *(conf for row in val_rows for conf, _ in row["pred"])})
    valid_thresholds = [(far_at_threshold(val_rows, t), t) for t in candidates]
    eligible = [(far, t) for far, t in valid_thresholds if far <= args.target_far]
    if not eligible:
        threshold = 1.0
    else:
        # Lowest confidence threshold that stays within the target validation FAR.
        threshold = min(eligible, key=lambda pair: pair[1])[1]
    achieved_val_far = far_at_threshold(val_rows, threshold)
    test_recall, gt_count = recall_at_threshold(test_rows, threshold)
    test_negatives = [r for r in test_rows if not r["gt"]]
    test_far = far_at_threshold(test_rows, threshold) if test_negatives else float("nan")

    out = ROOT / "results" / "fixed_far_evaluation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "weights": str(weights),
           "target_validation_far": args.target_far, "confidence_threshold": threshold,
           "validation_far": achieved_val_far, "test_recall": test_recall,
           "test_false_alarm_rate": test_far, "test_ground_truth_person_boxes": gt_count,
           "test_images": len(test_rows)}
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if out.stat().st_size == 0: writer.writeheader()
        writer.writerow(row)
    print("\nFixed-FAR evaluation (test split must be an unseen location)")
    for key, value in row.items(): print(f"{key}: {value}")
    print("Saved:", out)
    if not test_negatives:
        print("WARNING: Test split has no negative images; test false-alarm rate cannot be calculated.")

if __name__ == "__main__":
    main()

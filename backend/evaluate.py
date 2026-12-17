"""
evaluate.py - performance comparison: original vs enhanced (Stage 8)

Two ways to produce rows in results/performance_comparison.csv. Only measured
numbers are ever written - nothing is invented.

1) Dataset evaluation (gives precision / recall / F1). From the backend folder:
       python evaluate.py --images ../dataset/images --labels ../dataset/labels
   Needs images plus YOLO-format label files with the same file names (see
   dataset/README.md). Each image is run through BOTH modes.

2) Live measurement (FPS, latency, confidence) from the dashboard's
   "Record to CSV" button. Live rows have no precision/recall because a live
   stream has no ground truth, so those columns stay empty.
"""
import argparse
import csv
import threading
from datetime import datetime
from pathlib import Path

import cv2

from detection import PersonDetector
from enhancement import DEFAULTS, LowLightEnhancer

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "results" / "performance_comparison.csv"
CSV_HEADERS = [
    "timestamp", "source", "mode", "samples", "fps", "avg_enhance_ms", "avg_inference_ms",
    "avg_confidence", "detections", "tp", "fp", "fn", "precision", "recall", "f1", "notes",
]
_csv_lock = threading.Lock()


def append_row(row, csv_path=CSV_PATH):
    """Append one measured row (writes the header first if the file is empty)."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with _csv_lock:
        need_header = (not csv_path.exists()) or csv_path.stat().st_size == 0
        with csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_HEADERS, extrasaction="ignore")
            if need_header:
                writer.writeheader()
            writer.writerow({key: row.get(key, "") for key in CSV_HEADERS})


# ----------------------------------------------------------- matching logic
def load_labels(label_path, person_class, width, height):
    """Read YOLO-format labels ('class cx cy w h', normalised) -> pixel boxes of the person class."""
    boxes = []
    for line in Path(label_path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5 or int(float(parts[0])) != person_class:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        boxes.append([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
    return boxes


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(detections, truth, iou_threshold=0.5):
    """Greedy matching, highest confidence first. Returns (tp, fp, fn)."""
    unmatched = list(truth)
    tp = 0
    for det in sorted(detections, key=lambda d: d["confidence"], reverse=True):
        best, best_iou = None, iou_threshold
        for gt in unmatched:
            value = iou(det["bbox"], gt)
            if value >= best_iou:
                best, best_iou = gt, value
        if best is not None:
            unmatched.remove(best)
            tp += 1
    return tp, len(detections) - tp, len(unmatched)


def ratio(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else ""


# ------------------------------------------------------------------- main
def run(args):
    images_dir, labels_dir = Path(args.images), Path(args.labels)
    image_files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    samples = []
    skipped = 0
    for path in image_files:
        label = labels_dir / (path.stem + ".txt")
        if label.exists():
            samples.append((path, label))
        else:
            skipped += 1
    if skipped:
        print(f"Warning: {skipped} image(s) skipped because they have no label file (use an empty .txt for 'no person').")
    if not samples:
        raise SystemExit("No labelled images found. See dataset/README.md.")

    detector = PersonDetector()
    if not detector.load():
        raise SystemExit(f"Model problem: {detector.error}")
    enhancer = LowLightEnhancer()
    params = {k: getattr(args, k) for k in DEFAULTS}

    first = cv2.imread(str(samples[0][0]))
    detector.detect(first, args.conf, args.imgsz)  # warm-up, not measured

    stats = {m: dict(enh=0.0, inf=0.0, conf=0.0, dets=0, tp=0, fp=0, fn=0) for m in ("original", "enhanced")}
    for index, (img_path, label_path) in enumerate(samples, 1):
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Warning: cannot read {img_path.name}, skipped")
            continue
        height, width = image.shape[:2]
        truth = load_labels(label_path, args.person_class_id, width, height)
        for mode in ("original", "enhanced"):
            s = stats[mode]
            view = image
            if mode == "enhanced":
                import time
                t0 = time.perf_counter()
                view = enhancer.apply(image, **params)
                s["enh"] += (time.perf_counter() - t0) * 1000
            dets, inf_ms = detector.detect(view, args.conf, args.imgsz)
            tp, fp, fn = match(dets, truth, args.iou)
            s["inf"] += inf_ms
            s["dets"] += len(dets)
            s["conf"] += sum(d["confidence"] for d in dets)
            s["tp"] += tp
            s["fp"] += fp
            s["fn"] += fn
        print(f"[{index}/{len(samples)}] {img_path.name}")

    n = len(samples)
    stamp = datetime.now().isoformat(timespec="seconds")
    print("\nmode      precision  recall  f1     fps    inference_ms")
    for mode, s in stats.items():
        precision = s["tp"] / (s["tp"] + s["fp"]) if (s["tp"] + s["fp"]) else None
        recall = s["tp"] / (s["tp"] + s["fn"]) if (s["tp"] + s["fn"]) else None
        f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
        total_ms = s["enh"] + s["inf"]
        row = {
            "timestamp": stamp, "source": "dataset", "mode": mode, "samples": n,
            "fps": round(n / (total_ms / 1000), 2) if total_ms else "",
            "avg_enhance_ms": round(s["enh"] / n, 1), "avg_inference_ms": round(s["inf"] / n, 1),
            "avg_confidence": ratio(s["conf"], s["dets"]), "detections": s["dets"],
            "tp": s["tp"], "fp": s["fp"], "fn": s["fn"],
            "precision": "" if precision is None else round(precision, 4),
            "recall": "" if recall is None else round(recall, 4),
            "f1": "" if f1 is None else round(f1, 4),
            "notes": args.notes or f"conf={args.conf} iou={args.iou} imgsz={args.imgsz}",
        }
        append_row(row)
        print(f"{mode:<9} {row['precision']!s:<10} {row['recall']!s:<7} {row['f1']!s:<6} {row['fps']!s:<6} {row['avg_inference_ms']}")
    print(f"\nAppended 2 rows to {CSV_PATH}")


def parse_args():
    p = argparse.ArgumentParser(description="Compare person detection on original vs enhanced images.")
    p.add_argument("--images", default=str(ROOT / "dataset" / "images"))
    p.add_argument("--labels", default=str(ROOT / "dataset" / "labels"))
    p.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    p.add_argument("--iou", type=float, default=0.5, help="IoU needed to count a detection as correct")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--person-class-id", type=int, default=0, help="class id used for 'person' in your label files")
    p.add_argument("--notes", default="")
    for key, value in DEFAULTS.items():
        if isinstance(value, bool):
            p.add_argument(f"--{key}", action="store_true", default=value)
        else:
            p.add_argument(f"--{key}", type=type(value), default=value)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

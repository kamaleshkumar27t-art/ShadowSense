"""Fine-tune YOLO11n on the annotated ShadowSense person dataset."""
from pathlib import Path
import argparse
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "dataset" / "data.yaml"))
    parser.add_argument("--weights", default=str(ROOT / "yolo11n.pt"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if not Path(args.data).exists():
        raise SystemExit(f"Dataset config missing: {args.data}")
    model = YOLO(args.weights)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                project=str(ROOT / "runs"), name="shadowsense_yolo11n", exist_ok=True)
    print("Training complete. Best weights are normally at runs/shadowsense_yolo11n/weights/best.pt")
    print("Copy the resulting best.pt to the project root or set SHADOWSENSE_MODEL to its path.")

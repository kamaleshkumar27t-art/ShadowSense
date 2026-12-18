# ShadowSense – Adaptive Night-Time Person Detection

ShadowSense is a prototype night-time person-detection system. An AI Thinker ESP32-CAM streams MJPEG video over Wi-Fi to a laptop. The laptop applies optional low-light enhancement, runs pretrained/fine-tuned Ultralytics YOLO person detection, and serves an annotated live feed and event snapshots through Flask.

> **Current limitation:** this repository contains implementation scaffolding, not proof that the full system is working. The camera firmware must be configured and uploaded, the stream must be tested from Python, and the dataset must be collected and labelled before training or performance claims are valid.

## Architecture

`ESP32-CAM → Wi-Fi MJPEG → Python/OpenCV → CLAHE/gamma enhancement → YOLO11n person detection → Flask API + dashboard + snapshots`

AI inference runs on the laptop; the ESP32-CAM is the image-capture/streaming device.

## Project layout

- `esp32cam/esp32cam_stream/esp32cam_stream.ino` – AI Thinker camera firmware.
- `backend/camera.py` – MJPEG HTTP client.
- `backend/detection.py` – YOLO person-only inference.
- `backend/enhancement.py` – optional CLAHE and gamma enhancement.
- `backend/alerts.py` – cooldown-controlled event snapshots.
- `backend/app.py` – Flask server and MJPEG dashboard feed.
- `backend/train.py` – YOLO fine-tuning entry point.
- `backend/evaluate.py` – standard validation metrics export.
- `backend/evaluate_fixed_far.py` – calibrates confidence on validation negatives and reports recall at a target false-alarm rate on the held-out test location.
- `frontend/` – dashboard assets.
- `dataset/` – YOLO-format images, labels, and dataset YAML.

## 1. Hardware and firmware setup

1. Use an AI Thinker ESP32-CAM with OV2640.
2. Open `esp32cam/esp32cam_stream/esp32cam_stream.ino` in Arduino IDE.
3. Set `WIFI_SSID` and `WIFI_PASSWORD` to the 2.4 GHz network credentials. Do not commit real credentials to GitHub.
4. Select **AI Thinker ESP32-CAM**, the correct COM port, and a suitable partition scheme with camera/PSRAM support.
5. Upload and open Serial Monitor at 115200 baud.
6. Read the IP printed by the board. The URL should be `http://<CAMERA_IP>/stream`.
7. Confirm the stream in a browser. Set the same URL in the environment variable below when running the backend.

The firmware is a starting implementation for the AI Thinker pinout. Confirm it compiles with the installed Arduino-ESP32 core and that PSRAM is enabled on the board.

## 2. Python setup (Windows PowerShell)

Run these commands from the `ShadowSense` project root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

If PowerShell blocks activation, use `Set-ExecutionPolicy -Scope Process Bypass` in that terminal, then activate again. Install a PyTorch build compatible with the laptop's CPU/GPU if the default dependency installation does not provide a working build.

## 3. Configure and run

```powershell
$env:SHADOWSENSE_CAMERA_URL = "http://<CAMERA_IP>/stream"
$env:SHADOWSENSE_ENHANCE = "true"
$env:SHADOWSENSE_CONFIDENCE = "0.40"
python backend/app.py
```

Open `http://127.0.0.1:5000` on the laptop. The status API is `http://127.0.0.1:5000/api/status` and snapshots are listed at `/api/snapshots`.

The camera reader expects an MJPEG stream containing JPEG frames. Only one dashboard video-feed client should be connected during the prototype demo. If the ESP32-CAM changes IP after reboot, update `SHADOWSENSE_CAMERA_URL`.

## 4. Dataset requirements

Collect at least 200 real dusk/night frames from at least three distinct physical locations. Keep location identity in your collection notes and assign complete locations to train/validation/test; do **not** randomly split adjacent frames from the same scene across splits. Include images with no person as negative examples. Annotate only the `person` class using YOLO format:

`class_id x_center y_center width height` (normalized 0–1; class ID `0`).

Place images and matching `.txt` labels in `dataset/images/{train,valid,test}` and `dataset/labels/{train,valid,test}`. Ensure the test location is held out from training and validation. Edit `dataset/data.yaml` if your layout changes. The current dataset folders are intentionally empty placeholders.

## 5. Train and evaluate

Only after the dataset and labels are complete:

```powershell
python backend/train.py --epochs 50 --imgsz 640 --batch 8
```

Find the generated `best.pt` under `runs/shadowsense_yolo11n/weights/`. Copy it to the project root as `best.pt`, or set `SHADOWSENSE_MODEL` to its full path. Then compare the pretrained and fine-tuned weights on the same held-out test location:

```powershell
python backend/evaluate.py --weights yolo11n.pt --split test
python backend/evaluate.py --weights best.pt --split test
```

The standard evaluator writes precision, recall, mAP50 and mAP50-95 to `results/evaluation_metrics.csv`. To evaluate recall at a fixed false-alarm rate, calibrate the confidence threshold on person-free validation images and then evaluate on the entirely held-out test location:

```powershell
python backend/evaluate_fixed_far.py --weights yolo11n.pt --target-far 0.05
python backend/evaluate_fixed_far.py --weights best.pt --target-far 0.05
```

This script reports test recall at IoU 0.5 and test false-alarm fraction among negative images in `results/fixed_far_evaluation.csv`. The test split must represent a location excluded from training and validation. Do not claim improvement until the experiment is actually run.

## 6. Low-light enhancement and alerts

Enhancement is enabled by default (`SHADOWSENSE_ENHANCE=true`). Set it to `false` to compare the unenhanced stream. Snapshot saving occurs when a person is detected, with a default 5-second cooldown; set `SHADOWSENSE_ALERT_COOLDOWN` to change it. Snapshots are written to `snapshots/`.

## 7. Troubleshooting

- **Browser cannot open `/stream`:** check Serial Monitor IP, 2.4 GHz Wi-Fi, power, and firmware upload.
- **Python cannot connect:** ensure the browser stream works first and use the exact current camera IP in `SHADOWSENSE_CAMERA_URL`.
- **Camera resets/disconnects:** use a stable power source and test with one stream client; reduce frame size to QVGA if needed.
- **YOLO weights missing:** keep `yolo11n.pt` in the project root or set `SHADOWSENSE_MODEL`.
- **Dashboard shows offline:** inspect the terminal output from `python backend/app.py` and `/api/status`.

## Safety and evaluation note

This is a prototype, not a certified security system. Night-time performance depends on illumination, camera placement, image quality, training data, and environmental conditions. Evaluate false alarms and missed detections before any real-world use.

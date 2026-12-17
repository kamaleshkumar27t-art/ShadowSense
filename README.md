# ShadowSense: AI-Powered Night Surveillance and Person Detection

*See Beyond the Darkness.*

ShadowSense takes live video from an **ESP32-CAM**, brightens it on your **Windows laptop**, detects **people** with a YOLO model, and shows everything on a web dashboard with an event log, snapshots and a performance comparison.

![Architecture](docs/architecture.png)
![Workflow](docs/workflow.png)

## Read this first: what it can and cannot do

- **Software enhancement is not night vision.** Gamma, CLAHE and contrast make existing detail easier to see, but they cannot recover information the camera never captured. In a very dark room the OV2640 sensor records mostly noise. For dependable results, add some light (a lamp, a dim room light, a street light). An infrared camera plus an IR illuminator would be the real hardware fix; you do not have one, so the MVP does not need it.
- The AI runs on the laptop CPU (no GPU, Jetson or Raspberry Pi needed). Expect roughly 3 to 15 frames per second depending on the laptop and image size.
- Detection is **person detection only**. There is no facial recognition, identity tracking or identification of individuals.
- Everything is processed locally. Nothing is uploaded.

## Project layout

```
ShadowSense/
  esp32cam/esp32cam_stream/esp32cam_stream.ino   camera firmware
  backend/   app.py camera.py detection.py enhancement.py alerts.py evaluate.py requirements.txt
  frontend/  index.html style.css script.js
  dataset/   images/ labels/ README.md           your labelled test set (empty)
  results/   performance_comparison.csv          measured results only (header only at first)
  snapshots/                                      saved pictures (local, git-ignored)
  docs/      architecture.png workflow.png
```

`backend/evaluate.py` is one file beyond the structure you specified. It is the performance comparison module and also writes the CSV for the dashboard.

## Hardware

ESP32-CAM AI Thinker with its camera, the ESP32-CAM-MB USB programmer, a USB **data** cable (many cables are charge-only), and a Windows laptop on the same 2.4 GHz Wi-Fi network as the camera.

## Software licensing and model download

- Detection uses **Ultralytics YOLO11n** (`yolo11n.pt`, trained on COCO, "person" is class 0). Ultralytics code and weights are licensed **AGPL-3.0** (an Enterprise licence exists for closed-source commercial use). That is fine for learning and personal use; read the licence before distributing a product built on it.
- The weights download automatically the first time you start the backend (internet needed once, about 6 MB from the Ultralytics GitHub releases). To do it by hand, download `yolo11n.pt` from https://github.com/ultralytics/assets/releases and place it in the `backend` folder, or set `YOLO_MODEL` to its full path.

---

# Windows setup (PowerShell)

## 1. Check Python

```powershell
python --version
```
Use Python 3.10, 3.11 or 3.12. If the command is not found, install it from https://www.python.org/downloads/ and tick **Add python.exe to PATH**.

## 2. VS Code (optional but recommended)

Install VS Code from https://code.visualstudio.com/ and the **Python** extension, then open the `ShadowSense` folder (File, Open Folder). Use the built-in terminal (Terminal, New Terminal) for the commands below.

## 3. Create and activate a virtual environment

```powershell
cd C:\path\to\ShadowSense
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
If PowerShell refuses to run the script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. You should see `(.venv)` at the start of the prompt.

## 4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```
This installs Flask, OpenCV, NumPy, Pillow and Ultralytics (which brings PyTorch, a large download).

## 5. Upload the ESP32-CAM firmware

1. Install the Arduino IDE 2.x. In File, Preferences, add this to *Additional boards manager URLs*: `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
2. Tools, Board, Boards Manager: install **esp32 by Espressif Systems**.
3. Open `esp32cam\esp32cam_stream\esp32cam_stream.ino` and set `WIFI_SSID` and `WIFI_PASSWORD` near the top.
4. Tools settings: **Board** AI Thinker ESP32-CAM, **PSRAM** Enabled, **Partition Scheme** Huge APP (3MB No OTA/1MB SPIFFS), **Upload Speed** 115200, **Port** the COM port of the programmer.
5. Plug the ESP32-CAM into the ESP32-CAM-MB board, connect it to the laptop with the USB data cable, and click Upload. If the port does not appear, install the CH340 USB driver. If the upload stalls on "Connecting...", hold the **IO0** button on the MB board, tap **RST** on the camera board, release, and retry.

## 6. Find the camera's IP address

Open Tools, Serial Monitor, set **115200 baud**, and press the **RST** button on the board. You will see:

```
Camera ready.
IP address : 192.168.x.y
Stream URL : http://192.168.x.y:81/stream
```
(Your numbers will differ.) You can also find the device in your router's connected-devices list.

## 7. Test the stream (Stage 1)

Open `http://<camera-ip>/` in a browser: you should see the ShadowSense camera status page. To check the video, open `http://<camera-ip>:81/stream` in a browser, confirm you see live video, then **close that tab**. The camera serves one stream client at a time, and the backend needs it.

## 8. Configure the camera URL

```powershell
$env:ESP32CAM_URL = "http://<camera-ip>:81/stream"
```
Replace `<camera-ip>` with the address from step 6. This lasts for the current terminal window. You can also leave it unset and enter the URL in the dashboard under Settings.

## 9. Start the backend

```powershell
cd backend
python app.py
```
The first start downloads the YOLO weights. The log prints `Dashboard: http://127.0.0.1:5000`. Stop with Ctrl+C. Optional environment variables: `PORT`, `HOST` (default `127.0.0.1`, this computer only), `YOLO_MODEL`, `AUTOSTART=0`.

## 10. Open the dashboard

Browse to **http://127.0.0.1:5000**. The frontend is served by Flask, so there is nothing else to run. Camera status and AI status are shown separately at the top right.

## 11. Test live video

The Camera tile should say **Connected** with the frame size, and the feed shows video. If the camera is off or the URL is wrong, the feed shows "Camera disconnected" and a red message explains what to check.

## 12. Test person detection

Walk into the camera's view in a reasonably lit room. A cyan box labelled `Person NN%` appears, **People in view** changes to 1, and an event is added to **Event history**. A person standing still does not create an event every frame; after the cooldown (default 10 s) another event is logged. Lower **Confidence threshold** in Settings if people are missed.

## 13. Test low-light enhancement

Dim the room, then switch **Original / Enhanced** above the feed. Enhanced brightens the picture; tune strength, gamma, CLAHE, brightness and contrast in Settings. The **Scene light** panel shows measured average brightness and warns when the scene is too dark for enhancement to help.

---

# How the project was built (stages)

Each stage has a check you can run yourself. Run the Python checks from the `backend` folder with the virtual environment active.

| Stage | Files | Check |
|---|---|---|
| 1 Firmware and streaming | `esp32cam_stream.ino` | Serial Monitor shows the IP; `http://<ip>:81/stream` shows video |
| 2 Camera connection | `camera.py` | see below |
| 3 YOLO detection | `detection.py` | see below |
| 4 Enhancement | `enhancement.py` | see below |
| 5 Flask API | `app.py` | `curl http://127.0.0.1:5000/api/status` |
| 6 Dashboard | `frontend/*` | the page loads and shows live data |
| 7 Events and snapshots | `alerts.py` | events appear; snapshots land in `snapshots\` |
| 8 Performance | `evaluate.py` | CSV rows appear, see below |
| 9 Full system | everything | steps 11 to 13 above |

**Stage 2** (expect `state: connected` and a frame shape like `(480, 640, 3)`):
```powershell
python -c "import time; from camera import CameraReader; c=CameraReader('http://<camera-ip>:81/stream'); c.start(); time.sleep(5); print(c.status()); f,_,_=c.get_latest(); print(None if f is None else f.shape); c.stop()"
```

**Stage 3** (expect `True None`):
```powershell
python -c "from detection import PersonDetector; d=PersonDetector(); print(d.load(), d.error)"
```

**Stage 4** (saves a before and after image; open both):
```powershell
python -c "import cv2; from enhancement import LowLightEnhancer; im=cv2.imread(r'..\snapshots\your_picture.jpg'); cv2.imwrite(r'..\results\enhanced_test.jpg', LowLightEnhancer().apply(im))"
```

**Stage 8:** see [Performance evaluation](#performance-evaluation).

---

# API reference

| Method and path | Purpose |
|---|---|
| `GET /` | Dashboard |
| `GET /api/status` | Camera, AI and processing status |
| `GET /api/video_feed` | Processed MJPEG video (max 3 viewers) |
| `GET /api/events?limit=50` | Recent detection events, newest first |
| `DELETE /api/events` | Delete the event history |
| `GET /api/settings` | Current settings and their allowed ranges |
| `POST /api/settings` | Change settings (JSON, validated; 400 with details if invalid) |
| `POST /api/mode` | `{"mode": "original"}` or `{"mode": "enhanced"}` |
| `POST /api/control` | `{"action": "start"}`, `"stop"` or `"reload_model"` |
| `POST /api/snapshot` | Save the current frame (409 if there is no video) |
| `GET /api/snapshots`, `GET /api/snapshots/<name>` | List and download snapshots |
| `DELETE /api/snapshots` | Delete all snapshots |
| `GET /api/performance` | Live measurements per mode |
| `POST /api/performance/record` | Append a live measurement to the CSV |
| `POST /api/performance/reset` | Reset live measurements |

Flask's built-in server is for **local development only**. It is not meant for production, and this app should never be exposed to the internet.

---

# Performance evaluation

`results\performance_comparison.csv` contains only a header until you measure something. Columns: `timestamp, source, mode, samples, fps, avg_enhance_ms, avg_inference_ms, avg_confidence, detections, tp, fp, fn, precision, recall, f1, notes`.

- **Live (dashboard, Performance page):** FPS, latency and average confidence per mode. Record one minute in Original, then the same scene in Enhanced. Precision and recall are left empty because live video has no ground truth.
- **Labelled dataset (`evaluate.py`):** gives true/false positives, precision, recall and F1. Follow `dataset\README.md` to build the test set, then:

```powershell
cd backend
python evaluate.py --images ..\dataset\images --labels ..\dataset\labels
```

Higher confidence is not the same as better accuracy. Use precision, recall and F1 on labelled data to decide whether enhancement helps in your scene.

---

# Privacy and safety

- No facial recognition, no identity tracking, no cloud upload. Video is processed locally.
- The backend listens on `127.0.0.1` only by default. Do not forward the camera or backend ports to the internet. The ESP32-CAM has no password on its stream, so keep it on a trusted home network.
- No video is recorded. Snapshots are **off by default**; switch them on in Settings if you want them. Manual snapshots only happen when you press the button.
- Delete everything from the dashboard (Clear event history, Delete all snapshots) or by deleting the files in `snapshots\` and `results\events.jsonl`.
- Snapshots, dataset images and the event log are excluded from Git by `.gitignore`. Only run this where you are allowed to film, and tell people who may be in view.

# Troubleshooting

| Problem | What to try |
|---|---|
| Upload fails or no COM port | Use a data cable, install the CH340 driver, hold IO0 while tapping RST, select the right port |
| Serial Monitor shows "Wi-Fi connection timed out" | Check SSID and password; use a 2.4 GHz network (not 5 GHz); move closer to the router |
| "Camera init failed" | Re-seat the camera ribbon cable, confirm board = AI Thinker ESP32-CAM and PSRAM = Enabled, use a USB port that supplies enough power |
| Dashboard says camera disconnected | Check the URL includes `:81/stream`; make sure no browser tab or other program is already viewing the stream; confirm the laptop and camera share the same network (guest networks often isolate devices) |
| Video is choppy | Lower **Inference image size** to 416 or 320; turn off noise reduction; improve Wi-Fi signal |
| AI status shows an error | Run `pip install -r backend\requirements.txt`; check the internet connection for the first weights download, or place `yolo11n.pt` in `backend\`; then restart the backend |
| People are missed in the dark | Add light first. Then try Enhanced mode and a lower confidence threshold |
| False detections | Raise the confidence threshold |
| `Activate.ps1` is blocked | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Port 5000 in use | `$env:PORT = "5001"` before `python app.py`, then open that port |

# Known limits

- One camera, one stream client at a time (an ESP32-CAM limitation).
- CPU inference only by default; speed depends on your laptop.
- Settings reset to defaults when the backend restarts (set `ESP32CAM_URL` in the environment to keep the camera address).
- The ESP32-CAM stream is unencrypted HTTP.

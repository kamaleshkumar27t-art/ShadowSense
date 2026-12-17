# ShadowSense test dataset

This folder holds a small **labelled test set** used by `backend/evaluate.py` to measure precision, recall and F1 for original versus enhanced video. It is empty on purpose: results must come from your own images, not invented numbers.

```
dataset/
  images/   photo001.jpg, photo002.jpg, ...
  labels/   photo001.txt, photo002.txt, ...   (same file name, .txt)
```

Pictures of people stay on your computer. `.gitignore` keeps `images/` and `labels/` out of Git.

## 1. Collect images

Capture frames from your own ESP32-CAM in the conditions you care about:

- Run the dashboard and press **Take snapshot** while someone walks through the view (these are saved in `snapshots/`; copy the ones you want here).
- Include **dark, dim and normal-light** scenes, and different distances and poses.
- Include **empty scenes** (no person). They measure false alarms.
- Use only people who agree to be photographed, and aim for 50 to 100 images or more. Small sets give noisy numbers.

Snapshots saved by the dashboard have boxes drawn on them. For evaluation use clean frames: switch off detection in Settings before capturing, or grab frames another way.

## 2. Label them

Draw a box around every person in each image with a **local** annotation tool (for example LabelImg or CVAT running on your own computer) and export in **YOLO format**. Prefer local tools so the pictures are not uploaded anywhere.

Each label file has one line per person:

```
0 0.512 0.430 0.210 0.620
class cx cy width height      (all positions and sizes are fractions of the image, 0 to 1)
```

- Class `0` means person. If your tool uses another number, pass `--person-class-id N` to `evaluate.py`.
- An image with **no people** needs an **empty** `.txt` file. An image with no `.txt` file is skipped (and a warning is printed), because "not labelled" and "no person" are different things.

## 3. Run the evaluation

From the `backend` folder, with the virtual environment active:

```powershell
python evaluate.py --images ..\dataset\images --labels ..\dataset\labels
```

Useful options: `--conf 0.4` (confidence threshold), `--iou 0.5` (how well a box must overlap the label to count), `--imgsz 640`, and the enhancement settings `--gamma`, `--clahe_clip`, `--brightness`, `--contrast`, `--strength`, `--denoise`.

Every image is processed in **original** and **enhanced** form. Two rows are appended to `results/performance_comparison.csv`.

## 4. Read the results

- **TP** (true positive): a detected box that overlaps a labelled person.
- **FP** (false positive): a detected box with no matching person.
- **FN** (false negative): a labelled person the model missed.
- **Precision** = TP / (TP + FP): how many alarms were real.
- **Recall** = TP / (TP + FN): how many people were found.
- **F1** = the balance of the two: 2 x precision x recall / (precision + recall).

Precision and recall depend on the confidence threshold, so keep it the same when you compare modes. If enhanced video scores lower than original, believe the numbers: enhancement can amplify noise in very dark frames.

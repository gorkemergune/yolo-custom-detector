<div align="center">

# 🖊️ Rotring Pen Detector

**A custom single-class YOLO11 detector that finds one specific Rotring mechanical pencil in any photo**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics YOLO11](https://img.shields.io/badge/YOLO11n-Ultralytics-111F68)](https://github.com/ultralytics/ultralytics)
[![mAP@50](https://img.shields.io/badge/mAP%4050-90.3%25-success)](#results)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Demo](#demo)
- [Project Pipeline](#project-pipeline)
- [Dataset](#dataset)
- [Training](#training)
- [Results](#results)
- [Inference Examples](#inference-examples)
- [Known Limitations](#known-limitations)
- [Folder Structure](#folder-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Performance](#performance)
- [License](#license)

## Overview

This project trains a **custom single-class object detector** that recognizes one specific object — my own Rotring mechanical pencil — in any uploaded image. It is intentionally *not* a generic pen detector: the goal is to demonstrate the complete workflow of teaching a modern detector a brand-new object that exists in no public dataset.

The pipeline is built on **Ultralytics YOLO11** (the lightweight `yolo11n` variant) and a **self-collected dataset of 117 photos**, and covers every stage: photographing the object under varied conditions, annotating bounding boxes, splitting the data, fine-tuning the model, and running inference on new images — reaching **90.3% mAP@50** on the validation set.

## Features

- **Custom object detection** — learns one specific real-world object
- **YOLO11n** — Ultralytics' latest lightweight detection architecture
- **Self-collected dataset** — 117 photos captured and curated from scratch
- **Image inference** — detect the object in any uploaded photo
- **High accuracy** — 90.3% mAP@50, 0.90 precision on validation
- **Easy training pipeline** — one command from dataset to `best.pt`
- **Modular architecture** — clean separation of config, utilities, and scripts
- **Dataset quality tooling** — corruption, duplicate, and split-leak checks built in

## Demo

| Original | Detection |
| :------: | :-------: |
| <img src="assets/demo/IMG_7520_original.jpg" width="300" alt="Original photo — pen on desk"/> | <img src="assets/demo/IMG_7520_detected.jpg" width="300" alt="Detected pen on desk"/> |
| <img src="assets/demo/IMG_7599_original.jpg" width="300" alt="Original photo — pen in scene"/> | <img src="assets/demo/IMG_7599_detected.jpg" width="300" alt="Detected pen in scene"/> |
| <img src="assets/demo/IMG_7626_original.jpg" width="300" alt="Original photo — pen partially occluded"/> | <img src="assets/demo/IMG_7626_detected.jpg" width="300" alt="Detected partially occluded pen"/> |

## Project Pipeline

```mermaid
flowchart TD
    A[Collect 117 photos of the object] --> B[Annotate bounding boxes]
    B --> C[Split 70/20/10 into train/valid/test]
    C --> D[Fine-tune YOLO11n - 50 epochs]
    D --> E[Validate - mAP@50 = 0.903]
    E --> F[Inference on new images]
    F --> G[Custom object detected]
```

## Dataset

The dataset consists of **117 self-collected photos** of a single Rotring mechanical pencil, taken with a phone camera and annotated in YOLO format (one `rotring_pen` class). Variety was the guiding principle:

- **Different lighting** — daylight, warm indoor light, dim rooms, harsh shadows
- **Different angles** — top-down, low angle, tip-first, diagonal
- **Different distances** — frame-filling close-ups to far-away shots where the pen is tiny
- **Different backgrounds** — desks, bookshelves, keyboards, fabric, floors, cluttered scenes
- **Partial occlusions** — held in hand, resting between books, half-hidden on shelves
- **Rotations** — every orientation

**Why diversity matters:** a detector trained on uniform photos memorizes the *scene* instead of the *object* and collapses on anything new. Varied backgrounds force the network to isolate the object's own features (shape, proportions, color pattern), varied distances teach scale invariance, and occlusions teach it to fire on partial evidence — which is exactly what real-world photos demand.

Sample training images (drawn from the actual dataset):

| | | |
| :-: | :-: | :-: |
| <img src="assets/dataset/IMG_7523.jpg" width="230" alt="Training sample 1"/> | <img src="assets/dataset/IMG_7529.jpg" width="230" alt="Training sample 2"/> | <img src="assets/dataset/IMG_7567.jpg" width="230" alt="Training sample 3"/> |
| <img src="assets/dataset/IMG_7573.jpg" width="230" alt="Training sample 4"/> | <img src="assets/dataset/IMG_7591.jpg" width="230" alt="Training sample 5"/> | <img src="assets/dataset/IMG_7607.jpg" width="230" alt="Training sample 6"/> |

### Annotation

Every photo was hand-annotated with bounding boxes in [makesense.ai](https://www.makesense.ai/) and exported in YOLO format. Below, an actual annotation session from this dataset — drawing the box around the pen on a cluttered desk:

<img src="assets/screenshots/annotation_makesense.png" alt="Annotating a bounding box in makesense.ai" width="720"/>

Split: **82 train / 23 valid / 12 test** (deterministic 70/20/10, `src/split_dataset.py`).

## Training

Training fine-tunes the pretrained **YOLO11n** checkpoint — the smallest YOLO11 variant (~2.6M parameters), chosen for fast training and lightweight inference. The core of `src/train.py`:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.train(
    data="dataset.yaml",   # single class: rotring_pen
    epochs=50,             # full fine-tuning budget
    imgsz=640,             # standard YOLO input resolution
    batch=-1,              # auto batch size for the available hardware
    patience=20,           # early stopping if val metrics stall
)
```

- **epochs = 50** — enough for convergence on a ~100-image dataset without overfitting
- **imgsz = 640** — YOLO's native training resolution; larger images are letterboxed down
- **batch = -1** — lets Ultralytics pick the largest batch that fits in memory
- **patience = 20** — stops training early if validation mAP stops improving

Run it with:

```bash
python src/train.py
```

The best checkpoint is automatically copied to `models/best.pt`. Full run artifacts (metrics, plots, weights) land in `runs/rotring_pen_detection/`.

## Results

Final validation metrics (23 images, from `results.csv`, epoch 50):

| Metric        |   Value   |
| ------------- | :-------: |
| **Precision** | **0.899** |
| **Recall**    | **0.826** |
| **mAP@50**    | **0.903** |
| **mAP@50-95** | **0.740** |

### Training curves

<img src="assets/training/results.png" width="820" alt="Training and validation loss and metric curves"/>

Box, classification, and DFL losses fall steadily on both train and validation with no divergence — the model converges without overfitting, while precision, recall, and both mAP metrics climb throughout the 50 epochs.

### Precision–Recall curve

<img src="assets/training/BoxPR_curve.png" width="480" alt="Precision-Recall curve, area = 0.903"/>

The PR curve stays near the top-right corner (area = 0.903 = mAP@50), meaning the model keeps precision high even as it recovers most ground-truth instances.

### F1–Confidence curve

<img src="assets/training/BoxF1_curve.png" width="480" alt="F1 vs confidence curve"/>

F1 peaks broadly around mid-range confidence thresholds, so detection quality is robust to the exact threshold choice — the default 0.25 sits comfortably inside the plateau.

### Precision & Recall vs Confidence

| Precision vs Confidence | Recall vs Confidence |
| :---------------------: | :------------------: |
| <img src="assets/training/BoxP_curve.png" width="400" alt="Precision vs confidence curve"/> | <img src="assets/training/BoxR_curve.png" width="400" alt="Recall vs confidence curve"/> |

Precision reaches 1.0 well below maximum confidence (left), while recall degrades gracefully as the threshold rises (right) — together they show a well-calibrated detector.

### Confusion matrix

| Raw | Normalized |
| :-: | :--------: |
| <img src="assets/training/confusion_matrix.png" width="400" alt="Confusion matrix (raw counts)"/> | <img src="assets/training/confusion_matrix_normalized.png" width="400" alt="Confusion matrix (normalized)"/> |

Nearly all `rotring_pen` instances are classified correctly; confusion with background is minimal and there are no false classes (single-class task).

### What the model sees

| Augmented training batch | Validation predictions |
| :----------------------: | :--------------------: |
| <img src="assets/training/train_batch0.jpg" width="400" alt="Mosaic-augmented training batch"/> | <img src="assets/training/val_batch0_pred.jpg" width="400" alt="Model predictions on a validation batch"/> |

Left: mosaic-augmented training samples as YOLO ingests them. Right: the model's own predictions on a validation batch. Label distribution and box statistics:

<img src="assets/training/labels.jpg" width="480" alt="Label distribution and bounding-box statistics"/>

## Inference Examples

Detections on images **never seen during training** — the held-out test set (11 of 12 detected, confidences 0.88–0.95) plus a brand-new photo taken after training (bottom right):

| | | |
| :-: | :-: | :-: |
| <img src="assets/demo/IMG_7531_detected.jpg" width="230" alt="Test detection 1"/> | <img src="assets/demo/IMG_7532_detected.jpg" width="230" alt="Test detection 2"/> | <img src="assets/demo/IMG_7535_detected.jpg" width="230" alt="Test detection 3"/> |
| <img src="assets/demo/IMG_7546_detected.jpg" width="230" alt="Test detection 4"/> | <img src="assets/demo/IMG_7549_detected.jpg" width="230" alt="Test detection 5"/> | <img src="assets/demo/IMG_7553_detected.jpg" width="230" alt="Test detection 6"/> |
| <img src="assets/demo/IMG_7604_detected.jpg" width="230" alt="Test detection 7"/> | <img src="assets/demo/IMG_7631_detected.jpg" width="230" alt="Test detection 8"/> | <img src="assets/demo/IMG_7636_detected.jpg" width="230" alt="Brand-new photo taken after training"/> |

## Known Limitations

The detector is trained on **one specific black Rotring mechanical pencil**, so it does not generalize to other Rotring models. In testing, a photo of a **white Rotring pencil** was **not detected**: at the default confidence threshold (0.25) the model returned no detection, and only at an extremely low threshold (0.01) did it produce a spurious ~1.1% box that was not even placed on the pen. This is expected behavior — the goal of the project is single-object recognition, not general "Rotring pen" detection. To recognize a different pen, add photos of it to the dataset and retrain (see [Train on your own object](#train-on-your-own-object)).

| White Rotring — not detected |
| :-: |
| <img src="assets/demo/white_rotring_not_detected.jpg" width="300" alt="White Rotring pencil — no detection at default confidence"/> |

*A clearly visible white Rotring pencil produces no bounding box at the default threshold, since it is a different pen from the one the model was trained on.*

## Folder Structure

```
rotring-pen-detector/
│
├── assets/                 # README images (demo, dataset samples, training plots)
│   ├── demo/
│   ├── dataset/
│   ├── screenshots/
│   └── training/
│
├── dataset/
│   ├── raw_images/         # all collected photos
│   ├── labels/             # YOLO-format annotations
│   ├── train/              # images/ + labels/ (70%)
│   ├── valid/              # images/ + labels/ (20%)
│   └── test/               # images/ + labels/ (10%)
│
├── examples/               # sample input images to try
├── models/                 # best.pt — trained weights (included)
├── output/                 # annotated inference results
├── runs/                   # Ultralytics training runs
│
├── src/
│   ├── config.py           # central paths, class names, hyperparameters
│   ├── utils.py            # shared helpers (image checks, model loading)
│   ├── prepare_dataset.py  # dataset verification & statistics
│   ├── split_dataset.py    # deterministic train/valid/test split
│   ├── train.py            # fine-tune YOLO11n
│   └── predict.py          # detect the object in an image
│
├── dataset.yaml            # YOLO dataset configuration
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Installation

Requires **Python 3.11+**.

```bash
git clone https://github.com/gorkemergune/rotring-pen-detector.git
cd rotring-pen-detector

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

### Detect with the included trained model

The trained weights ship with the repository (`models/best.pt`), so inference works out of the box:

```bash
python src/predict.py examples/rotring1.jpg
python src/predict.py examples/rotring2.jpg --conf 0.5
```

Example output:

```
Detected:
Rotring pen (94.0%)
Inference time: 45 ms
Saved:
output/rotring1_detected.jpg
```

Real terminal output from an inference session:

<img src="assets/screenshots/cli_output.png" alt="Command-line inference output" width="640"/>

### Train on your own object

1. Put your photos in `dataset/raw_images/` and check them:

   ```bash
   python src/prepare_dataset.py
   ```
2. Annotate them in YOLO format (e.g. with [makesense.ai](https://www.makesense.ai/)) into `dataset/labels/`, then split:

   ```bash
   python src/split_dataset.py
   ```
3. Train:

   ```bash
   python src/train.py                       # sensible defaults
   python src/train.py --epochs 100 --batch 16
   ```

## Performance

- **90.3% mAP@50** and **0.90 precision** on the validation set; 11/12 held-out test images detected with 0.88–0.95 confidence
- **Lightweight** — YOLO11n has only ~2.6M parameters; `best.pt` is ~5 MB
- **Fast inference** — ~45 ms per image on an Apple-silicon laptop (no discrete GPU required)

## License

This project is licensed under the [MIT License](LICENSE).

## Acknowledgements

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) for the detection framework
- [makesense.ai](https://www.makesense.ai/) for the annotation workflow

<div align="center">

# 🎓 ExamGuard AI: Automated Exam Hall Monitoring System

**Detects phones, passed answers, turned heads and looking down in exam-hall video, with timestamps and snapshots for the invigilator**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68?style=for-the-badge&logo=yolo&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge)

🎓 **CSE437 Computer Vision Project** · Department of CSE · Daffodil International University

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://examguard-ai.streamlit.app)

### [🌐 Live Demo: examguard-ai.streamlit.app](https://examguard-ai.streamlit.app)

<img src="assets/home.png" alt="ExamGuard AI home screen with video upload, demo clip button and detection settings" width="900">

</div>

A computer vision system that watches exam-hall video and flags suspicious behaviour for the invigilator. A YOLOv8n detector, fine-tuned on an exam-hall dataset, finds four behaviours in each frame. The frame hits are grouped into timed events, and the web app gives an annotated video, an event timeline (CSV) and a snapshot of every event.

> ⚠️ Every event is an **alert for an invigilator to review**, not proof of cheating. The model can miss behaviours and raise false alarms.

## 📑 Contents
[Overview](#-overview) · [Gallery](#-gallery) · [Features](#-features) · [How it works](#-how-it-works) · [Dataset](#-dataset) · [Models and results](#-models-and-results) · [Installation](#%EF%B8%8F-installation) · [Project structure](#-project-structure) · [Team](#-team) · [License](#-license)

## 📌 Overview
In a large exam hall a few invigilators cannot watch every student all the time, and reviewing hours of CCTV by hand is slow. ExamGuard AI does the first pass automatically:

- A **YOLOv8n** detector finds four behaviours in each frame: **Mobile phone, Passing answers, Turning head, Looking down**.
- Detections are grouped into **events** with a start time, end time, duration and confidence, so a 2-second head turn is one alert instead of 50.
- An optional **OpenCV MOG2** motion check flags unusual movement in the hall.
- A **Streamlit** web app lets anyone upload a video or a photo and get the results in the browser, with no installation.

## 📸 Gallery

**Annotated video**
The video is analysed at a chosen frame rate. Boxes and labels are drawn on every frame, and a chart counts events by behaviour.

<img src="assets/video_results.png" alt="Annotated video with a Turning head box, summary metrics and events-by-behaviour chart" width="900">

**Event timeline and snapshots**
Each event has its start, end, duration, behaviour and maximum confidence, and can be downloaded as CSV. A snapshot of the strongest frame is shown for every event.

<img src="assets/events.png" alt="Timeline table of 7 events and grid of event snapshots" width="900">

**Photo check**
Upload one photo, or pick a test-split photo, to see every alert with its confidence and box.

<img src="assets/photo_results.png" alt="Photo with a Turning head detection at 0.91 confidence and alert table" width="900">

## ✨ Features

🎥 **Video analysis**
- Upload MP4, AVI, MOV or MKV, or use the built-in demo clip
- Annotated output video (H.264) to watch or download
- Summary: events flagged, video length, frames analysed, processing time

🧾 **Event timeline**
- Hits of the same behaviour joined into one event; very short blips dropped
- Start, end, duration, max confidence and frame count per event
- CSV export and a snapshot for every event

🖼️ **Photo check**
- Single-image detection with confidence and box coordinates

⚙️ **Adjustable settings**
- Confidence threshold (default 0.52, chosen on the validation set)
- Frames analysed per second and minimum event duration
- Optional unusual-movement alarm (OpenCV MOG2)
- Upload your own `.pt` weights to swap the model

## 🔄 How it works

```mermaid
flowchart LR
    A[Exam-hall video] --> B[Sample frames<br/>e.g. 4 per second]
    B --> C[Resize to 640x640]
    C --> D[YOLOv8n detector]
    D --> E[Keep boxes with<br/>confidence ≥ 0.52]
    E --> F[Group hits into events<br/>gap ≤ 1 s, length ≥ 1 s]
    B -.optional.-> M[OpenCV MOG2<br/>movement check] -.-> F
    F --> G[Annotated video]
    F --> H[Timeline + CSV]
    F --> I[Event snapshots]
```

1. Frames are sampled from the video at the chosen rate (default 4 per second).
2. Each frame is resized to 640 × 640, the same as the training images, and passed to YOLOv8n.
3. Boxes below the confidence threshold are dropped. The threshold **0.516** gave the best F1 on the validation split.
4. Hits of the same behaviour less than about 1 s apart are joined into one event. Events shorter than the minimum duration are dropped.
5. The app writes the annotated video, the event table (CSV) and one snapshot per event.

## 🗂️ Dataset
- **Source:** Roboflow *exam cheating detector* (Assyakur, 2023), YOLOv8 export, CC BY 4.0
- **Classes:** `Handphone` → Mobile phone · `Memberi contekan` → Passing answers · `Menengok` → Turning head · `Menunduk` → Looking down
- **Size:** 313 images at 640 × 640. 100 exact duplicates were removed, leaving **213 clean images** (train 170 / val 22 / test 21)
- **Preprocessing and EDA:** class balance, box sizes, duplicate and near-duplicate checks, Albumentations augmentation (train set × 3)
- **Note:** some test images have a near-identical frame in the training set, so the test scores are likely a little optimistic

## 📊 Models and results
Four detectors were trained and compared on the same clean splits with the same evaluation code (pycocotools mAP, IoU 0.5 matching, best-F1 threshold):

| Model | Type |
|---|---|
| HOG + Linear SVM | Classical baseline (one SVM per class, hard negatives) |
| Faster R-CNN R50-FPN | Two-stage CNN detector |
| **YOLOv8n** | One-stage CNN detector (**deployed**) |
| RT-DETR-L | Transformer detector |

YOLOv8n was chosen for the app because it is small and fast on CPU. Scores of the deployed model (`models/best.pt`):

| Metric | Validation (22 images) | Test (21 images) |
|---|---|---|
| mAP@0.5 | 0.576 | 0.551 |
| mAP@0.5:0.95 | 0.345 | 0.333 |
| Precision | 0.774 | 0.821 |
| Recall | 0.453 | 0.511 |
| F1 | 0.571 | 0.630 |

**Test AP@0.5 per behaviour:** Mobile phone 0.708 · Turning head 0.762 · Looking down 0.388 · Passing answers 0.345

Phones and head turns are detected well. Looking down and passing answers are harder, because they are subtle and have fewer examples. With only about 20 test images, one image can move these numbers a lot.

## ⚙️ Installation

**Option 1: use the live app.** Open **https://examguard-ai.streamlit.app**. Nothing to install.

**Option 2: run on your own computer.** Requirements: Python 3.10 or 3.11.

```bash
git clone https://github.com/Noon131/ExamGuard-AI.git
cd ExamGuard-AI
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501, click **Use the demo clip** → **Analyse video** (about 25–40 s on a laptop CPU), or try the **Photo** tab.
On Windows you can also double-click `run_app.bat`.

To use your own trained model, replace `models/best.pt` and `models/deployment_model.json`, or upload a `.pt` file in the sidebar.

## 📁 Project structure
```
ExamGuard-AI/
├── app.py                      # Whole app: detector, event grouping, video pipeline, Streamlit UI
├── models/
│   ├── best.pt                 # Trained YOLOv8n weights
│   └── deployment_model.json   # Threshold, NMS IoU, input size, class names, scores
├── examples/
│   ├── examguard_demo_clip.mp4 # Demo clip made from the 21 test photos
│   └── EXAM_*.jpg              # Test photos for the Photo tab
├── assets/                     # Pictures used in this README
├── requirements.txt            # Python packages (CPU PyTorch)
├── packages.txt                # System packages for Streamlit Cloud (ffmpeg)
├── run_app.bat                 # One-click launcher for Windows
├── LICENSE
└── README.md
```

## 👥 Team

| Member | Responsibility |
|---|---|
| Mubas Sera Noon ([@Noon131](https://github.com/Noon131)) | Project Lead, Streamlit App and Deployment |
| Sanjila Shahan Chowdhury | Dataset, EDA and Preprocessing |
| Md. Shawon Ahmed | HOG + SVM Baseline and Faster R-CNN |
| Ahsanur Rahman Nakib | Evaluation, Explainability and Final Testing |
| Mst. Tabassum Binte Zia Prova | YOLOv8n and RT-DETR Training and Tuning |

**Course:** CSE437 Computer Vision, Department of CSE, Daffodil International University
**Submitted to:** Md. Shahriar Shakil, Lecturer (Senior Scale)

Repository maintained by Mubas Sera Noon: [GitHub @Noon131](https://github.com/Noon131)

📦 Repository: https://github.com/Noon131/ExamGuard-AI

```bash
git clone https://github.com/Noon131/ExamGuard-AI.git
```

## 📜 License
The code is released under the [MIT License](LICENSE). The dataset belongs to its authors and is used under **CC BY 4.0** (Assyakur, 2023, Roboflow Universe).

<div align="center">

**ExamGuard AI: a second pair of eyes for every exam hall.**

</div>

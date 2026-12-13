"""ExamGuard AI - Streamlit web app (Milestone 6), one self-contained file.

    streamlit run app.py

Needs the trained model in models/best.pt (and, optionally, models/deployment_model.json from 05b_test_evaluation.ipynb).
Every event is an alert for an invigilator to review, never proof of cheating.
"""
import csv
import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import tempfile
from collections import Counter
import pandas as pd
import streamlit as st

import cv2
import numpy as np

CLASS_NAMES = ["Mobile phone", "Passing answers", "Turning head", "Looking down"]
COLORS = [(242, 166, 0), (238, 127, 172), (0, 138, 23), (106, 76, 226)]   # RGB, the colours of Milestones 3-5
MOTION_COLOR = (220, 40, 40)
MOTION_EVENT = "Unusual movement (motion)"
ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------- settings and model
@dataclass
class Settings:
    weights: str
    model: str = "YOLOv8n"
    imgsz: int = 640
    conf: float = 0.25
    nms_iou: float | None = 0.7
    is_detr: bool = False
    classes: list = field(default_factory=lambda: list(CLASS_NAMES))
    source: str = "defaults"


def load_settings(weights=None, config=None):
    """Settings from deployment_model.json (written by 05b_test_evaluation.ipynb) and the weights file."""
    config = Path(config) if config else ROOT / "models" / "deployment_model.json"
    cfg = json.loads(config.read_text()) if config.exists() else {}
    weights = Path(weights) if weights else ROOT / "models" / "best.pt"
    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    c = cfg.get("cfg", {})
    return Settings(weights=str(weights), model=cfg.get("model", "YOLOv8n"), imgsz=int(c.get("imgsz", c.get("size", 640))),
                    conf=float(cfg.get("conf_threshold", 0.25)), nms_iou=cfg.get("nms_iou", 0.7),
                    is_detr=str(c.get("model_file", "")).startswith("rtdetr"), classes=cfg.get("classes", list(CLASS_NAMES)),
                    source=config.name if cfg else "defaults (no deployment_model.json)")


class Detector:
    def __init__(self, settings: Settings):
        import torch
        from ultralytics import RTDETR, YOLO
        self.s = settings
        self.model = (RTDETR if settings.is_detr else YOLO)(settings.weights)
        self.device = 0 if torch.cuda.is_available() else "cpu"

    def __call__(self, frame_bgr, conf):
        # Milestone 3 decision: frames are stretched to the square training size; boxes are mapped back to the frame
        s = self.s
        h, w = frame_bgr.shape[:2]
        sq = cv2.resize(frame_bgr, (s.imgsz, s.imgsz), interpolation=cv2.INTER_AREA)
        args = {"imgsz": s.imgsz, "conf": conf, "max_det": 100, "verbose": False, "device": self.device}
        if not s.is_detr and s.nms_iou is not None:
            args["iou"] = float(s.nms_iou)
        r = self.model.predict(sq, **args)[0]
        b = r.boxes.xyxy.cpu().numpy().reshape(-1, 4).astype(float)
        b[:, [0, 2]] *= w / s.imgsz
        b[:, [1, 3]] *= h / s.imgsz
        return b, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)


# ---------------------------------------------------------------- drawing
def draw(frame_bgr, boxes, scores, classes, names, motion_boxes=(), stamp=None):
    out = frame_bgr.copy()
    t = max(2, round(0.003 * max(out.shape[:2])))
    for (x, y, w, h) in motion_boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), MOTION_COLOR[::-1], 1)
    for (x1, y1, x2, y2), s, c in zip(boxes, scores, classes):
        col = COLORS[c % len(COLORS)][::-1]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, col, t)
        label = f"{names[c]} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(p1[1], th + 6)
        cv2.rectangle(out, (p1[0], ty - th - 6), (p1[0] + tw + 6, ty), col, -1)
        cv2.putText(out, label, (p1[0] + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    if stamp:
        cv2.rectangle(out, (0, 0), (190, 26), (0, 0, 0), -1)
        cv2.putText(out, stamp, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def ts(seconds):
    m, s = divmod(max(seconds, 0), 60)
    return f"{int(m):02d}:{s:05.2f}"


# ---------------------------------------------------------------- events
def group_events(hits, step_s, min_duration, max_gap):
    """hits: (time_s, behaviour, confidence, frame_index). Hits of one behaviour with gaps <= max_gap form one event;
    events shorter than min_duration, or seen in a single sampled frame when that is too short, are dropped."""
    events = []
    for name in sorted({h[1] for h in hits}):
        cur = None
        for t, _, c, fi in sorted((h for h in hits if h[1] == name), key=lambda h: h[0]):
            if cur and t - cur["end"] <= max_gap:
                cur["end"], cur["hits"] = t, cur["hits"] + 1
                if c > cur["max_conf"]:
                    cur.update(max_conf=c, frame=fi)
            else:
                if cur:
                    events.append(cur)
                cur = {"behaviour": name, "start": t, "end": t, "hits": 1, "max_conf": c, "frame": fi}
        if cur:
            events.append(cur)
    keep = [e for e in events if (e["end"] - e["start"] + step_s) >= min_duration and (e["hits"] >= 2 or min_duration <= step_s)]
    return sorted(keep, key=lambda e: e["start"])


def to_browser_mp4(src, dst):
    """OpenCV writes mp4v, which browsers do not play: re-encode to H.264 when ffmpeg is available."""
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-preset", "veryfast",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst])
        if r.returncode == 0:
            return dst
    shutil.copy(src, dst)
    return dst


# ---------------------------------------------------------------- pipelines
EVENT_COLUMNS = ["#", "start", "end", "duration (s)", "behaviour", "max confidence", "frames detected", "invigilator review"]


def analyse_video(detector, video_path, conf, analyse_fps=4, min_duration=1.0, use_motion=False, motion_share=0.15,
                  progress=None, out_dir=None):
    """Returns dict(video, events (list of rows), snapshots [(path, caption)], csv, frames, seconds, took)."""
    s = detector.s
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not read this video. Try an .mp4 file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok0, first = cap.read()
    if not ok0 or first is None or W < 32 or H < 32:
        cap.release()
        raise ValueError("This video has no readable frames (empty, corrupted or too small). Try another .mp4 file.")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    scale = min(1.0, 1280 / max(W, H))
    ow, oh = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    step = max(1, round(fps / max(analyse_fps, 0.5)))
    step_s = step / fps
    work = Path(out_dir or tempfile.mkdtemp(prefix="examguard_"))
    work.mkdir(parents=True, exist_ok=True)
    raw = str(work / "annotated_raw.mp4")
    writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    mog = cv2.createBackgroundSubtractorMOG2(history=int(fps * 10), varThreshold=25, detectShadows=False) if use_motion else None

    hits, keyframes = [], {}
    last = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), [])
    motion_on, motion_start, motion_events = False, 0.0, []
    t0, i, fg = time.time(), 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if scale < 1:
            frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        t = i / fps
        mboxes = last[3]
        if mog is not None:
            small = cv2.resize(frame, (320, int(320 * oh / ow)))
            fg = mog.apply(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0))
            share = float((fg > 0).mean()) if i > fps * 2 else 0.0   # 2 s to learn the empty background
            if share >= motion_share and not motion_on:
                motion_on, motion_start = True, t
            elif share < motion_share and motion_on:
                motion_on = False
                if t - motion_start >= min_duration:
                    motion_events.append({"behaviour": MOTION_EVENT, "start": motion_start, "end": t, "hits": 0,
                                          "max_conf": 0.0, "frame": i})
        if i % step == 0:
            b, sc, c = detector(frame, conf)
            if mog is not None:
                cnts, _ = cv2.findContours(cv2.dilate((fg > 0).astype(np.uint8) * 255, None, iterations=2),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                k = ow / 320
                mboxes = [tuple(int(v * k) for v in cv2.boundingRect(cn)) for cn in cnts if cv2.contourArea(cn) * k * k > 1500]
            last = (b, sc, c, mboxes)
            hits += [(t, s.classes[cc], float(ss), i) for ss, cc in zip(sc, c)]
            if len(b):   # snapshot kept as JPEG bytes, so long videos do not fill the memory
                keyframes[i] = cv2.imencode(".jpg", draw(frame, b, sc, c, s.classes), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        writer.write(draw(frame, last[0], last[1], last[2], s.classes, mboxes, stamp=f"ExamGuard  {ts(t)}"))
        i += 1
        if progress and n and i % 10 == 0:
            progress(min(i / n, 1.0), f"Analysing frame {i} / {n}")
    cap.release()
    writer.release()
    if i == 0:
        raise ValueError("The video has no readable frames.")
    if motion_on and (i / fps - motion_start) >= min_duration:
        motion_events.append({"behaviour": MOTION_EVENT, "start": motion_start, "end": i / fps, "hits": 0,
                              "max_conf": 0.0, "frame": i - 1})

    events = sorted(group_events(hits, step_s, min_duration, max_gap=max(1.0, 2 * step_s)) + motion_events,
                    key=lambda e: e["start"])
    video = to_browser_mp4(raw, str(work / "examguard_annotated.mp4"))
    rows, snaps = [], []
    for k, e in enumerate(events, 1):
        motion = e["hits"] == 0
        dur = e["end"] - e["start"] + (0 if motion else step_s)
        rows.append([k, ts(e["start"]), ts(e["start"] + dur), round(dur, 1), e["behaviour"],
                     None if motion else round(e["max_conf"], 2), None if motion else e["hits"], "To review"])
        if e["frame"] in keyframes:
            p = work / f"event_{k:03d}.jpg"
            p.write_bytes(keyframes[e["frame"]])
            snaps.append((str(p), f"#{k} {e['behaviour']} at {ts(e['start'])} (conf {e['max_conf']:.2f})"))
    csv_path = work / "examguard_events.csv"
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(EVENT_COLUMNS)
        wr.writerows(rows)
    return {"video": video, "events": rows, "snapshots": snaps, "csv": str(csv_path), "frames": i,
            "analysed": (i + step - 1) // step, "seconds": i / fps, "took": time.time() - t0}


def analyse_image(detector, image_bgr, conf):
    b, sc, c = detector(image_bgr, conf)
    names = detector.s.classes
    rows = [[k + 1, names[cc], round(float(ss), 2), [int(v) for v in bb]] for k, (bb, ss, cc) in enumerate(zip(b, sc, c))]
    return draw(image_bgr, b, sc, c, names), rows


# ================================================================ Streamlit interface


ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"
DISCLAIMER = ("Every event is an **alert for an invigilator to review**, not proof of cheating. "
              "The model can miss behaviours and raise false alarms.")

st.set_page_config(page_title="ExamGuard AI", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Loading the ExamGuard model…")
def get_detector(weights_path, mtime):   # mtime: reload when the weights file changes
    return Detector(load_settings(weights=weights_path))


# ---------------------------------------------------------------- model
st.sidebar.title("ExamGuard AI")
default_weights = ROOT / "models" / "best.pt"
uploaded_w = st.sidebar.file_uploader("Model weights (.pt)", type=["pt"],
                                      help="Optional: use another trained model instead of models/best.pt")
if uploaded_w is not None:
    wpath = Path(tempfile.gettempdir()) / f"examguard_{uploaded_w.name}"
    wpath.write_bytes(uploaded_w.getvalue())
else:
    wpath = default_weights
if not wpath.exists():
    st.title("ExamGuard AI: Automated Exam Hall Monitoring")
    st.error("No model found. Put your trained **best.pt** (and **deployment_model.json**) in the `models/` folder, "
             "or upload a `.pt` file in the sidebar.")
    st.stop()
det = get_detector(str(wpath), wpath.stat().st_mtime)
S = det.s

# ---------------------------------------------------------------- settings
st.sidebar.caption(f"Model: **{S.model}** · input {S.imgsz} px · {'GPU' if det.device == 0 else 'CPU'}  \n"
                   f"Settings: `{S.source}`")
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, float(round(S.conf, 2)), 0.01,
                         help="Higher = fewer but surer alerts. The default was chosen on the validation split.")
st.sidebar.subheader("Video")
analyse_fps = st.sidebar.slider("Frames analysed per second", 1, 10, 4)
min_duration = st.sidebar.slider("Minimum event duration (s)", 0.0, 5.0, 1.0, 0.5,
                                 help="Shorter detections are treated as flicker and dropped.")
use_motion = st.sidebar.checkbox("Flag unusual movement (OpenCV MOG2)", value=False,
                                 help="Background subtraction: alarm when a large share of the hall moves at once. "
                                      "Use it on real CCTV video, not on the photo demo clip.")
motion_share = st.sidebar.slider("Movement alarm: share of frame moving", 0.02, 0.50, 0.15, 0.01, disabled=not use_motion)
st.sidebar.divider()
st.sidebar.caption("CSE437 Computer Vision · Daffodil International University")

# ---------------------------------------------------------------- header
st.title("ExamGuard AI: Automated Exam Hall Monitoring")
st.markdown("Upload exam-hall video or a photo. ExamGuard flags **mobile phones, passing answers, turning heads and "
            "looking down**, with timestamps and snapshots for the invigilator.")
st.info(DISCLAIMER, icon="ℹ️")
tab_v, tab_p, tab_a = st.tabs(["🎥 Video", "🖼️ Photo", "ℹ️ About"])

# ---------------------------------------------------------------- video
with tab_v:
    c1, c2 = st.columns([2, 1])
    up = c1.file_uploader("Exam-hall video", type=["mp4", "avi", "mov", "mkv"])
    demo = EXAMPLES / "examguard_demo_clip.mp4"
    use_demo = c2.button("Use the demo clip", disabled=not demo.exists(),
                         help="21 test-split photos, 2 s each (the model never saw them in training)")
    if use_demo:
        st.session_state["video_src"] = str(demo)
    if up is not None:
        p = Path(tempfile.gettempdir()) / f"examguard_upload_{up.name}"
        p.write_bytes(up.getvalue())
        st.session_state["video_src"] = str(p)
    src = st.session_state.get("video_src")
    if src:
        st.caption(f"Selected: `{Path(src).name}`")
        if st.button("Analyse video", type="primary"):
            bar = st.progress(0.0, "Starting…")
            try:
                res = analyse_video(det, src, conf, analyse_fps, min_duration, use_motion, motion_share,
                                    progress=lambda f, text: bar.progress(f, text))
            except ValueError as e:
                st.error(str(e))
                st.stop()
            bar.empty()
            st.session_state["video_result"] = res
    res = st.session_state.get("video_result")
    if res:
        counts = Counter(r[4] for r in res["events"])
        m = st.columns(4)
        m[0].metric("Events flagged", len(res["events"]))
        m[1].metric("Video length", ts(res["seconds"]))
        m[2].metric("Frames analysed", f"{res['analysed']:,} / {res['frames']:,}")
        m[3].metric("Processing time", f"{res['took']:.0f} s")
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Annotated video")
            st.video(Path(res["video"]).read_bytes())
            st.download_button("Download annotated video", Path(res["video"]).read_bytes(), "examguard_annotated.mp4", "video/mp4")
        with right:
            st.subheader("Events by behaviour")
            if counts:
                st.bar_chart(pd.Series(counts, name="events"), horizontal=True)
            else:
                st.success("No suspicious behaviour was flagged.")
        st.subheader("Timeline of events")
        df = pd.DataFrame(res["events"], columns=EVENT_COLUMNS)
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("Download events (CSV)", Path(res["csv"]).read_bytes(), "examguard_events.csv", "text/csv")
        if res["snapshots"]:
            st.subheader("Event snapshots")
            cols = st.columns(4)
            for k, (path, caption) in enumerate(res["snapshots"]):
                cols[k % 4].image(path, caption=caption, width="stretch")

# ---------------------------------------------------------------- photo
with tab_p:
    c1, c2 = st.columns([2, 1])
    upi = c1.file_uploader("Exam-hall photo", type=["jpg", "jpeg", "png", "webp"])
    photos = sorted(EXAMPLES.glob("*.jpg"))
    pick = c2.selectbox("…or a test-split photo", ["—"] + [p.name for p in photos])
    img = None
    if upi is not None:
        data = upi.getvalue()
        try:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        except cv2.error:
            img = None
        if img is None:
            st.error(f"Could not read `{upi.name}` as an image. The file may be empty, corrupted or not a real "
                     "JPG/PNG/WEBP. Please upload another photo.")
        elif min(img.shape[:2]) < 32:
            st.error(f"`{upi.name}` is too small ({img.shape[1]}×{img.shape[0]} px). Please upload a photo of at "
                     "least 32×32 px.")
            img = None
    elif pick != "—":
        img = cv2.imread(str(EXAMPLES / pick))
    if img is not None:
        out, rows = analyse_image(det, img, conf)
        a, b = st.columns([3, 2])
        a.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), caption=f"{len(rows)} alert(s) at confidence ≥ {conf:.2f}",
                width="stretch")
        with b:
            st.metric("Alerts in this photo", len(rows))
            if rows:
                st.dataframe(pd.DataFrame(rows, columns=["#", "behaviour", "confidence", "box (x1, y1, x2, y2)"]),
                             hide_index=True, width="stretch")
            else:
                st.success("No suspicious behaviour was flagged.")

# ---------------------------------------------------------------- about
with tab_a:
    st.markdown(f"""
**ExamGuard AI** analyses exam-hall video and flags suspicious visual activities for an invigilator to review.

| Step | Method |
|---|---|
| Detection | {S.model}, fine-tuned on the Roboflow exam-cheating dataset (4 behaviours; de-duplicated to 213 images) and chosen on the validation split in Milestone 5 |
| Pre-processing | each frame is stretched to {S.imgsz} × {S.imgsz} like the training images; boxes are mapped back |
| Events | frames are sampled ({analyse_fps} per second); detections of one behaviour that persist become one timestamped event; one-frame flickers are dropped |
| Unusual movement | OpenCV MOG2 background subtraction (Zivkovic, 2004), optional |

**Behaviours:** {", ".join(S.classes)}.

**Limits:** trained on a small public dataset of still photos from a few halls, so accuracy on a new hall and camera will be
lower than the test scores. Whole-action recognition with a CNN-LSTM needs labelled video clips and is future work.

**Team (CSE437 Computer Vision, DIU):** Mubas Sera Noon, Sanjila Shahan Chowdhury, Md. Shawon Ahmed, Ahsanur Rahman Nakib,
Mst. Tabassum Binte Zia Prova. Submitted to Md. Shahriar Shakil.

> {DISCLAIMER}
""")

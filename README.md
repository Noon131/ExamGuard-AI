# ExamGuard AI – App

Streamlit web app: upload exam-hall video or a photo → annotated video, timestamped events (CSV download) and a snapshot of every event.
Flags **Mobile phone, Passing answers, Turning head, Looking down**, plus optional unusual movement (OpenCV MOG2).

> Every event is an alert for an invigilator to review, not proof of cheating.

## Run (ready, the trained model is included)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501 → **Use the demo clip** → **Analyse video** (about 25 s on a laptop CPU), or the **Photo** tab.

## The included model (`models/best.pt`)
YOLOv8n (COCO-pretrained), fine-tuned 30 epochs on the clean ExamGuard dataset (170 train images, seed 42). The alert threshold **0.516** was chosen as the best F1 on the validation split; the test split was scored once with it.

| Metric | Validation (22 images) | Test (21 images) |
|---|---|---|
| mAP@0.5 | 0.576 | 0.551 |
| mAP@0.5:0.95 | 0.345 | 0.333 |
| Precision | 0.774 | 0.821 |
| Recall | 0.453 | 0.511 |
| F1 | 0.571 | 0.630 |
| Alert-count MAE (per image) | 1.09 | 0.91 |

AP@0.5 on test per behaviour: Mobile phone 0.708 · Passing answers 0.345 · Turning head 0.762 · Looking down 0.388. The sets are small, so these numbers move a lot with one image. To use your own Colab-trained model instead, replace `models/best.pt` and `models/deployment_model.json`.

## Files
| File | What |
|---|---|
| `app.py` | the whole app (detection, event grouping, video pipeline, Streamlit interface) |
| `models/best.pt`, `models/deployment_model.json` | trained model and its settings (threshold, NMS IoU, input size, behaviour names, scores) |
| `examples/` | demo clip made from the 21 test-split photos (2 s each) and 4 test photos |
| `requirements.txt`, `packages.txt`, `.streamlit/config.toml` | Python packages, ffmpeg for Streamlit Cloud, theme and 500 MB upload limit |

## Public link
Upload this folder to GitHub, then on https://share.streamlit.io → **Create app** → main file `app.py`. You get a permanent `https://….streamlit.app` link.

CSE437 Computer Vision, Daffodil International University · Mubas Sera Noon, Sanjila Shahan Chowdhury, Md. Shawon Ahmed, Ahsanur Rahman Nakib, Mst. Tabassum Binte Zia Prova · Submitted to Md. Shahriar Shakil

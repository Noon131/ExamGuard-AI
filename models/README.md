# Model files (included)
- `best.pt`: YOLOv8n fine-tuned 30 epochs on the clean ExamGuard dataset (6 MB).
- `deployment_model.json`: its settings (confidence threshold 0.516 chosen on validation, NMS IoU 0.7, 640 px, behaviour names) and its validation/test scores.

To use another model (e.g. from `05b_test_evaluation.ipynb` on Colab), replace both files.

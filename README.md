# Real-Time Sign Language Recognition & Text-to-Speech

A real-time finger-spelling translation web application built with **Flask**, **OpenCV**, **MediaPipe**, **scikit-learn**, and **pyttsx3**. It detects 21 hand landmarks from a live webcam feed, computes wrist-relative normalized 63-dimensional feature vectors, classifies 28 signs (`a`–`z`, `space`, `Deleat`), stabilizes predictions over 15 frames, offers real-time spell-check word suggestions, and speaks or exports the composed sentence.

---

## Key Highlights

- **28-Class ASL Finger-Spelling Classifier:** Trained with `RandomForestClassifier(n_estimators=100)` on **1,565 labeled hand-landmark samples** (`data.csv`).
- **99.23% 5-Fold Cross-Validation Accuracy:** **1,553 / 1,565** samples classified accurately across `StratifiedKFold(n_splits=5)` in `plot_confusion_matrix.py` (only 12 misclassifications total).
- **Scale & Translation Invariant Features:** Extracts 21 3D landmarks `(x, y, z)`, centers coordinates relative to the wrist landmark (`landmark[0]`), and normalizes by maximum absolute magnitude into a **63-dimensional feature vector**.
- **Temporal Stabilization:** Requires `15` consecutive matching frames (after an `8`-frame hand warmup) to commit characters, preventing jitter and duplicate insertions.
- **Accessible End-User Workflow (`Flask`):**
  - Live MJPEG webcam video stream with prediction label and confidence score
  - Real-time word completion and spell-check suggestions via `pyspellchecker`
  - Offline Text-to-Speech playback and `.wav` / `.txt` export via `pyttsx3`
  - Built-in sample collection mode to expand `data.csv` and hot-reload `model.pkl`

---

## Model Evaluation

Evaluated with 5-fold stratified cross-validation (`python plot_confusion_matrix.py`):

| Metric | Value |
| :--- | :---: |
| Total Samples | 1,565 |
| Classes | 28 (`a`–`z`, `space`, `Deleat`) |
| 5-Fold CV Accuracy | **99.23%** (`1,553 / 1,565`) |
| Total Mistakes (`FP` / `FN`) | 12 |

<details>
<summary>View Confusion Matrix, TP/TN/FP/FN Breakdown & Feature Importance Plots</summary>

![Normalized Confusion Matrix](confusion_matrix.png)
![TP TN FP FN Summary](tp_tn_fp_fn.png)
![Feature Importance](feature_importance.png)

</details>

---

## Project Structure

```text
sign-language-translator/
├── app.py                        # Flask server, MJPEG stream, MediaPipe inference, TTS & spell-check
├── train_model.py                # Trains RandomForestClassifier on data.csv -> model.pkl
├── plot_confusion_matrix.py      # 5-fold StratifiedKFold evaluation & report figure generator
├── data.csv                      # 1,565 labeled 63-D normalized hand-landmark samples
├── model.pkl                     # Trained Random Forest model
├── confusion_matrix_metrics.csv  # Per-class TP/TN/FP/FN metrics from 5-fold CV
├── templates/
│   └── index.html                # Web UI
├── static/
│   ├── style.css                 # UI styling
│   └── alphabet.jpg              # Sign language reference chart
└── requirements.txt
```

---

## Quickstart

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain model or regenerate 5-fold CV plots
python train_model.py
python plot_confusion_matrix.py

# 4. Start the Flask web app (requires webcam)
python app.py
```

Open `http://127.0.0.1:5000` in your browser to use the live translator.

# Real-Time Pothole & Crack Detection System (BERAM Pvt Ltd ML Assignment)

An end-to-end, real-time road damage segmentation and GPS mapping system built with **YOLOv8s-seg**, **FastAPI**, **SQLite**, **HTML5 Camera + Geolocation + Leaflet**, and **Streamlit + Folium**.

> **Current Model Status:** Because this workspace does not have a local CUDA GPU, `training/artifacts/best.pt` has **not** been trained yet. Until you run [`training/train.ipynb`](./training/train.ipynb) on Google Colab (T4) or Kaggle (P100) and place `best.pt` into `training/artifacts/best.pt`, the backend runs in an explicitly labeled **Untrained Placeholder Mode** so the camera, API, severity estimation, duplicate suppression, and map dashboard can be tested without disguising placeholder outputs as real ML predictions.

---

## 1. System Architecture

```mermaid
flowchart LR
    Phone["Phone Browser (HTTPS)\nRear Camera + GPS + Canvas Masks"] -->|POST /predict >=5 FPS| API["FastAPI Backend\nYOLOv8s-seg (loaded once)"]
    Phone -->|POST /reports| API
    Phone -.->|Offline Queue in localStorage| Phone
    API --> Sev["Severity Estimator\n(2D Mask Area Ratio)"]
    API --> Dup["Duplicate Suppressor\n(GPS Haversine + Time + dHash)"]
    Dup --> DB[("SQLite + Uploads\ndata/road_damage.db")]
    Dash["Streamlit + Folium Dashboard\nAuto-Refresh (3s)"] -->|GET /reports & /uploads| API
```

### Project Structure

```text
beram/
├── backend/
│   ├── config.py                # Env-configurable thresholds & paths
│   ├── database.py              # SQLite schema & CRUD queries (WAL mode)
│   ├── duplicate_detection.py   # Haversine GPS distance + time + dHash similarity
│   ├── main.py                  # FastAPI endpoints & static frontend hosting
│   ├── model.py                 # YOLOv8s-seg loader + explicit untrained placeholder
│   ├── severity.py              # Image-area-based Minor / Moderate / Severe estimator
│   └── requirements.txt
├── dashboard/
│   └── app.py                   # Streamlit + Folium live auto-refreshing map & upload UI
├── frontend/
│   ├── index.html               # Mobile-friendly Live Camera, Image Upload & Live Map
│   ├── styles.css               # Dark green & white responsive theme
│   └── app.js                   # Rear camera capture, mask overlay, GPS, offline queue
├── training/
│   ├── train.ipynb              # Colab / Kaggle YOLOv8s-seg training & evaluation notebook
│   ├── dataset_utils.py         # COCO/binary-mask converters & 70/20/10 splitter
│   ├── training_report.md       # Training metrics report (populated by train.ipynb)
│   └── artifacts/               # Place best.pt, results.png, confusion_matrix.png, val_predictions.jpg
├── docs/
│   └── real_road_test.md        # 500-metre real-road field test recording sheet
├── tests/
│   ├── test_backend.py
│   └── test_dataset_utils.py
├── Dockerfile                   # Hugging Face Spaces / Docker deployment
├── render.yaml                  # Render web service blueprint
├── .env.example                 # Environment variable documentation
└── requirements.txt
```

---

## 2. Dataset Information & Licenses

| Dataset | Class | Original Format | License | Why Selected |
| :--- | :--- | :--- | :--- | :--- |
| **Hugging Face `keremberke/pothole-segmentation`** | `pothole` (`0`) | COCO polygons | CC BY 4.0 | Ready-to-convert pothole segmentation masks without API key barriers. |
| **Roboflow Potholes Detection Segmentation** (`project-uyrxf/potholes-detection-segmentation`) | `pothole` (`0`) | YOLOv8 polygon masks | CC BY 4.0 | Diverse ground-level pothole perspectives. |
| **DeepCrack** (`github.com/yhlleo/DeepCrack`, 537 images) | `crack` (`1`) | Binary pixel masks | Open Source / Academic | Clean pixel-level road crack annotations converted to polygons via `cv2.findContours`. |
| **CRACK500** (`github.com/fyangneil/pavement-crack-detection`, 500 images) | `crack` (`1`) | Binary pixel masks | Open Source / Academic | Phone-captured pavement cracks matching real walking camera angles. |

- **Why not all 9,255 images of CrackSeg9k?** Using all 9,255 crack images alongside ~800–1,000 pothole images introduces severe ~10:1 class imbalance. DeepCrack + CRACK500 (~1,037 images) keeps `pothole` and `crack` roughly balanced (~1:1).
- **Split Policy:** Original unaugmented images are split **70% train / 20% validation / 10% test** strictly **before** applying offline Motion Blur and photometric augmentations to the training split only.

---

## 3. Installation

```bash
git clone <your-public-repo-url>
cd beram
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Run the test suite:
```bash
python -m pytest -v
```

---

## 4. Model Training Instructions (Google Colab / Kaggle GPU)

1. Open [`training/train.ipynb`](./training/train.ipynb) in **Google Colab** (select `Runtime -> Change runtime type -> T4 GPU`) or **Kaggle Notebooks** (P100 GPU).
2. *(Optional)* Set `ROBOFLOW_API_KEY` if you want to include the Roboflow pothole dataset alongside Hugging Face `keremberke/pothole-segmentation`, DeepCrack, and CRACK500.
3. Run all cells. The notebook automatically:
   - Downloads and inspects datasets.
   - Converts COCO polygons and binary crack masks to YOLO segmentation `.txt` polygons.
   - Performs a stratified **70 / 20 / 10** split **before** augmentation.
   - Applies **Motion Blur**, brightness/contrast, flips, mosaic, and scale augmentations to the training set.
   - Initializes `yolov8s-seg.pt` from COCO pretrained weights and trains for **60 epochs** (`>= 50`).
   - Evaluates on the unseen `test` split for per-class **Mask mAP@50** and **Mask mAP@50-95** plus inference FPS.
   - Packages `best.pt`, `results.png`, `confusion_matrix.png`, `val_predictions.jpg`, and `training_report.md` into `beram_training_artifacts.zip`.
4. Download `beram_training_artifacts.zip` and extract its files into `training/artifacts/` (and copy the generated `training_report.md` to `training/training_report.md`).

---

## 5. Running Locally

### Start Backend API + Live Camera Web UI
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
- Live Camera & Upload Web App: `http://127.0.0.1:8000`
- Interactive API Docs (Swagger): `http://127.0.0.1:8000/docs`

### Start Streamlit Live Map Dashboard
In a second terminal:
```bash
streamlit run dashboard/app.py --server.port 8501
```
- Dashboard URL: `http://127.0.0.1:8501`

*(On Windows, you can also run `powershell -ExecutionPolicy Bypass -File scripts/start_local.ps1` to launch both.)*

---

## 6. Using the Phone Camera

Mobile browsers require **HTTPS** (`https://...`) to grant rear-camera and GPS access (except `localhost`).

1. Deploy the backend to **Hugging Face Spaces** (provides automatic `https://<your-space>.hf.space` URL) or expose local port `8000` via an HTTPS tunnel such as Cloudflare Quick Tunnel (`cloudflared tunnel --url http://localhost:8000`) or ngrok.
2. Open the HTTPS URL on your phone's browser (Chrome on Android / Safari on iOS).
3. Tap **Start Detection** and grant **Camera** and **Location** permissions.
4. Walk along the footpath/roadside safely:
   - Live segmentation polygons, class labels, confidence, severity, and FPS appear directly on the video feed.
   - Detected defects automatically submit a mask-annotated photo + GPS coordinates to `POST /reports` and appear on the dashboard within ~3 seconds.
   - **Duplicate suppression** prevents repeated pins for the same defect within `15.0 m` and `120 s` (plus visual dHash matching).
   - **Offline queue (bonus):** If cellular internet drops while walking, reports are queued in `localStorage` and synced once back online.

---

## 7. API Documentation

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the mobile-friendly Live Camera, Image Upload & Quick Map web UI. |
| `/health` | `GET` | Returns service status, `trained_model_loaded` flag, active thresholds, and total reports. |
| `/predict` | `POST` | Multipart `file` + optional `latitude`, `longitude`, `conf`, `privacy_blur`. Returns detections (`class_name`, `confidence`, `severity`, `mask_area_ratio`, `polygon`, `bbox`), `annotated_image_base64`, latency, and `is_placeholder`. |
| `/reports` | `POST` | Saves a damage report (`file` or `annotated_image_base64`, `damage_type`, `severity`, `confidence`, `latitude`, `longitude`, `timestamp`) after checking duplicate rules. |
| `/reports` | `GET` | Lists saved reports with optional `damage_type`, `severity`, `limit` query filters and aggregate stats. |
| `/reports/{id}` | `GET` / `DELETE` | Fetches or deletes a specific report. |

### Severity Calculation Note
Severity (`minor`, `moderate`, `severe`) is computed from the **2D segmentation mask pixel area relative to total image area** (`< 3%` minor, `3%–10%` moderate, `>= 10%` severe, configurable via `.env`). This is an image-area estimate, **not** a physical measurement of pothole depth.

---

## 8. Model Evaluation Results

*Pending GPU training run in Google Colab / Kaggle (`training/train.ipynb`). See [`training/training_report.md`](./training/training_report.md) for the structured results table.*

---

## 9. Real-Road Test Results (500m Walk)

*Pending real-road walk after training `best.pt`. Record your honest counts, observed FPS, and GPS notes in [`docs/real_road_test.md`](./docs/real_road_test.md).*

---

## 10. Free Deployment Guide & Platform Limitations

### Recommended Free Setup: Hugging Face Spaces (Docker) + Streamlit Community Cloud
1. **Backend + Live Camera Web App (Hugging Face Spaces):**
   - Create a free Space with **Docker SDK** (`16 GB RAM`, `2 vCPU`, **automatic HTTPS**).
   - Push this repository (with `training/artifacts/best.pt` included). The included `Dockerfile` starts FastAPI on port `7860`.
   - Phone camera URL: `https://<username>-<space-name>.hf.space`
2. **Streamlit Dashboard (Streamlit Community Cloud):**
   - Connect your GitHub repo on [share.streamlit.io](https://share.streamlit.io), set main file path to `dashboard/app.py`, and add secret/env var:
     ```toml
     BACKEND_API_URL = "https://<username>-<space-name>.hf.space"
     CAMERA_WEB_URL = "https://<username>-<space-name>.hf.space"
     ```

### Note on Render Free Tier Limitation
`render.yaml` is included for convenience, **however** Render's free web tier provides **512 MB RAM**, whereas PyTorch + `ultralytics` YOLOv8s-seg typically consumes **~650–900 MB RAM** at runtime and may hit out-of-memory (OOM) errors. **Hugging Face Spaces (16 GB RAM free)** is therefore recommended for hosting the live PyTorch inference backend.

### Live Deployment Link
- **Backend & Live Camera URL:** *Pending deployment (add verified public URL after deploying and testing)*
- **Dashboard URL:** *Pending deployment (add verified public URL after deploying and testing)*
- **Demo Video (3–5 min):** *Pending real-road walk recording*

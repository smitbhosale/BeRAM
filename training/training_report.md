# Model Training Report — BERAM Real-Time Pothole & Crack Detection

> **Status:** **PENDING GPU TRAINING RUN**
> Local CPU environment (`CUDA = False`) cannot train YOLOv8s-seg for 50+ epochs efficiently.
> Run [`training/train.ipynb`](./train.ipynb) on **Google Colab (T4 GPU)** or **Kaggle Notebooks (P100 GPU)**, then place the generated `best.pt`, `results.png`, `confusion_matrix.png`, `val_predictions.jpg`, and updated `training_report.md` into `training/artifacts/`.
>
> **No synthetic or fabricated metrics are recorded in this file.**

---

## 1. Selected Datasets & Licenses

| Dataset | Target Class | Format & Conversion | License | Selection Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Roboflow Potholes Detection Segmentation** (`project-uyrxf/potholes-detection-segmentation`) | `pothole` (`0`) | Native YOLOv8 polygon masks (class remapped to `0`) | CC BY 4.0 | Clean polygon masks specifically for potholes in road scenes. |
| **Hugging Face `keremberke/pothole-segmentation`** | `pothole` (`0`) | COCO JSON polygons converted to YOLO-seg `.txt` | CC BY 4.0 | Increases pothole diversity across camera angles and lighting. |
| **DeepCrack** (`yhlleo/DeepCrack`, 537 images) | `crack` (`1`) | Binary pixel masks converted via `cv2.findContours` -> YOLO polygons | Academic / Open Source (GitHub) | High-contrast pixel-level road crack annotations. |
| **CRACK500** (`fyangneil/pavement-crack-detection`, 500 images) | `crack` (`1`) | Binary pixel masks converted via `cv2.findContours` -> YOLO polygons | Academic / Open Source (GitHub) | Phone-captured pavement cracks matching real walking perspectives. |

*(Why not all 9,255 images of CrackSeg9k at once? Including all 9,255 crack images against ~700–1,000 pothole images creates severe class imbalance (~10:1), biasing the model against potholes. Combining DeepCrack + CRACK500 yields ~1,037 crack images for a balanced ~1:1 dataset.)*

---

## 2. Dataset & Split Configuration

- **Total images used:** *To be recorded automatically by `train.ipynb`*
- **Split strategy:** Stratified **70% Train / 20% Validation / 10% Test** performed **before** any augmentation to prevent data leakage.
- **Classes:** `0: pothole`, `1: crack`

---

## 3. Model & Training Setup

- **Base model:** `yolov8s-seg.pt` (initialized from COCO pretrained segmentation weights; not trained from scratch)
- **Epochs:** `>= 50` (configured `60` epochs with `patience=15` early stopping)
- **Image size:** `640 x 640`
- **Training environment:** *Google Colab T4 GPU / Kaggle P100 GPU (to be filled after run)*
- **Augmentations (training split only):**
  - Horizontal & vertical flips (`fliplr=0.5`, `flipud=0.1`) — direction invariance while walking.
  - Mosaic (`mosaic=1.0`, disabled for final 10 epochs) — multi-scale and multi-defect context.
  - Brightness / contrast / HSV shifts (`hsv_v=0.4`, `hsv_s=0.4`, `hsv_h=0.015`, Albumentations `RandomBrightnessContrast`) — sunlight, shade, and overcast robustness.
  - Scale variation (`scale=0.5`) — varying camera-to-road distances.
  - Motion blur (Albumentations `MotionBlur` applied offline to training images only) — simulates handheld phone movement while walking.

---

## 4. Test Set Evaluation Results (Unseen 10% Split)

| Class | Mask mAP@50 | Mask mAP@50-95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| `pothole` | *Pending training* | *Pending training* | *Pending training* | *Pending training* |
| `crack` | *Pending training* | *Pending training* | *Pending training* | *Pending training* |
| **All Classes** | *Pending training* | *Pending training* | *Pending training* | *Pending training* |

- **Stopping reason / Best epoch:** *Pending training*
- **Measured Inference FPS (640px):** *Pending training*
- **Per-class analysis note:** Cracks are thin, elongated structures whose pixel masks occupy fewer pixels and suffer more from slight boundary offsets, typically resulting in lower Mask mAP than compact potholes.

---

## 5. Required Artifacts Checklist

Place all files exported by `training/train.ipynb` in `training/artifacts/`:
- [ ] `training/artifacts/best.pt`
- [ ] `training/artifacts/results.png`
- [ ] `training/artifacts/confusion_matrix.png`
- [ ] `training/artifacts/val_predictions.jpg`
- [ ] `training/training_report.md` (updated with measured Colab/Kaggle numbers)

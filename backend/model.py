"""Segmentation model loader and inference wrapper.

Loads a trained YOLOv8-seg model (`best.pt`) once at server startup.
If trained weights are not yet available locally (for example, while training
is pending on Google Colab or Kaggle), falls back to an explicitly labeled
untrained placeholder detector so the full pipeline can be tested without
ever presenting placeholder predictions as trained model results.
"""

from __future__ import annotations

import base64
import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from backend import config
from backend.severity import classify_severity, highest_severity

logger = logging.getLogger(__name__)

# BGR colors for mask overlays: pothole = crimson/orange-red, crack = amber/gold
CLASS_COLORS_BGR = {
    "pothole": (48, 69, 239),
    "crack": (24, 180, 245),
}
DEFAULT_COLOR_BGR = (90, 200, 120)

PLACEHOLDER_WARNING = (
    "UNTRAINED PLACEHOLDER MODEL ACTIVE: Trained weights (best.pt) were not found. "
    "Train training/train.ipynb on Google Colab/Kaggle and save best.pt to "
    "training/artifacts/best.pt before real deployment. Do not report placeholder "
    "outputs as actual ML predictions."
)


def _resolve_model_path(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Find an existing trained weights file if available."""
    raw = explicit_path if explicit_path is not None else config.MODEL_PATH
    if raw:
        candidate = Path(raw)
        if candidate.is_file():
            return candidate
        logger.warning("Configured MODEL_PATH does not exist: %s", candidate)

    for candidate in config.DEFAULT_MODEL_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def _downsample_polygon(points: np.ndarray, max_points: int = 80) -> list[list[float]]:
    """Reduce polygon vertex count while preserving contour shape."""
    if len(points) <= max_points:
        return [[round(float(x), 4), round(float(y), 4)] for x, y in points]
    indices = np.linspace(0, len(points) - 1, num=max_points, dtype=int)
    sampled = points[indices]
    return [[round(float(x), 4), round(float(y), 4)] for x, y in sampled]


def blur_privacy_regions(image_bgr: np.ndarray) -> np.ndarray:
    """Optional privacy filter to blur detected faces before storing photos."""
    output = image_bgr.copy()
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.is_file():
        return output

    face_cascade = cv2.CascadeClassifier(str(cascade_path))
    gray = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(28, 28))
    for (x, y, w, h) in faces:
        roi = output[y : y + h, x : x + w]
        if roi.size > 0:
            output[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (35, 35), 15)
    return output


class RoadDamageDetector:
    """Singleton-style inference service initialized once on backend startup."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model = None
        self.model_path: Optional[Path] = _resolve_model_path(model_path)
        self.is_trained: bool = False
        self.model_mode: str = "untrained_placeholder"
        self.class_names: list[str] = ["pothole", "crack"]
        self._load_model()

    def _load_model(self) -> None:
        if self.model_path is None:
            logger.warning(PLACEHOLDER_WARNING)
            return

        try:
            from ultralytics import YOLO

            loaded = YOLO(str(self.model_path))
            self.model = loaded
            self.is_trained = True
            self.model_mode = "trained_yolov8_seg"
            if isinstance(loaded.names, dict):
                self.class_names = [str(v).lower() for _, v in sorted(loaded.names.items())]
            logger.info("Loaded trained YOLOv8-seg model from %s", self.model_path)
        except Exception as exc:
            logger.exception("Failed to load weights from %s: %s", self.model_path, exc)
            self.model = None
            self.is_trained = False
            self.model_mode = "untrained_placeholder"

    def predict_bytes(
        self,
        image_bytes: bytes,
        conf_threshold: Optional[float] = None,
        privacy_blur: Optional[bool] = None,
    ) -> dict:
        """Decode image bytes, run segmentation, draw masks, and return structured output."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError("Unable to decode uploaded image.")

        should_blur = (
            config.ENABLE_PRIVACY_BLUR if privacy_blur is None else bool(privacy_blur)
        )
        if should_blur:
            image_bgr = blur_privacy_regions(image_bgr)

        conf = conf_threshold if conf_threshold is not None else config.CONFIDENCE_THRESHOLD
        start = time.perf_counter()

        if self.is_trained and self.model is not None:
            detections = self._infer_yolo(image_bgr, conf)
        else:
            detections = self._infer_placeholder(image_bgr, conf)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        annotated_bgr = self._draw_annotations(
            image_bgr, detections, is_placeholder=not self.is_trained
        )

        ok, encoded = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("Failed to encode annotated image.")
        annotated_bytes = encoded.tobytes()
        annotated_b64 = base64.b64encode(annotated_bytes).decode("ascii")

        overall_sev = (
            highest_severity([d["severity"] for d in detections])
            if detections
            else None
        )
        primary_detection = (
            max(detections, key=lambda d: d["confidence"]) if detections else None
        )

        return {
            "detections": detections,
            "detection_count": len(detections),
            "primary_damage_type": primary_detection["class_name"] if primary_detection else None,
            "primary_confidence": primary_detection["confidence"] if primary_detection else 0.0,
            "overall_severity": overall_sev,
            "max_mask_area_ratio": (
                max(d["mask_area_ratio"] for d in detections) if detections else 0.0
            ),
            "image_width": int(image_bgr.shape[1]),
            "image_height": int(image_bgr.shape[0]),
            "inference_time_ms": round(elapsed_ms, 2),
            "fps_estimate": round(1000.0 / max(elapsed_ms, 1.0), 1),
            "is_placeholder": not self.is_trained,
            "model_status": self.model_mode,
            "warning": None if self.is_trained else PLACEHOLDER_WARNING,
            "annotated_image_base64": f"data:image/jpeg;base64,{annotated_b64}",
            "annotated_bytes": annotated_bytes,
        }

    def _infer_yolo(self, image_bgr: np.ndarray, conf: float) -> list[dict]:
        h, w = image_bgr.shape[:2]
        image_area = h * w
        results = self.model.predict(
            source=image_bgr,
            conf=conf,
            iou=config.IOU_THRESHOLD,
            imgsz=config.INFERENCE_IMG_SIZE,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        polygons = res.masks.xy if res.masks is not None else [None] * len(res.boxes)
        detections: list[dict] = []

        for idx, box in enumerate(res.boxes):
            cls_id = int(box.cls[0].item())
            raw_name = (
                res.names.get(cls_id, f"class_{cls_id}")
                if isinstance(res.names, dict)
                else str(cls_id)
            )
            class_name = raw_name.strip().lower()
            confidence = round(float(box.conf[0].item()), 4)
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]

            poly_px = polygons[idx] if idx < len(polygons) else None
            if poly_px is not None and len(poly_px) >= 3:
                poly_int = np.round(poly_px).astype(np.int32)
                mask_canvas = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask_canvas, [poly_int], 1)
                mask_area_px = int(mask_canvas.sum())
                norm_pts = np.column_stack((poly_px[:, 0] / w, poly_px[:, 1] / h))
                polygon_norm = _downsample_polygon(norm_pts)
            else:
                # Fallback polygon from bounding box if a detection lacked a mask
                mask_area_px = int(max(0.0, (x2 - x1) * (y2 - y1)))
                polygon_norm = [
                    [round(x1 / w, 4), round(y1 / h, 4)],
                    [round(x2 / w, 4), round(y1 / h, 4)],
                    [round(x2 / w, 4), round(y2 / h, 4)],
                    [round(x1 / w, 4), round(y2 / h, 4)],
                ]

            sev_info = classify_severity(mask_area_px, image_area)
            detections.append(
                {
                    "class_name": class_name,
                    "confidence": confidence,
                    "severity": sev_info["severity"],
                    "mask_area_ratio": sev_info["mask_area_ratio"],
                    "severity_note": sev_info["estimation_note"],
                    "bbox": [x1, y1, x2, y2],
                    "polygon": polygon_norm,
                }
            )
        return detections

    def _infer_placeholder(self, image_bgr: np.ndarray, conf: float) -> list[dict]:
        """Temporary untrained visual heuristic for pipeline verification only.

        Finds prominent dark circular/elongated road anomalies via adaptive
        morphological segmentation so UI overlays, severity ratios, and report
        saving can be tested before `best.pt` is trained on Colab/Kaggle.
        """
        h, w = image_bgr.shape[:2]
        image_area = h * w
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)

        # Black-hat morphology highlights dark depressions (potholes) and thin dark cracks
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55))
        blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, kernel)
        _, thresh = cv2.threshold(blackhat, 32, 255, cv2.THRESH_BINARY)

        clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, clean_kernel, iterations=2)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, clean_kernel, iterations=1)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(300.0, image_area * 0.004)
        max_area = image_area * 0.45

        detections: list[dict] = []
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = max(bw, bh) / max(1, min(bw, bh))
            solidity = area / max(1.0, float(bw * bh))

            # Heuristic class guess purely for placeholder testing
            class_name = "crack" if (aspect >= 3.2 or solidity < 0.35) else "pothole"
            pseudo_conf = round(min(0.49, 0.30 + (area / image_area) * 1.5), 4)
            if pseudo_conf < min(conf, 0.35):
                continue

            epsilon = 0.01 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True).reshape(-1, 2)
            if len(approx) < 3:
                continue

            norm_pts = np.column_stack((approx[:, 0] / w, approx[:, 1] / h))
            sev_info = classify_severity(area, image_area)
            detections.append(
                {
                    "class_name": class_name,
                    "confidence": pseudo_conf,
                    "severity": sev_info["severity"],
                    "mask_area_ratio": sev_info["mask_area_ratio"],
                    "severity_note": sev_info["estimation_note"],
                    "bbox": [float(x), float(y), float(x + bw), float(y + bh)],
                    "polygon": _downsample_polygon(norm_pts),
                    "is_placeholder": True,
                }
            )
        return detections

    def _draw_annotations(
        self,
        image_bgr: np.ndarray,
        detections: list[dict],
        is_placeholder: bool,
    ) -> np.ndarray:
        """Render semi-transparent segmentation masks, outlines, and labels."""
        canvas = image_bgr.copy()
        overlay = image_bgr.copy()
        h, w = canvas.shape[:2]

        for det in detections:
            cls = det["class_name"]
            color = CLASS_COLORS_BGR.get(cls, DEFAULT_COLOR_BGR)
            pts = np.array(
                [[int(px * w), int(py * h)] for px, py in det["polygon"]],
                dtype=np.int32,
            )
            if len(pts) >= 3:
                cv2.fillPoly(overlay, [pts], color)
                cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

            x1, y1, _, _ = [int(v) for v in det["bbox"]]
            prefix = "[PLACEHOLDER] " if is_placeholder else ""
            label = f"{prefix}{cls.upper()} {det['confidence']*100:.0f}% ({det['severity']})"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty = max(th + 8, y1)
            cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 10, ty + 2), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, ty - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.addWeighted(overlay, 0.38, canvas, 0.62, 0, canvas)

        if is_placeholder:
            banner = "UNTRAINED PLACEHOLDER MODE - NOT REAL MODEL OUTPUT"
            cv2.rectangle(canvas, (0, 0), (w, 28), (24, 92, 190), -1)
            cv2.putText(
                canvas,
                banner,
                (10, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return canvas

"""Dataset conversion, inspection, and leakage-free 70/20/10 split utilities.

Used by `training/train.ipynb` to convert heterogeneous road-damage datasets
(COCO polygon JSON, binary pixel masks, and existing YOLO labels) into a
unified 2-class YOLOv8-seg dataset:
    0: pothole
    1: crack
"""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


CLASS_MAP = {0: "pothole", 1: "crack"}


def binary_mask_to_yolo_polygons(
    mask_path: Path,
    class_id: int,
    min_contour_area: float = 25.0,
    approx_eps_ratio: float = 0.004,
) -> list[str]:
    """Convert a binary crack/pothole mask image into YOLO-seg polygon label lines.

    Args:
        mask_path: Path to grayscale/binary mask image (white > 127 = foreground).
        class_id: Target YOLO class ID (0 for pothole, 1 for crack).
        min_contour_area: Minimum contour pixel area to keep.
        approx_eps_ratio: Polygon simplification ratio relative to perimeter.

    Returns:
        List of YOLO-seg label lines: `<class_id> x1 y1 x2 y2 ...`.
    """
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Cannot read mask image: {mask_path}")

    h, w = mask.shape[:2]
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    lines: list[str] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_contour_area:
            continue
        epsilon = approx_eps_ratio * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True).reshape(-1, 2)
        if len(approx) < 3:
            continue

        coords: list[str] = []
        for x, y in approx:
            nx = max(0.0, min(1.0, float(x) / w))
            ny = max(0.0, min(1.0, float(y) / h))
            coords.append(f"{nx:.6f} {ny:.6f}")
        lines.append(f"{class_id} " + " ".join(coords))
    return lines


def coco_json_to_yolo_seg(
    coco_json_path: Path,
    output_labels_dir: Path,
    category_to_target_id: dict[str, int],
) -> int:
    """Convert COCO instance-segmentation JSON annotations to YOLO-seg `.txt` files.

    Returns number of label files written.
    """
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cat_id_map: dict[int, int] = {}
    for cat in coco.get("categories", []):
        name = str(cat.get("name", "")).strip().lower()
        if name in category_to_target_id:
            cat_id_map[int(cat["id"])] = category_to_target_id[name]

    images_by_id = {int(img["id"]): img for img in coco.get("images", [])}
    anns_by_img: dict[int, list[str]] = {img_id: [] for img_id in images_by_id}

    for ann in coco.get("annotations", []):
        cat_id = int(ann.get("category_id", -1))
        if cat_id not in cat_id_map:
            continue
        target_cls = cat_id_map[cat_id]
        img_info = images_by_id.get(int(ann["image_id"]))
        if not img_info:
            continue
        w = float(img_info["width"])
        h = float(img_info["height"])

        seg = ann.get("segmentation", [])
        if not isinstance(seg, list):
            continue
        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6:
                continue
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            coords = [
                f"{max(0.0, min(1.0, float(x) / w)):.6f} {max(0.0, min(1.0, float(y) / h)):.6f}"
                for x, y in pts
            ]
            anns_by_img[int(ann["image_id"])].append(f"{target_cls} " + " ".join(coords))

    written = 0
    for img_id, lines in anns_by_img.items():
        stem = Path(images_by_id[img_id]["file_name"]).stem
        (output_labels_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        written += 1
    return written


def remap_yolo_label_file(
    label_path: Path,
    id_mapping: dict[int, int],
) -> list[str]:
    """Filter and remap class IDs in an existing YOLO-seg `.txt` label file."""
    if not label_path.is_file():
        return []
    kept: list[str] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 7:
            # A polygon needs class_id + at least 3 (x, y) pairs = 7 tokens
            continue
        src_cls = int(float(parts[0]))
        if src_cls not in id_mapping:
            continue
        kept.append(f"{id_mapping[src_cls]} " + " ".join(parts[1:]))
    return kept


def inspect_yolo_dataset(images_dir: Path, labels_dir: Path) -> dict:
    """Inspect image/label pairing, polygon validity, and per-class instance counts."""
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [p for p in images_dir.iterdir() if p.suffix.lower() in image_exts]
    class_counts: Counter[int] = Counter()
    missing_labels = 0
    empty_labels = 0
    invalid_coords = 0

    for img_path in images:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            missing_labels += 1
            continue
        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_labels += 1
            continue
        for ln in lines:
            parts = ln.split()
            cls_id = int(float(parts[0]))
            class_counts[cls_id] += 1
            coords = [float(v) for v in parts[1:]]
            if any(v < 0.0 or v > 1.0 for v in coords) or len(coords) < 6 or len(coords) % 2 != 0:
                invalid_coords += 1

    return {
        "total_images": len(images),
        "missing_labels": missing_labels,
        "empty_labels": empty_labels,
        "invalid_polygons": invalid_coords,
        "instance_counts": {CLASS_MAP.get(k, str(k)): v for k, v in sorted(class_counts.items())},
    }


def stratified_split_dataset(
    pairs: Iterable[tuple[Path, Path, str]],
    output_root: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, int]:
    """Split `(image_path, label_path, stratum_key)` strictly BEFORE augmentation.

    Default split: 70% train, 20% validation, 10% test.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    rng = random.Random(seed)
    grouped: dict[str, list[tuple[Path, Path]]] = {}
    for img_path, lbl_path, stratum in pairs:
        grouped.setdefault(str(stratum), []).append((img_path, lbl_path))

    for split in ("train", "val", "test"):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}
    for stratum, items in sorted(grouped.items()):
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        splits = {
            "train": items[:n_train],
            "val": items[n_train : n_train + n_val],
            "test": items[n_train + n_val :],
        }
        for split_name, split_items in splits.items():
            for idx, (img_p, lbl_p) in enumerate(split_items):
                dst_name = f"{stratum}_{img_p.stem}"
                shutil.copy2(img_p, output_root / "images" / split_name / f"{dst_name}{img_p.suffix.lower()}")
                shutil.copy2(lbl_p, output_root / "labels" / split_name / f"{dst_name}.txt")
                counts[split_name] += 1

    return counts

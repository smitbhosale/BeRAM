"""Tests for dataset conversion and leakage-free 70/20/10 splitting utilities."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from training.dataset_utils import (
    binary_mask_to_yolo_polygons,
    coco_json_to_yolo_seg,
    inspect_yolo_dataset,
    stratified_split_dataset,
)


def test_binary_mask_to_yolo_polygons(tmp_path: Path):
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, (20, 30), (70, 50), 255, -1)
    mask_path = tmp_path / "crack_mask.png"
    cv2.imwrite(str(mask_path), mask)

    lines = binary_mask_to_yolo_polygons(mask_path, class_id=1)
    assert len(lines) == 1
    parts = lines[0].split()
    assert parts[0] == "1"
    coords = [float(x) for x in parts[1:]]
    assert len(coords) >= 6 and len(coords) % 2 == 0
    assert all(0.0 <= c <= 1.0 for c in coords)


def test_coco_json_conversion_and_split(tmp_path: Path):
    coco_data = {
        "categories": [{"id": 1, "name": "pothole"}],
        "images": [{"id": 10, "file_name": "img_10.jpg", "width": 200, "height": 100}],
        "annotations": [
            {
                "id": 100,
                "image_id": 10,
                "category_id": 1,
                "segmentation": [[20, 20, 80, 20, 80, 60, 20, 60]],
            }
        ],
    }
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(json.dumps(coco_data), encoding="utf-8")

    labels_dir = tmp_path / "labels"
    written = coco_json_to_yolo_seg(coco_path, labels_dir, {"pothole": 0})
    assert written == 1
    assert (labels_dir / "img_10.txt").read_text(encoding="utf-8").startswith("0 ")

    # Build 10 synthetic pairs and verify 70/20/10 split
    raw_imgs = tmp_path / "raw_imgs"
    raw_lbls = tmp_path / "raw_lbls"
    raw_imgs.mkdir()
    raw_lbls.mkdir()
    pairs = []
    for i in range(10):
        img_p = raw_imgs / f"p_{i}.jpg"
        lbl_p = raw_lbls / f"p_{i}.txt"
        cv2.imwrite(str(img_p), np.zeros((64, 64, 3), dtype=np.uint8))
        lbl_p.write_text("0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n", encoding="utf-8")
        pairs.append((img_p, lbl_p, "pothole"))

    split_out = tmp_path / "split"
    counts = stratified_split_dataset(pairs, split_out)
    assert counts == {"train": 7, "val": 2, "test": 1}

    report = inspect_yolo_dataset(split_out / "images" / "train", split_out / "labels" / "train")
    assert report["total_images"] == 7
    assert report["invalid_polygons"] == 0
    assert report["instance_counts"]["pothole"] == 7

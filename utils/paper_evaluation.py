"""Frozen inference inputs and additive counts for the revised paper."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def ordered_images(image_dir: Path, split_file: Path | None = None) -> list[Path]:
    images = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    by_id = {path.stem: path for path in images}
    if len(images) != len(by_id):
        raise ValueError(f"Duplicate image IDs in {image_dir}")
    if split_file is not None:
        image_ids = []
        for value in split_file.read_text(encoding="utf-8-sig").splitlines():
            value = value.strip()
            if not value:
                continue
            if "/" in value or "\\" in value:
                raise ValueError(f"Expected a bare image ID or filename in {split_file}: {value}")
            image_ids.append(Path(value).stem)
        if len(image_ids) != len(set(image_ids)):
            raise ValueError(f"Duplicate image IDs in {split_file}")
        missing = set(image_ids) - by_id.keys()
        if missing:
            raise FileNotFoundError(f"Images listed in {split_file} are absent from {image_dir}: {sorted(missing)[:5]}")
        images = [by_id[sample_id] for sample_id in image_ids]
    if not images:
        raise ValueError(f"No evaluation images selected from {image_dir}")
    return images


def load_range_donors(csv_path: Path, image_ids: list[str]) -> dict[str, str]:
    """Load one frozen, within-split derangement without resampling."""
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"recipient_id", "donor_id"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected recipient_id and donor_id columns in {csv_path}")
        pairs = [(row["recipient_id"], row["donor_id"]) for row in reader]
    donors = dict(pairs)
    expected = set(image_ids)
    if len(pairs) != len(expected) or set(donors) != expected or set(donors.values()) != expected:
        raise ValueError(f"Donor CSV must map every selected image to exactly one distinct split image: {csv_path}")
    if any(recipient == donor for recipient, donor in donors.items()):
        raise ValueError(f"Recipient is also its own Q donor: {csv_path}")
    return donors


def _binary_boundary(mask: np.ndarray) -> np.ndarray:
    """Extract the one-pixel inner boundary, with a zero-valued exterior."""
    height, width = mask.shape
    padded = np.pad(mask, 1, mode="constant")
    eroded = np.ones_like(mask)
    for y in range(3):
        for x in range(3):
            eroded &= padded[y:y + height, x:x + width]
    return mask & ~eroded


def _dilate_two_pixels(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    padded = np.pad(mask, 2, mode="constant")
    dilated = np.zeros_like(mask)
    for y in range(-2, 3):
        for x in range(-2, 3):
            if x * x + y * y <= 4:
                y0, x0 = y + 2, x + 2
                dilated |= padded[y0:y0 + height, x0:x0 + width]
    return dilated


def boundary_counts(gt: np.ndarray, pred: np.ndarray, n_classes: int, ignore_index: int) -> np.ndarray:
    """Return matched prediction, matched truth, FP and FN counts for each class."""
    if pred.shape != gt.shape or gt.ndim != 2:
        raise ValueError(f"Expected equally shaped H×W label maps, got {gt.shape} and {pred.shape}")
    valid = gt != ignore_index
    result = np.zeros((4, n_classes), dtype=np.int64)
    for class_id in range(n_classes):
        predicted = _binary_boundary((pred == class_id) & valid)
        observed = _binary_boundary((gt == class_id) & valid)
        pred_total, gt_total = np.count_nonzero(predicted), np.count_nonzero(observed)
        if pred_total and gt_total:
            pred_match = np.count_nonzero(predicted & _dilate_two_pixels(observed))
            gt_match = np.count_nonzero(observed & _dilate_two_pixels(predicted))
        else:
            pred_match = gt_match = 0
        result[:, class_id] = pred_match, gt_match, pred_total - pred_match, gt_total - gt_match
    return result


def boundary_f1_from_counts(counts: np.ndarray) -> np.ndarray:
    """Compute F1 per class from counts pooled over all evaluation images."""
    pred_match, gt_match, fp, fn = counts
    precision = pred_match / np.maximum(pred_match + fp, 1)
    recall = gt_match / np.maximum(gt_match + fn, 1)
    return 2 * precision * recall / np.maximum(precision + recall, 1e-15)

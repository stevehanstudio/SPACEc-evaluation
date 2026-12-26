"""Shared helpers for local SPACEc evaluation runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

EVAL_ROOT = Path(__file__).resolve().parents[1]
PATHS_FILE = EVAL_ROOT / "configs" / "paths.yaml"


def load_paths() -> dict:
    if not PATHS_FILE.exists():
        raise FileNotFoundError(
            f"Missing {PATHS_FILE}. Copy configs/paths.example.yaml to configs/paths.yaml."
        )
    with PATHS_FILE.open() as fh:
        return yaml.safe_load(fh)


def roi_dir(paths: dict) -> Path:
    return Path(paths["validation_rois"]["directory"])


def load_roi_manifest(paths: dict) -> dict:
    return json.loads(Path(paths["validation_rois"]["metadata"]).read_text())


def load_roi_stack(paths: dict, roi: str) -> tuple[np.ndarray, list[str]]:
    import tifffile

    manifest = load_roi_manifest(paths)
    names = list(manifest[roi]["channels"])
    stack = tifffile.imread(roi_dir(paths) / f"{roi}.ome.tif")
    if stack.shape[0] != len(names):
        raise ValueError(f"{roi}: {stack.shape[0]} planes vs {len(names)} channel names")
    return stack, names


def load_production_mask(paths: dict, roi: str) -> np.ndarray:
    import tifffile

    return tifffile.imread(roi_dir(paths) / f"{roi}_mask_dapi_only.tif").astype(np.uint32)


def channel_index(names: list[str], channel: str) -> int:
    try:
        return names.index(channel)
    except ValueError as exc:
        raise KeyError(f"Channel {channel} not in {names}") from exc


def mask_areas(mask: np.ndarray) -> np.ndarray:
    counts = np.bincount(mask.ravel())
    if counts.size <= 1:
        return np.array([], dtype=np.int64)
    areas = counts[1:]
    return areas[areas > 0]


def equivalent_diameter(areas: np.ndarray) -> np.ndarray:
    return 2.0 * np.sqrt(areas / np.pi)


def touching_mask_percentage(mask: np.ndarray) -> float:
    labeled = mask > 0
    if not labeled.any():
        return 0.0
    touch = np.zeros(mask.shape, dtype=bool)
    touch[:, 1:] |= labeled[:, 1:] & labeled[:, :-1] & (mask[:, 1:] != mask[:, :-1])
    touch[:, :-1] |= labeled[:, 1:] & labeled[:, :-1] & (mask[:, 1:] != mask[:, :-1])
    touch[1:, :] |= labeled[1:, :] & labeled[:-1, :] & (mask[1:, :] != mask[:-1, :])
    touch[:-1, :] |= labeled[1:, :] & labeled[:-1, :] & (mask[1:, :] != mask[:-1, :])
    return 100.0 * float(touch.sum()) / float(labeled.sum())


def border_object_fraction(mask: np.ndarray) -> float:
    labels = np.unique(
        np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    )
    labels = labels[labels > 0]
    n = int(mask.max())
    if n == 0:
        return 0.0
    return float(len(labels)) / float(n)


def summarize_mask(mask: np.ndarray, pixel_size_um: float) -> dict:
    areas = mask_areas(mask)
    n_cells = int(areas.size)
    area_mm2 = (mask.shape[0] * pixel_size_um / 1000.0) * (
        mask.shape[1] * pixel_size_um / 1000.0
    )
    diam = equivalent_diameter(areas) if n_cells else np.array([])
    return {
        "n_cells": n_cells,
        "density_per_mm2": n_cells / area_mm2 if area_mm2 else 0.0,
        "median_area_px": float(np.median(areas)) if n_cells else 0.0,
        "median_area_um2": float(np.median(areas) * pixel_size_um**2) if n_cells else 0.0,
        "median_equivalent_diameter_px": float(np.median(diam)) if n_cells else 0.0,
        "median_equivalent_diameter_um": float(np.median(diam) * pixel_size_um)
        if n_cells
        else 0.0,
        "mask_coverage_frac": float((mask > 0).mean()),
        "touching_mask_pct": touching_mask_percentage(mask),
        "border_object_frac": border_object_fraction(mask),
        "roi_area_mm2": area_mm2,
    }


def relabel_consecutive(mask: np.ndarray) -> tuple[np.ndarray, int]:
    labels = np.unique(mask)
    labels = labels[labels > 0]
    mapping = np.zeros(int(mask.max()) + 1 if mask.size else 1, dtype=np.int32)
    mapping[labels] = np.arange(1, labels.size + 1, dtype=np.int32)
    return mapping[mask], int(labels.size)


def _label_overlap(ref: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref, n_ref = relabel_consecutive(ref)
    cand, n_cand = relabel_consecutive(cand)
    both = (ref > 0) & (cand > 0)
    if not both.any() or n_ref == 0 or n_cand == 0:
        return (
            np.zeros((n_ref + 1, n_cand + 1), dtype=np.int64),
            np.bincount(ref.ravel(), minlength=n_ref + 1),
            np.bincount(cand.ravel(), minlength=n_cand + 1),
        )
    keys = ref[both].astype(np.int64) * (n_cand + 1) + cand[both].astype(np.int64)
    overlap = np.bincount(keys, minlength=(n_ref + 1) * (n_cand + 1)).reshape(
        n_ref + 1, n_cand + 1
    )
    ref_area = np.bincount(ref.ravel(), minlength=n_ref + 1)
    cand_area = np.bincount(cand.ravel(), minlength=n_cand + 1)
    return overlap, ref_area, cand_area


def compare_masks(ref: np.ndarray, cand: np.ndarray, iou_thresh: float = 0.5) -> dict:
    overlap, ref_area, cand_area = _label_overlap(ref, cand)
    n_ref = int(ref_area.size - 1)
    n_cand = int(cand_area.size - 1)
    matched_ref = 0
    matched_cand = 0
    ious = []
    splits = 0
    merges = 0

    if n_ref and n_cand:
        for r in range(1, n_ref + 1):
            row = overlap[r, 1:]
            partners = np.flatnonzero(row > 0)
            if partners.size == 0:
                continue
            if partners.size > 1:
                # Count a split only when at least two partners each cover >=10% of the ref object.
                frac = row[partners] / max(ref_area[r], 1)
                if np.count_nonzero(frac >= 0.10) > 1:
                    splits += 1
            best = int(partners[np.argmax(row[partners])]) + 1
            inter = int(overlap[r, best])
            union = int(ref_area[r] + cand_area[best] - inter)
            iou = inter / union if union else 0.0
            ious.append(iou)
            if iou >= iou_thresh:
                matched_ref += 1

        for c in range(1, n_cand + 1):
            col = overlap[1:, c]
            partners = np.flatnonzero(col > 0)
            if partners.size > 1:
                frac = col[partners] / max(cand_area[c], 1)
                if np.count_nonzero(frac >= 0.10) > 1:
                    merges += 1
            if partners.size:
                best = int(partners[np.argmax(col[partners])]) + 1
                inter = int(overlap[best, c])
                union = int(ref_area[best] + cand_area[c] - inter)
                iou = inter / union if union else 0.0
                if iou >= iou_thresh:
                    matched_cand += 1

    inter_fg = int(((ref > 0) & (cand > 0)).sum())
    union_fg = int(((ref > 0) | (cand > 0)).sum())
    return {
        "n_ref": n_ref,
        "n_cand": n_cand,
        "object_matching_rate_ref": matched_ref / n_ref if n_ref else 0.0,
        "object_matching_rate_cand": matched_cand / n_cand if n_cand else 0.0,
        "mean_best_iou": float(np.mean(ious)) if ious else 0.0,
        "median_best_iou": float(np.median(ious)) if ious else 0.0,
        "foreground_iou": inter_fg / union_fg if union_fg else 0.0,
        "potential_splits": splits,
        "potential_merges": merges,
        "iou_threshold": iou_thresh,
    }


def percentile_normalize(image: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.5) -> np.ndarray:
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape, dtype=np.float32)
    lo, hi = np.percentile(finite, [p_lo, p_hi])
    if hi <= lo:
        return np.zeros(image.shape, dtype=np.float32)
    out = (image.astype(np.float32) - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0)


def outlines(mask: np.ndarray) -> np.ndarray:
    edge = np.zeros(mask.shape, dtype=bool)
    edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    edge[1:, :] |= mask[1:, :] != mask[:-1, :]
    return edge & ((mask > 0) | np.pad(mask[:, 1:] != mask[:, :-1], ((0, 0), (1, 0))))

#!/usr/bin/env python3
"""Prepare a local manual-validation review set. Does not assign expert labels."""

from __future__ import annotations

import json

import numpy as np
import tifffile

from eval_common import EVAL_ROOT, compare_masks, load_paths, load_production_mask

MASK_DIR = EVAL_ROOT / "results" / "masks"
OUT = EVAL_ROOT / "results" / "manual_validation"
PATCH = 256
N_RANDOM = 8
N_HIGH = 8
RNG = np.random.default_rng(20261226)
CATEGORIES = [
    "Acceptable segmentation",
    "Missed nucleus",
    "Over-segmentation",
    "Under-segmentation",
    "Incorrect boundary",
    "Artifact",
    "Uncertain",
]


def disagreement_score(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - compare_masks(a, b)["foreground_iou"]


def sample_patches(score_map: np.ndarray, n: int, high: bool) -> list[dict]:
    h, w = score_map.shape
    candidates = []
    for y in range(0, h - PATCH + 1, PATCH // 2):
        for x in range(0, w - PATCH + 1, PATCH // 2):
            candidates.append((float(score_map[y : y + PATCH, x : x + PATCH].mean()), y, x))
    if high:
        chosen = sorted(candidates, key=lambda t: t[0], reverse=True)[:n]
    else:
        idx = RNG.choice(len(candidates), size=min(n, len(candidates)), replace=False)
        chosen = [candidates[i] for i in idx]
    return [{"y": y, "x": x, "size": PATCH, "score": score} for score, y, x in chosen]


def main() -> None:
    paths = load_paths()
    OUT.mkdir(parents=True, exist_ok=True)
    review = {
        "categories": CATEGORIES,
        "note": "Random and high-disagreement samples are stored separately. No expert labels are pre-assigned.",
        "rois": {},
    }
    for roi in paths["validation_rois"]["names"]:
        prod = load_production_mask(paths, roi)
        b = tifffile.imread(MASK_DIR / f"{roi}__B_cpsam_dapi.tif")
        d = tifffile.imread(MASK_DIR / f"{roi}__D_cpsam_dapi_panck_vim.tif")
        f_path = MASK_DIR / f"{roi}__F_cpsam_dapi2.tif"
        f = tifffile.imread(f_path) if f_path.exists() else b
        disagree = ((prod > 0) != (b > 0)).astype(np.float32)
        disagree += ((b > 0) != (d > 0)).astype(np.float32)
        disagree += ((b > 0) != (f > 0)).astype(np.float32)
        random_samples = sample_patches(np.ones_like(disagree), N_RANDOM, high=False)
        high_samples = sample_patches(disagree, N_HIGH, high=True)
        review["rois"][roi] = {
            "representative_random": [
                {**s, "group": "representative_random", "id": f"{roi}_random_{i:02d}", "annotation": None}
                for i, s in enumerate(random_samples)
            ],
            "high_disagreement": [
                {**s, "group": "high_disagreement", "id": f"{roi}_high_{i:02d}", "annotation": None}
                for i, s in enumerate(high_samples)
            ],
        }
        print(
            f"{roi:9s} random={len(random_samples)} high={len(high_samples)} "
            f"B_vs_A_disagree={disagreement_score(prod, b):.3f}",
            flush=True,
        )
    (OUT / "review_set.json").write_text(json.dumps(review, indent=2))
    annotations = OUT / "annotations.json"
    if not annotations.exists():
        annotations.write_text(json.dumps({"annotations": {}, "categories": CATEGORIES}, indent=2))
    print(f"wrote {OUT / 'review_set.json'}")


if __name__ == "__main__":
    main()

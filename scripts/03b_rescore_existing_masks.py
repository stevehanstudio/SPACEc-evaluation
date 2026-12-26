#!/usr/bin/env python3
"""Rescore already written ROI masks after a metric fix."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import tifffile

from eval_common import EVAL_ROOT, compare_masks, load_paths, load_production_mask, summarize_mask

MASK_DIR = EVAL_ROOT / "results" / "masks"
OUT = EVAL_ROOT / "results" / "segmentation"
CONFIGS = [
    "B_cpsam_dapi",
    "C_cpsam_dapi_panck",
    "D_cpsam_dapi_panck_vim",
    "E_cpsam_dapi_panck_cd45ro",
]


def main() -> None:
    paths = load_paths()
    pixel = float(paths["sample"]["pixel_size_um"])
    rows = []
    for roi in paths["validation_rois"]["names"]:
        prod = load_production_mask(paths, roi)
        rec = summarize_mask(prod, pixel)
        rec.update({"roi": roi, "config": "A_production_dapi_only"})
        rows.append(rec)
        for cfg in CONFIGS:
            path = MASK_DIR / f"{roi}__{cfg}.tif"
            if not path.exists():
                continue
            mask = tifffile.imread(path)
            metrics = summarize_mask(mask, pixel)
            comparison = compare_masks(prod, mask)
            prev = OUT / cfg / roi / "metrics.json"
            extra = {}
            if prev.exists():
                old = json.loads(prev.read_text())
                extra = {
                    "runtime_s": old.get("runtime_s"),
                    "peak_gpu_alloc_gb": old.get("peak_gpu_alloc_gb"),
                    "peak_gpu_reserved_gb": old.get("peak_gpu_reserved_gb"),
                }
            rec = {"roi": roi, "config": cfg, **extra, **metrics, **comparison}
            rows.append(rec)
            print(roi, cfg, comparison)
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "segmentation_benchmark_rescored.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

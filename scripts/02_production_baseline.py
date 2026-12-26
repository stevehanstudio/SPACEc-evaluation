#!/usr/bin/env python3
"""Measure production DAPI-only masks on the validation ROIs and inspect DAPI2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_common import (
    EVAL_ROOT,
    channel_index,
    load_paths,
    load_production_mask,
    load_roi_manifest,
    load_roi_stack,
    percentile_normalize,
    summarize_mask,
)

OUT_DIR = EVAL_ROOT / "results" / "baseline"


def channel_stats(image: np.ndarray) -> dict:
    flat = image.astype(np.float64).ravel()
    positive = flat[flat > 0]
    return {
        "min": float(flat.min()),
        "p1": float(np.percentile(flat, 1)),
        "median": float(np.median(flat)),
        "p99": float(np.percentile(flat, 99)),
        "p995": float(np.percentile(flat, 99.5)),
        "max": float(flat.max()),
        "mean": float(flat.mean()),
        "frac_zero": float((flat == 0).mean()),
        "p99_over_median": float(np.percentile(flat, 99) / max(np.median(positive) if positive.size else 1.0, 1.0)),
    }


def main() -> None:
    paths = load_paths()
    pixel = float(paths["sample"]["pixel_size_um"])
    manifest = load_roi_manifest(paths)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    dapi_rows = []
    intensity_rows = []
    for roi in paths["validation_rois"]["names"]:
        stack, names = load_roi_stack(paths, roi)
        mask = load_production_mask(paths, roi)
        summary = summarize_mask(mask, pixel)
        summary.update(
            {
                "roi": roi,
                "origin_yx_level0": manifest[roi]["origin_yx_level0"],
                "size_px": int(manifest[roi]["size_px"]),
            }
        )
        rows.append(summary)

        dapi = stack[channel_index(names, "DAPI")]
        dapi2 = stack[channel_index(names, "DAPI2")]
        dapi_n = percentile_normalize(dapi)
        dapi2_n = percentile_normalize(dapi2)
        corr = float(np.corrcoef(dapi.ravel().astype(np.float64), dapi2.ravel().astype(np.float64))[0, 1])
        # Registration proxy: shift DAPI2 by +/- 2 px and keep the best correlation.
        best_shift = (0, 0)
        best_corr = corr
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                shifted = np.roll(np.roll(dapi2, dy, axis=0), dx, axis=1)
                c = float(
                    np.corrcoef(dapi.ravel().astype(np.float64), shifted.ravel().astype(np.float64))[0, 1]
                )
                if c > best_corr:
                    best_corr = c
                    best_shift = (dy, dx)
        dapi_rows.append(
            {
                "roi": roi,
                "dapi_dapi2_corr": corr,
                "best_shift_yx": list(best_shift),
                "best_shift_corr": best_corr,
                "dapi": channel_stats(dapi),
                "dapi2": channel_stats(dapi2),
                "normalized_mae": float(np.mean(np.abs(dapi_n - dapi2_n))),
            }
        )

        inside = mask > 0
        for marker in ["DAPI", "DAPI2", "PANCK", "VIM", "CD45RO", "CD45"]:
            plane = stack[channel_index(names, marker)]
            intensity_rows.append(
                {
                    "roi": roi,
                    "marker": marker,
                    "mean_in_mask": float(plane[inside].mean()) if inside.any() else 0.0,
                    "mean_out_mask": float(plane[~inside].mean()) if (~inside).any() else 0.0,
                    "in_out_ratio": float(plane[inside].mean() / max(plane[~inside].mean(), 1e-6))
                    if inside.any()
                    else 0.0,
                }
            )

    baseline = pd.DataFrame(rows)
    baseline.to_csv(OUT_DIR / "production_roi_baseline.csv", index=False)
    (OUT_DIR / "dapi2_inspection.json").write_text(json.dumps(dapi_rows, indent=2))
    pd.DataFrame(intensity_rows).to_csv(OUT_DIR / "production_mask_marker_enrichment.csv", index=False)
    print(baseline.to_string(index=False))
    print(json.dumps(dapi_rows, indent=2))


if __name__ == "__main__":
    main()

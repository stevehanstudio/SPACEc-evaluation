#!/usr/bin/env python3
"""Exploratory DAPI + DAPI2 combination feasibility. No new segmentation runs."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

from eval_common import (
    EVAL_ROOT,
    channel_index,
    load_paths,
    load_roi_stack,
    match_objects_one_to_one,
    percentile_normalize,
)

FIG = EVAL_ROOT / "figures" / "dapi_comparison"
OUT = EVAL_ROOT / "results" / "combined_dapi_feasibility"
MASK_DIR = EVAL_ROOT / "results" / "masks"
QUALITY = EVAL_ROOT / "results" / "dapi2_quality" / "summary.json"


def sbr(image: np.ndarray, mask: np.ndarray) -> dict:
    fg = image[mask > 0].astype(np.float64)
    bg = image[mask == 0].astype(np.float64)
    return {
        "fg_median": float(np.median(fg)),
        "bg_median": float(np.median(bg)),
        "sbr": float(np.median(fg) / max(np.median(bg), 1.0)),
    }


def preview(roi, dapi, dapi2, pixel):
    d1 = percentile_normalize(dapi)
    d2 = percentile_normalize(dapi2)
    j = np.maximum(d1, d2)
    k = 0.5 * (d1 + d2)
    l = 0.7 * d1 + 0.3 * d2
    cy, cx, half = 2048, 2048, 308
    crop = (slice(cy - half, cy + half), slice(cx - half, cx + half))
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    for ax, img, title in zip(
        axes,
        [d1, d2, j, k, l],
        ["DAPI", "DAPI2", "J max", "K equal average", "L 0.7 DAPI + 0.3 DAPI2"],
    ):
        ax.imshow(img[crop], cmap="gray")
        ax.set_title(title, fontsize=9)
        ax.set_axis_off()
    fig.suptitle(f"{roi} combination previews, independently normalized channels, 200 µm field")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{roi}_combination_previews.png", dpi=130)
    plt.close(fig)
    _ = pixel


def complementary(mask_b, mask_f, dapi, dapi2):
    matched = match_objects_one_to_one(mask_b, mask_f)
    b_only = matched["unmatched_ref"]
    f_only = matched["unmatched_cand"]
    b_c = matched["ref_relabelled"]
    f_c = matched["cand_relabelled"]
    def stats(mask, labels, image):
        vals = []
        for lab in labels:
            pix = mask == lab
            if pix.any():
                vals.append(float(image[pix].mean()))
        return {
            "n": len(vals),
            "median_mean_intensity": float(np.median(vals)) if vals else 0.0,
        }
    return {
        "b_only_on_dapi": stats(b_c, b_only, dapi),
        "b_only_on_dapi2": stats(b_c, b_only, dapi2),
        "f_only_on_dapi": stats(f_c, f_only, dapi),
        "f_only_on_dapi2": stats(f_c, f_only, dapi2),
        "n_matched": matched["n_matched"],
        "n_b": matched["n_ref"],
        "n_f": matched["n_cand"],
    }


def main() -> None:
    paths = load_paths()
    pixel = float(paths["sample"]["pixel_size_um"])
    quality = json.loads(QUALITY.read_text()) if QUALITY.exists() else {}
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for roi in paths["validation_rois"]["names"]:
        stack, names = load_roi_stack(paths, roi)
        dapi = stack[channel_index(names, "DAPI")]
        dapi2 = stack[channel_index(names, "DAPI2")]
        mask_b = tifffile.imread(MASK_DIR / f"{roi}__B_cpsam_dapi.tif")
        mask_f = tifffile.imread(MASK_DIR / f"{roi}__F_cpsam_dapi2.tif")
        rec = {
            "roi": roi,
            "dapi_sbr_on_B": sbr(dapi, mask_b),
            "dapi2_sbr_on_B": sbr(dapi2, mask_b),
            "dapi_sbr_on_F": sbr(dapi, mask_f),
            "dapi2_sbr_on_F": sbr(dapi2, mask_f),
            "dapi_ceiling_frac": float((dapi >= 65535).mean()),
            "dapi2_ceiling_frac": float((dapi2 >= 65535).mean()),
            "registration": quality.get(roi, {}).get("registration", {}),
            "boundary": {
                "dapi": quality.get(roi, {}).get("dapi_boundary", {}),
                "dapi2": quality.get(roi, {}).get("dapi2_boundary", {}),
            },
            "complementary_unmatched": complementary(mask_b, mask_f, dapi, dapi2),
            "normalization_note": "DAPI and DAPI2 have different dynamic ranges; any combination needs per-channel normalization.",
        }
        preview(roi, dapi, dapi2, pixel)
        summary[roi] = rec
        print(
            f"{roi} DAPI SBR={rec['dapi_sbr_on_B']['sbr']:.2f} "
            f"DAPI2 SBR={rec['dapi2_sbr_on_B']['sbr']:.2f} "
            f"F-only DAPI median={rec['complementary_unmatched']['f_only_on_dapi']['median_mean_intensity']:.0f}",
            flush=True,
        )
    (OUT / "feasibility.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

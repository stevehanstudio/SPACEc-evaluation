#!/usr/bin/env python3
"""Compare production, Cellpose-SAM DAPI, and Cellpose-SAM DAPI2 with one-to-one matching."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile

from eval_common import (
    EVAL_ROOT,
    border_label_set,
    channel_index,
    compare_masks,
    label_means,
    load_paths,
    load_production_mask,
    load_roi_stack,
    match_objects_one_to_one,
    outlines,
    percentile_normalize,
    split_merge_counts,
    summarize_mask,
)

MASK_DIR = EVAL_ROOT / "results" / "masks"
OUT = EVAL_ROOT / "results" / "dapi2_comparison"
FIG = EVAL_ROOT / "figures" / "dapi2_comparison"
EDGE_MARGIN = 16


def load_mask(roi: str, config: str, paths: dict) -> np.ndarray:
    if config == "A_production":
        return load_production_mask(paths, roi)
    return tifffile.imread(MASK_DIR / f"{roi}__{config}.tif").astype(np.uint32)


def summarize_match(ref: np.ndarray, cand: np.ndarray, image: np.ndarray, pixel: float) -> dict:
    matched = match_objects_one_to_one(ref, cand, iou_thresh=0.5)
    splits = split_merge_counts(ref, cand)
    phase1 = compare_masks(ref, cand)
    ref_c = matched["ref_relabelled"]
    cand_c = matched["cand_relabelled"]
    edge_ref = border_label_set(ref_c, EDGE_MARGIN)
    edge_cand = border_label_set(cand_c, EDGE_MARGIN)
    unmatched_ref_edge = sum(1 for i in matched["unmatched_ref"] if i in edge_ref)
    unmatched_cand_edge = sum(1 for i in matched["unmatched_cand"] if i in edge_cand)
    disps = [m["centroid_disp_px"] for m in matched["matches"]]
    area_diffs = [m["area_diff"] for m in matched["matches"]]
    sat = (image >= 65535).astype(np.float64)
    sat_frac = label_means(cand_c, sat)
    sat_unmatched_cand = [float(sat_frac[cid]) for cid in matched["unmatched_cand"] if cid < sat_frac.size]
    sat_matched_cand = [float(sat_frac[m["cand_id"]]) for m in matched["matches"] if m["cand_id"] < sat_frac.size]
    interior_unmatched_ref = matched["n_unmatched_ref"] - unmatched_ref_edge
    interior_unmatched_cand = matched["n_unmatched_cand"] - unmatched_cand_edge
    return {
        "n_ref": matched["n_ref"],
        "n_cand": matched["n_cand"],
        "n_matched": matched["n_matched"],
        "denominator_ref": matched["denominator_ref"],
        "denominator_cand": matched["denominator_cand"],
        "match_rate_ref": matched["match_rate_ref"],
        "match_rate_cand": matched["match_rate_cand"],
        "n_unmatched_ref": matched["n_unmatched_ref"],
        "n_unmatched_cand": matched["n_unmatched_cand"],
        "unmatched_ref_edge": unmatched_ref_edge,
        "unmatched_cand_edge": unmatched_cand_edge,
        "unmatched_ref_interior": interior_unmatched_ref,
        "unmatched_cand_interior": interior_unmatched_cand,
        "median_centroid_disp_px": float(np.median(disps)) if disps else 0.0,
        "median_centroid_disp_um": float(np.median(disps) * pixel) if disps else 0.0,
        "mean_centroid_disp_px": float(np.mean(disps)) if disps else 0.0,
        "median_area_diff_px": float(np.median(area_diffs)) if area_diffs else 0.0,
        "median_abs_area_diff_px": float(np.median(np.abs(area_diffs))) if area_diffs else 0.0,
        "potential_splits": splits["potential_splits"],
        "potential_merges": splits["potential_merges"],
        "foreground_iou": phase1["foreground_iou"],
        "mean_unmatched_cand_sat_frac": float(np.mean(sat_unmatched_cand)) if sat_unmatched_cand else 0.0,
        "mean_matched_cand_sat_frac": float(np.mean(sat_matched_cand)) if sat_matched_cand else 0.0,
        "matching": matched["matching"],
        "iou_threshold": 0.5,
        "edge_margin_px": EDGE_MARGIN,
        "matches": matched["matches"],
        "unmatched_ref": matched["unmatched_ref"],
        "unmatched_cand": matched["unmatched_cand"],
    }


def save_panel(roi: str, dapi: np.ndarray, dapi2: np.ndarray, masks: dict) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    dapi_n = percentile_normalize(dapi)
    dapi2_n = percentile_normalize(dapi2)
    cy, cx, half = 2048, 2048, 384
    crop = (slice(cy - half, cy + half), slice(cx - half, cx + half))
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes[0, 0].imshow(dapi_n, cmap="gray")
    axes[0, 0].set_title("DAPI")
    axes[0, 1].imshow(dapi2_n, cmap="gray")
    axes[0, 1].set_title("DAPI2")
    colors = {"A_production": (1.0, 0.85, 0.1), "B_cpsam_dapi": (0.1, 0.9, 1.0), "F_cpsam_dapi2": (1.0, 0.2, 0.2)}
    titles = {"A_production": "A production", "B_cpsam_dapi": "B DAPI", "F_cpsam_dapi2": "F DAPI2"}
    for ax, key in zip(axes[1], ["A_production", "B_cpsam_dapi", "F_cpsam_dapi2"]):
        base = dapi2_n if key == "F_cpsam_dapi2" else dapi_n
        rgb = np.dstack([base[crop], base[crop], base[crop]])
        rgb[outlines(masks[key][crop])] = colors[key]
        ax.imshow(rgb)
        ax.set_title(titles[key])
    overlay = np.dstack([dapi_n[crop], dapi_n[crop], dapi_n[crop]])
    overlay[outlines(masks["B_cpsam_dapi"][crop])] = (0.1, 0.9, 1.0)
    overlay[outlines(masks["F_cpsam_dapi2"][crop])] = (1.0, 0.2, 0.2)
    axes[0, 2].imshow(overlay)
    axes[0, 2].set_title("B cyan / F red")
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.suptitle(roi)
    fig.tight_layout()
    fig.savefig(FIG / f"{roi}_abf.png", dpi=140)
    plt.close(fig)


def main() -> None:
    paths = load_paths()
    pixel = float(paths["sample"]["pixel_size_um"])
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    pairs = [
        ("A_production", "B_cpsam_dapi", "DAPI"),
        ("A_production", "F_cpsam_dapi2", "DAPI2"),
        ("B_cpsam_dapi", "F_cpsam_dapi2", "DAPI2"),
    ]
    for roi in paths["validation_rois"]["names"]:
        stack, names = load_roi_stack(paths, roi)
        dapi = stack[channel_index(names, "DAPI")]
        dapi2 = stack[channel_index(names, "DAPI2")]
        masks = {
            "A_production": load_mask(roi, "A_production", paths),
            "B_cpsam_dapi": load_mask(roi, "B_cpsam_dapi", paths),
            "F_cpsam_dapi2": load_mask(roi, "F_cpsam_dapi2", paths),
        }
        for cfg, mask in masks.items():
            rec = summarize_mask(mask, pixel)
            rec.update({"roi": roi, "config": cfg, "comparison": "mask_summary"})
            rows.append(rec)
        for ref_name, cand_name, image_name in pairs:
            image = dapi2 if image_name == "DAPI2" else dapi
            detail = summarize_match(masks[ref_name], masks[cand_name], image, pixel)
            slim = {k: v for k, v in detail.items() if k not in {"matches", "unmatched_ref", "unmatched_cand"}}
            slim.update({"roi": roi, "ref": ref_name, "cand": cand_name, "comparison": f"{ref_name}_vs_{cand_name}"})
            rows.append(slim)
            (OUT / f"{roi}__{ref_name}_vs_{cand_name}.json").write_text(json.dumps(detail, indent=2))
            print(
                f"{roi:9s} {ref_name} vs {cand_name}: matched={detail['n_matched']} "
                f"rate_ref={detail['match_rate_ref']:.3f} unmatched_cand={detail['n_unmatched_cand']} "
                f"disp={detail['median_centroid_disp_px']:.2f}px",
                flush=True,
            )
        save_panel(roi, dapi, dapi2, masks)
    pd.DataFrame(rows).to_csv(OUT / "abf_comparison.csv", index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

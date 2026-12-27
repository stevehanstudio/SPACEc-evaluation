#!/usr/bin/env python3
"""Detailed DAPI versus DAPI2 comparison figures using existing B and F masks."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.patches import Patch

from eval_common import (
    EVAL_ROOT,
    channel_index,
    load_paths,
    load_roi_manifest,
    load_roi_stack,
    match_objects_one_to_one,
    outlines,
    percentile_normalize,
)

FIG = EVAL_ROOT / "figures" / "dapi_comparison"
MASK_DIR = EVAL_ROOT / "results" / "masks"
SCALES_UM = [500, 200, 100, 50]


def shared_limits(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    both = np.concatenate([a.ravel(), b.ravel()])
    lo, hi = np.percentile(both, [1.0, 99.5])
    return float(lo), float(max(hi, lo + 1))


def show(ax, image, title, vmin=None, vmax=None):
    if image.ndim == 2:
        ax.imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
    else:
        ax.imshow(image)
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()


def add_bar(ax, pixel_um: float, length_um: float) -> None:
    length_px = length_um / pixel_um
    h = ax.images[0].get_array().shape[0]
    ax.plot([12, 12 + length_px], [h - 14, h - 14], color="white", linewidth=3)
    ax.text(12, h - 20, f"{int(length_um)} µm", color="white", fontsize=8)


def field_slice(center_yx: tuple[int, int], size_px: int, shape: tuple[int, int]):
    cy, cx = center_yx
    half = size_px // 2
    y0 = int(np.clip(cy - half, 0, shape[0] - size_px))
    x0 = int(np.clip(cx - half, 0, shape[1] - size_px))
    return slice(y0, y0 + size_px), slice(x0, x0 + size_px), y0, x0


def disagreement_rgb(mask_b: np.ndarray, mask_f: np.ndarray) -> np.ndarray:
    rgb = np.zeros(mask_b.shape + (3,), dtype=np.float32)
    both = (mask_b > 0) & (mask_f > 0)
    rgb[both] = (0.7, 0.7, 0.7)
    rgb[(mask_b > 0) & (mask_f == 0)] = (0.1, 0.9, 1.0)
    rgb[(mask_f > 0) & (mask_b == 0)] = (1.0, 0.2, 0.2)
    return rgb


def save_panel(roi, dapi, dapi2, mask_b, mask_f, crop, scale_um, pixel, shared: bool, origin) -> dict:
    sl_y, sl_x, y0, x0 = crop
    d1 = dapi[sl_y, sl_x]
    d2 = dapi2[sl_y, sl_x]
    b = mask_b[sl_y, sl_x]
    f = mask_f[sl_y, sl_x]
    if shared:
        vmin, vmax = shared_limits(dapi, dapi2)
        d1s, d2s = d1, d2
        tag = "shared"
    else:
        vmin = vmax = None
        d1s = percentile_normalize(d1)
        d2s = percentile_normalize(d2)
        tag = "independent"
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    show(axes[0, 0], d1s, "A. DAPI", vmin, vmax)
    show(axes[0, 1], d2s, "B. DAPI2", vmin, vmax)
    rgb_b = np.dstack([percentile_normalize(d1)] * 3)
    rgb_b[outlines(b)] = (0.1, 0.9, 1.0)
    show(axes[0, 2], rgb_b, "C. B DAPI boundaries")
    rgb_f = np.dstack([percentile_normalize(d2)] * 3)
    rgb_f[outlines(f)] = (1.0, 0.2, 0.2)
    show(axes[1, 0], rgb_f, "D. F DAPI2 boundaries")
    show(axes[1, 1], disagreement_rgb(b, f), "E. cyan=B only, red=F only, gray=both")
    overlay = np.dstack([percentile_normalize(d1)] * 3)
    overlay[outlines(b)] = (0.1, 0.9, 1.0)
    overlay[outlines(f)] = (1.0, 0.2, 0.2)
    show(axes[1, 2], overlay, "F. B cyan / F red on DAPI")
    for ax in axes.ravel():
        add_bar(ax, pixel, 50 if scale_um <= 100 else 100)
    fig.legend(
        handles=[
            Patch(facecolor=(0.1, 0.9, 1.0), label="B DAPI"),
            Patch(facecolor=(1.0, 0.2, 0.2), label="F DAPI2"),
            Patch(facecolor=(0.7, 0.7, 0.7), label="Both foreground"),
        ],
        loc="lower center",
        ncol=3,
    )
    fig.suptitle(
        f"{roi} {scale_um} µm field, {tag} limits; local YX=({y0},{x0}); "
        f"slide YX=({origin[0]+y0},{origin[1]+x0})"
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    path = FIG / f"{roi}_{scale_um}um_{tag}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return {"path": str(path), "y0": y0, "x0": x0, "scale_um": scale_um, "limits": tag}


def main() -> None:
    paths = load_paths()
    pixel = float(paths["sample"]["pixel_size_um"])
    manifest = load_roi_manifest(paths)
    FIG.mkdir(parents=True, exist_ok=True)
    records = []
    for roi in paths["validation_rois"]["names"]:
        stack, names = load_roi_stack(paths, roi)
        dapi = stack[channel_index(names, "DAPI")]
        dapi2 = stack[channel_index(names, "DAPI2")]
        mask_b = tifffile.imread(MASK_DIR / f"{roi}__B_cpsam_dapi.tif")
        mask_f = tifffile.imread(MASK_DIR / f"{roi}__F_cpsam_dapi2.tif")
        matched = match_objects_one_to_one(mask_b, mask_f)
        # Choose a disagreement-rich center from unmatched F objects when available.
        origin = manifest[roi]["origin_yx_level0"]
        if matched["unmatched_cand"]:
            lab = matched["unmatched_cand"][len(matched["unmatched_cand"]) // 2]
            ys, xs = np.nonzero(matched["cand_relabelled"] == lab)
            center = (int(ys.mean()), int(xs.mean()))
        else:
            center = (2048, 2048)
        for scale in SCALES_UM:
            size_px = int(round(scale / pixel))
            crop = field_slice(center, size_px, dapi.shape)
            for shared in (True, False):
                rec = save_panel(roi, dapi, dapi2, mask_b, mask_f, crop, scale, pixel, shared, origin)
                rec["roi"] = roi
                rec["center_local_yx"] = list(center)
                records.append(rec)
        print(f"{roi} figures written around local {center}", flush=True)
    (EVAL_ROOT / "results" / "dapi_comparison_figures.json").write_text(json.dumps(records, indent=2))
    print(f"wrote {FIG}")


if __name__ == "__main__":
    main()

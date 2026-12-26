#!/usr/bin/env python3
"""Create local segmentation comparison figures with physical scale bars."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.patches import Rectangle

from eval_common import (
    EVAL_ROOT,
    channel_index,
    load_paths,
    load_production_mask,
    load_roi_stack,
    outlines,
    percentile_normalize,
)

FIG = EVAL_ROOT / "figures" / "segmentation"
MASK_DIR = EVAL_ROOT / "results" / "masks"
CONFIGS = [
    "B_cpsam_dapi",
    "C_cpsam_dapi_panck",
    "D_cpsam_dapi_panck_vim",
    "E_cpsam_dapi_panck_cd45ro",
]


def add_scalebar(ax, pixel_um: float, length_um: float = 100.0) -> None:
    length_px = length_um / pixel_um
    x0, y0 = 80, ax.get_images()[0].get_array().shape[0] - 120
    ax.add_patch(Rectangle((x0, y0), length_px, 18, color="white"))
    ax.text(x0, y0 - 20, f"{int(length_um)} µm", color="white", fontsize=9)


def overlay_outlines(base: np.ndarray, mask: np.ndarray, color: tuple[float, float, float]) -> np.ndarray:
    rgb = np.dstack([base, base, base])
    edge = outlines(mask)
    rgb[edge] = color
    return rgb


def disagreement_map(prod: np.ndarray, cand: np.ndarray) -> np.ndarray:
    rgb = np.zeros(prod.shape + (3,), dtype=np.float32)
    both = (prod > 0) & (cand > 0)
    only_prod = (prod > 0) & (cand == 0)
    only_cand = (cand > 0) & (prod == 0)
    rgb[both] = (0.7, 0.7, 0.7)
    rgb[only_prod] = (0.9, 0.2, 0.2)
    rgb[only_cand] = (0.2, 0.6, 1.0)
    return rgb


def save_roi_panel(roi: str, paths: dict) -> None:
    pixel = float(paths["sample"]["pixel_size_um"])
    stack, names = load_roi_stack(paths, roi)
    dapi = percentile_normalize(stack[channel_index(names, "DAPI")])
    panck = percentile_normalize(stack[channel_index(names, "PANCK")])
    vim = percentile_normalize(stack[channel_index(names, "VIM")])
    cd45ro = percentile_normalize(stack[channel_index(names, "CD45RO")])
    composite = np.dstack([panck, vim, cd45ro])
    prod = load_production_mask(paths, roi)
    cand_path = MASK_DIR / f"{roi}__B_cpsam_dapi.tif"
    cand = tifffile.imread(cand_path) if cand_path.exists() else np.zeros_like(prod)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes[0, 0].imshow(dapi, cmap="gray")
    axes[0, 0].set_title(f"{roi}: DAPI")
    axes[0, 1].imshow(composite)
    axes[0, 1].set_title("PanCK / VIM / CD45RO")
    axes[0, 2].imshow(overlay_outlines(dapi, prod, (1.0, 0.85, 0.1)))
    axes[0, 2].set_title("Production outlines")
    axes[1, 0].imshow(overlay_outlines(dapi, cand, (0.1, 0.9, 1.0)))
    axes[1, 0].set_title("Cellpose-SAM DAPI outlines")
    axes[1, 1].imshow(disagreement_map(prod, cand))
    axes[1, 1].set_title("Disagreement: red=prod only, blue=SAM only")
    # Magnified crop from the ROI center, biased toward tissue.
    cy, cx, half = 2048, 2048, 384
    crop = (slice(cy - half, cy + half), slice(cx - half, cx + half))
    mag = overlay_outlines(dapi[crop], prod[crop], (1.0, 0.85, 0.1))
    mag[outlines(cand[crop])] = (0.1, 0.9, 1.0)
    axes[1, 2].imshow(mag)
    axes[1, 2].set_title("Center crop: production yellow, SAM cyan")
    for ax in axes.ravel():
        ax.set_axis_off()
        add_scalebar(ax, pixel, 100 if ax is not axes[1, 2] else 50)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{roi}_comparison.png", dpi=140)
    plt.close(fig)

    # Config strip for the same center crop.
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    axes[0].imshow(overlay_outlines(dapi[crop], prod[crop], (1.0, 0.85, 0.1)))
    axes[0].set_title("A production")
    for ax, cfg in zip(axes[1:], CONFIGS):
        path = MASK_DIR / f"{roi}__{cfg}.tif"
        mask = tifffile.imread(path) if path.exists() else np.zeros_like(prod)
        ax.imshow(overlay_outlines(dapi[crop], mask[crop], (0.1, 0.9, 1.0)))
        ax.set_title(cfg.replace("_", " "))
    for ax in axes:
        ax.set_axis_off()
        add_scalebar(ax, pixel, 50)
    fig.tight_layout()
    fig.savefig(FIG / f"{roi}_config_strip.png", dpi=140)
    plt.close(fig)


def save_dapi2_panel(roi: str, paths: dict) -> None:
    stack, names = load_roi_stack(paths, roi)
    dapi = percentile_normalize(stack[channel_index(names, "DAPI")])
    dapi2 = percentile_normalize(stack[channel_index(names, "DAPI2")])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(dapi, cmap="gray")
    axes[0].set_title("DAPI R01")
    axes[1].imshow(dapi2, cmap="gray")
    axes[1].set_title("DAPI2 R06")
    axes[2].imshow(np.dstack([dapi, dapi2, np.zeros_like(dapi)]))
    axes[2].set_title("Overlay: DAPI red, DAPI2 green")
    for ax in axes:
        ax.set_axis_off()
        add_scalebar(ax, float(paths["sample"]["pixel_size_um"]))
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{roi}_dapi_vs_dapi2.png", dpi=140)
    plt.close(fig)


def main() -> None:
    paths = load_paths()
    for roi in paths["validation_rois"]["names"]:
        save_dapi2_panel(roi, paths)
        if (MASK_DIR / f"{roi}__B_cpsam_dapi.tif").exists():
            save_roi_panel(roi, paths)
    print(f"wrote figures to {FIG}")


if __name__ == "__main__":
    main()

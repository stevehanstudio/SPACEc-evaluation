#!/usr/bin/env python3
"""Generate 1/2/3 µm nuclear expansion masks from configuration B."""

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
    channel_index,
    expand_nuclear_mask,
    expansion_metrics,
    load_paths,
    load_roi_stack,
    outlines,
    percentile_normalize,
)

MASK_DIR = EVAL_ROOT / "results" / "masks"
EXP_DIR = EVAL_ROOT / "results" / "expansion"
FIG = EVAL_ROOT / "figures" / "expansion"
OUT = EVAL_ROOT / "results" / "expansion"
DISTANCES_UM = {"G_expand_1um": 1.0, "H_expand_2um": 2.0, "I_expand_3um": 3.0}


def save_expansion_figure(roi: str, dapi: np.ndarray, nuclear: np.ndarray, expanded: dict[str, np.ndarray], pixel: float) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    dapi_n = percentile_normalize(dapi)
    cy, cx, half = 2048, 2048, 256
    crop = (slice(cy - half, cy + half), slice(cx - half, cx + half))
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes[0, 0].imshow(dapi_n[crop], cmap="gray")
    axes[0, 0].contour(nuclear[crop] > 0, levels=[0.5], colors="cyan", linewidths=0.4)
    axes[0, 0].set_title("B nuclear boundaries")
    for ax, key, color in zip(
        axes[0, 1:],
        ["G_expand_1um", "H_expand_2um"],
        ["yellow", "orange"],
    ):
        ax.imshow(dapi_n[crop], cmap="gray")
        ax.contour(nuclear[crop] > 0, levels=[0.5], colors="cyan", linewidths=0.4)
        ax.contour(expanded[key][crop] > 0, levels=[0.5], colors=color, linewidths=0.4)
        ax.set_title(f"{key} + nuclear")
    ring = (expanded["I_expand_3um"][crop] > 0) & (nuclear[crop] == 0)
    rgb = np.dstack([dapi_n[crop], dapi_n[crop], dapi_n[crop]])
    rgb[ring] = (0.2, 0.8, 0.3)
    rgb[outlines(nuclear[crop])] = (0.1, 0.9, 1.0)
    rgb[outlines(expanded["I_expand_3um"][crop])] = (1.0, 0.4, 0.1)
    axes[1, 0].imshow(rgb)
    axes[1, 0].set_title("I added rings")
    # Neighbor competition: pixels within 3 µm of any nucleus, colored by assigned label parity.
    assigned = expanded["I_expand_3um"][crop]
    compete = np.zeros(assigned.shape + (3,), dtype=np.float32)
    compete[assigned > 0] = (0.3, 0.3, 0.3)
    # Highlight interfaces where expanded labels touch.
    touch = outlines(assigned)
    compete[touch] = (1.0, 0.2, 0.8)
    axes[1, 1].imshow(compete)
    axes[1, 1].set_title("I neighbor interfaces")
    axes[1, 2].imshow(dapi_n[crop], cmap="gray")
    axes[1, 2].contour(expanded["I_expand_3um"][crop] > 0, levels=[0.5], colors="orange", linewidths=0.4)
    axes[1, 2].set_title("I expanded boundaries")
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.suptitle(f"{roi}: nuclear expansion from B; pixel {pixel} µm")
    fig.tight_layout()
    fig.savefig(FIG / f"{roi}_expansion.png", dpi=140)
    plt.close(fig)


def main() -> None:
    paths = load_paths()
    pixel = float(paths["sample"]["pixel_size_um"])
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for roi in paths["validation_rois"]["names"]:
        nuclear = tifffile.imread(MASK_DIR / f"{roi}__B_cpsam_dapi.tif").astype(np.uint32)
        # Preserve original nuclear masks separately.
        tifffile.imwrite(EXP_DIR / f"{roi}__B_nuclear.tif", nuclear)
        stack, names = load_roi_stack(paths, roi)
        dapi = stack[channel_index(names, "DAPI")]
        expanded_masks = {}
        for cfg, dist_um in DISTANCES_UM.items():
            radius_px = dist_um / pixel
            expanded, info = expand_nuclear_mask(nuclear, radius_px)
            if not info["identity_preserved"]:
                raise RuntimeError(f"{roi} {cfg}: label identity was not preserved")
            tifffile.imwrite(EXP_DIR / f"{roi}__{cfg}.tif", expanded)
            metrics = expansion_metrics(nuclear, expanded, radius_px, pixel)
            metrics.update({"roi": roi, "config": cfg, "distance_um": dist_um, **info})
            rows.append(metrics)
            expanded_masks[cfg] = expanded
            (OUT / f"{roi}__{cfg}.json").write_text(json.dumps(metrics, indent=2))
            print(
                f"{roi:9s} {cfg:16s} coverage={metrics['mask_coverage_frac']:.3f} "
                f"touch={metrics['touching_mask_pct']:.1f}% "
                f"eff={metrics['median_effective_expansion_um']:.2f}µm "
                f"limited={metrics['crowding_limited_frac']:.2f}",
                flush=True,
            )
        save_expansion_figure(roi, dapi, nuclear, expanded_masks, pixel)
    pd.DataFrame(rows).to_csv(OUT / "expansion_metrics.csv", index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

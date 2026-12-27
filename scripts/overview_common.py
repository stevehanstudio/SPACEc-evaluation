"""Shared helpers for local whole-slide overview figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zarr
from matplotlib.patches import Patch, Rectangle

from eval_common import EVAL_ROOT, load_paths, percentile_normalize

LEVEL = "4"
ROI_COLORS = {
    "lymphoid": "#00E5FF",
    "vascular": "#FF4DFF",
    "invasive": "#FFE14D",
    "epithelial_surface": "#FF6B35",
}


def open_image(paths: dict):
    return zarr.open(paths["images"]["celldive_zarr"], mode="r")


def load_level(paths: dict, level: str = LEVEL) -> np.ndarray:
    image = open_image(paths)
    return np.asarray(image[level])


def slide_factors(paths: dict, overview_hw: tuple[int, int]) -> tuple[float, float]:
    h0, w0 = paths["sample"]["image_shape_cyx"][1:]
    h, w = overview_hw
    return h0 / h, w0 / w


def display_limits(image: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.5) -> tuple[float, float]:
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(finite, [p_lo, p_hi])
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def add_scalebar(ax, pixel_um: float, length_um: float = 2000.0) -> None:
    length_px = length_um / pixel_um
    height = ax.get_images()[0].get_array().shape[0]
    y = height - max(int(0.04 * height), 20)
    ax.add_patch(Rectangle((30, y), length_px, max(int(0.012 * height), 6), color="white"))
    ax.text(30, y - 8, f"{int(length_um)} µm", color="white", fontsize=8)


def add_orientation(ax) -> None:
    ax.set_xlabel("X (downsampled px, origin top-left, X right)")
    ax.set_ylabel("Y (downsampled px, origin top-left, Y down)")


def add_roi_boxes(ax, paths: dict, factors: tuple[float, float], extra: dict | None = None) -> None:
    manifest = json.loads(Path(paths["validation_rois"]["metadata"]).read_text())
    fy, fx = factors
    items = dict(manifest)
    if extra:
        items.update(extra)
    for name, meta in items.items():
        y0, x0 = meta["origin_yx_level0"]
        size = int(meta["size_px"])
        color = ROI_COLORS.get(name, "white")
        ax.add_patch(
            Rectangle((x0 / fx, y0 / fy), size / fx, size / fy, fill=False, edgecolor=color, linewidth=1.6)
        )
        ax.text(x0 / fx + 4, y0 / fy + 14, name, color=color, fontsize=8, weight="bold")


def save_gray_channel(path: Path, image: np.ndarray, title: str, pixel_um: float, vmin: float, vmax: float) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(title)
    add_orientation(ax)
    add_scalebar(ax, pixel_um)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def composite_rgb(channels: list[np.ndarray]) -> np.ndarray:
    return np.dstack([percentile_normalize(ch) for ch in channels])


def save_composite(
    path: Path,
    rgb: np.ndarray,
    title: str,
    legend_labels: list[tuple[str, str]],
    pixel_um: float,
    paths: dict,
    factors: tuple[float, float],
    draw_rois: bool,
    extra_rois: dict | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8.5))
    ax.imshow(rgb)
    ax.set_title(title)
    add_orientation(ax)
    add_scalebar(ax, pixel_um)
    if draw_rois:
        add_roi_boxes(ax, paths, factors, extra=extra_rois)
    handles = [Patch(facecolor=color, edgecolor="none", label=label) for label, color in legend_labels]
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)

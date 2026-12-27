#!/usr/bin/env python3
"""Compare DAPI and DAPI2 image quality on the three validation ROIs."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, sobel, uniform_filter
from skimage.registration import phase_cross_correlation

from eval_common import (
    EVAL_ROOT,
    channel_index,
    load_paths,
    load_production_mask,
    load_roi_stack,
    outlines,
    percentile_normalize,
)

FIG = EVAL_ROOT / "figures" / "dapi2_quality"
OUT = EVAL_ROOT / "results" / "dapi2_quality"
UINT16_MAX = 65535


def intensity_stats(image: np.ndarray, mask: np.ndarray) -> dict:
    img = image.astype(np.float64)
    fg = img[mask > 0]
    bg = img[mask == 0]
    sat = img >= UINT16_MAX
    p = np.percentile(img, [0.5, 1, 50, 99, 99.5, 99.9])
    return {
        "min": float(img.min()),
        "max": float(img.max()),
        "mean": float(img.mean()),
        "p0_5": float(p[0]),
        "p1": float(p[1]),
        "p50": float(p[2]),
        "p99": float(p[3]),
        "p99_5": float(p[4]),
        "p99_9": float(p[5]),
        "dynamic_range_p99_5_minus_p0_5": float(p[4] - p[0]),
        "background_mean": float(bg.mean()) if bg.size else 0.0,
        "background_median": float(np.median(bg)) if bg.size else 0.0,
        "foreground_mean": float(fg.mean()) if fg.size else 0.0,
        "foreground_median": float(np.median(fg)) if fg.size else 0.0,
        "saturated_pixel_pct": 100.0 * float(sat.mean()),
        "saturated_foreground_pct": 100.0 * float(sat[mask > 0].mean()) if np.any(mask > 0) else 0.0,
        "display_clip_p99_5_pct": 100.0 * float((img > p[4]).mean()),
        "acquisition_saturation_is_uint16_max": True,
    }


def local_contrast(image: np.ndarray, size: int = 15) -> float:
    img = image.astype(np.float32)
    mean = uniform_filter(img, size=size)
    mean_sq = uniform_filter(img * img, size=size)
    var = np.clip(mean_sq - mean * mean, 0, None)
    return float(np.median(np.sqrt(var)))


def boundary_visibility(image: np.ndarray, mask: np.ndarray) -> dict:
    img = gaussian_filter(image.astype(np.float32), 1.0)
    mag = np.hypot(sobel(img, axis=0), sobel(img, axis=1))
    edge = outlines(mask)
    interior = mask > 0
    return {
        "median_gradient_on_nuclear_boundary": float(np.median(mag[edge])) if edge.any() else 0.0,
        "median_gradient_in_nuclei": float(np.median(mag[interior])) if interior.any() else 0.0,
        "boundary_to_interior_gradient_ratio": (
            float(np.median(mag[edge]) / max(np.median(mag[interior]), 1e-6)) if edge.any() and interior.any() else 0.0
        ),
    }


def adjacent_nuclear_separation(image: np.ndarray, mask: np.ndarray) -> dict:
    """Measure intensity valleys between touching nuclear labels."""
    touch = np.zeros(mask.shape, dtype=bool)
    touch[:, 1:] |= (mask[:, 1:] > 0) & (mask[:, :-1] > 0) & (mask[:, 1:] != mask[:, :-1])
    touch[1:, :] |= (mask[1:, :] > 0) & (mask[:-1, :] > 0) & (mask[1:, :] != mask[:-1, :])
    if not touch.any():
        return {"n_touch_pixels": 0, "median_touch_intensity": 0.0, "median_nuclear_intensity": 0.0, "valley_ratio": 0.0}
    nuc = image[mask > 0].astype(np.float64)
    valley = image[touch].astype(np.float64)
    return {
        "n_touch_pixels": int(touch.sum()),
        "median_touch_intensity": float(np.median(valley)),
        "median_nuclear_intensity": float(np.median(nuc)),
        "valley_ratio": float(np.median(valley) / max(np.median(nuc), 1.0)),
    }


def local_registration(dapi: np.ndarray, dapi2: np.ndarray, block: int = 512) -> dict:
    shifts = []
    h, w = dapi.shape
    for y in range(0, h - block + 1, block):
        for x in range(0, w - block + 1, block):
            a = dapi[y : y + block, x : x + block].astype(np.float32)
            b = dapi2[y : y + block, x : x + block].astype(np.float32)
            shift, error, _ = phase_cross_correlation(a, b, upsample_factor=10)
            shifts.append(
                {
                    "y": y,
                    "x": x,
                    "shift_y": float(shift[0]),
                    "shift_x": float(shift[1]),
                    "error": float(error),
                    "disp": float(np.hypot(shift[0], shift[1])),
                }
            )
    disp = [s["disp"] for s in shifts]
    global_shift, global_error, _ = phase_cross_correlation(
        dapi.astype(np.float32), dapi2.astype(np.float32), upsample_factor=10
    )
    corr = float(np.corrcoef(dapi.ravel().astype(np.float64), dapi2.ravel().astype(np.float64))[0, 1])
    return {
        "global_shift_yx": [float(global_shift[0]), float(global_shift[1])],
        "global_error": float(global_error),
        "pearson_r": corr,
        "n_blocks": len(shifts),
        "median_local_disp_px": float(np.median(disp)) if disp else 0.0,
        "max_local_disp_px": float(np.max(disp)) if disp else 0.0,
        "blocks": shifts,
    }


def shared_limits(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    both = np.concatenate([a.ravel(), b.ravel()])
    lo, hi = np.percentile(both, [1.0, 99.5])
    return float(lo), float(hi)


def save_figures(roi: str, dapi: np.ndarray, dapi2: np.ndarray, pixel: float) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    lo, hi = shared_limits(dapi, dapi2)
    dapi_ind = percentile_normalize(dapi)
    dapi2_ind = percentile_normalize(dapi2)
    cy, cx, half = 2048, 2048, 384
    crop = (slice(cy - half, cy + half), slice(cx - half, cx + half))

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes[0, 0].imshow(dapi, cmap="gray", vmin=lo, vmax=hi)
    axes[0, 0].set_title("DAPI identical scale")
    axes[0, 1].imshow(dapi2, cmap="gray", vmin=lo, vmax=hi)
    axes[0, 1].set_title("DAPI2 identical scale")
    axes[0, 2].imshow(np.dstack([percentile_normalize(dapi, 1, 99.5), percentile_normalize(dapi2, 1, 99.5), np.zeros_like(dapi_ind)]))
    axes[0, 2].set_title("Overlay DAPI red / DAPI2 green")
    axes[1, 0].imshow(dapi_ind, cmap="gray")
    axes[1, 0].set_title("DAPI independent scale")
    axes[1, 1].imshow(dapi2_ind, cmap="gray")
    axes[1, 1].set_title("DAPI2 independent scale")
    axes[1, 2].imshow(
        np.dstack(
            [
                np.clip((dapi[crop] - lo) / max(hi - lo, 1), 0, 1),
                np.clip((dapi2[crop] - lo) / max(hi - lo, 1), 0, 1),
                np.zeros((2 * half, 2 * half)),
            ]
        )
    )
    axes[1, 2].set_title("Center crop identical scale")
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.suptitle(f"{roi}: DAPI vs DAPI2")
    fig.tight_layout()
    fig.savefig(FIG / f"{roi}_dapi_vs_dapi2_scales.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(dapi.ravel(), bins=256, range=(0, 65535), histtype="step", label="DAPI", color="cyan")
    axes[0].hist(dapi2.ravel(), bins=256, range=(0, 65535), histtype="step", label="DAPI2", color="orange")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].set_title(f"{roi} intensity histogram")
    axes[1].hist(dapi.ravel(), bins=128, range=(0, max(np.percentile(dapi, 99.9), 1)), histtype="step", label="DAPI")
    axes[1].hist(dapi2.ravel(), bins=128, range=(0, max(np.percentile(dapi2, 99.9), 1)), histtype="step", label="DAPI2")
    axes[1].legend()
    axes[1].set_title("Histogram to p99.9")
    fig.tight_layout()
    fig.savefig(FIG / f"{roi}_intensity_histograms.png", dpi=140)
    plt.close(fig)
    _ = pixel


def main() -> None:
    paths = load_paths()
    pixel = float(paths["sample"]["pixel_size_um"])
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for roi in paths["validation_rois"]["names"]:
        stack, names = load_roi_stack(paths, roi)
        dapi = stack[channel_index(names, "DAPI")]
        dapi2 = stack[channel_index(names, "DAPI2")]
        mask = load_production_mask(paths, roi)
        rec = {
            "roi": roi,
            "pixel_size_um": pixel,
            "dapi": intensity_stats(dapi, mask),
            "dapi2": intensity_stats(dapi2, mask),
            "dapi_local_contrast": local_contrast(dapi),
            "dapi2_local_contrast": local_contrast(dapi2),
            "dapi_boundary": boundary_visibility(dapi, mask),
            "dapi2_boundary": boundary_visibility(dapi2, mask),
            "dapi_separation": adjacent_nuclear_separation(dapi, mask),
            "dapi2_separation": adjacent_nuclear_separation(dapi2, mask),
            "registration": local_registration(dapi, dapi2),
        }
        summary[roi] = rec
        (OUT / f"{roi}.json").write_text(json.dumps(rec, indent=2))
        save_figures(roi, dapi, dapi2, pixel)
        print(
            f"{roi:9s} DAPI sat={rec['dapi']['saturated_pixel_pct']:.4f}% "
            f"DAPI2 sat={rec['dapi2']['saturated_pixel_pct']:.4f}% "
            f"corr={rec['registration']['pearson_r']:.3f} "
            f"shift={rec['registration']['global_shift_yx']}",
            flush=True,
        )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

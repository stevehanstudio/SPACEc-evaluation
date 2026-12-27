#!/usr/bin/env python3
"""Investigate the bright PanCK-positive lower tissue edge and propose a candidate ROI."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter

from eval_common import EVAL_ROOT, load_paths, percentile_normalize, roi_coordinate_record
from overview_common import load_level, open_image, slide_factors

FIG = EVAL_ROOT / "figures" / "epithelial_surface"
OUT = EVAL_ROOT / "results" / "epithelial_surface"
CANDIDATE_SIZE = 4096


def propose_window(panck: np.ndarray, dapi: np.ndarray, size_l4: int) -> tuple[int, int, float]:
    h, w = panck.shape
    cut = np.percentile(panck[panck > 0], 99) if np.any(panck > 0) else 0
    dens = uniform_filter((panck > cut).astype(np.float32), size=size_l4)
    # Restrict search to the lower tissue edge.
    dens[: int(0.80 * h), :] = 0
    half = size_l4 // 2
    dens[:half, :] = 0
    dens[-half:, :] = 0
    dens[:, :half] = 0
    dens[:, -half:] = 0
    cy, cx = np.unravel_index(int(np.argmax(dens)), dens.shape)
    return int(cy - half), int(cx - half), float(dens[cy, cx])


def save_crop_panel(path, planes, titles, pixel_um, scale_um):
    fig, axes = plt.subplots(1, len(planes), figsize=(3.2 * len(planes), 3.4))
    if len(planes) == 1:
        axes = [axes]
    for ax, plane, title in zip(axes, planes, titles):
        ax.imshow(percentile_normalize(plane), cmap="gray")
        ax.set_title(title, fontsize=9)
        ax.set_axis_off()
        length_px = scale_um / pixel_um
        h = plane.shape[0]
        ax.plot([8, 8 + length_px], [h - 10, h - 10], color="white", linewidth=2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    paths = load_paths()
    names = list(paths["channels"])
    pixel = float(paths["sample"]["pixel_size_um"])
    overview = load_level(paths)
    fy, fx = slide_factors(paths, overview.shape[1:])
    panck = overview[names.index("PANCK")]
    dapi = overview[names.index("DAPI")]
    vim = overview[names.index("VIM")]
    cd31 = overview[names.index("CD31")]
    size_l4 = max(int(round(CANDIDATE_SIZE / ((fy + fx) / 2.0))), 32)
    y4, x4, score = propose_window(panck, dapi, size_l4)
    y0 = int(round(y4 * fy))
    x0 = int(round(x4 * fx))
    h0, w0 = paths["sample"]["image_shape_cyx"][1:]
    y0 = int(np.clip(y0, 0, h0 - CANDIDATE_SIZE))
    x0 = int(np.clip(x0, 0, w0 - CANDIDATE_SIZE))

    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, plane, title in zip(axes, [panck, dapi, vim, cd31], ["PanCK", "DAPI", "VIM", "CD31"]):
        ax.imshow(percentile_normalize(plane), cmap="gray")
        ax.set_title(title)
        ax.add_patch(plt.Rectangle((x4, y4), size_l4, size_l4, fill=False, edgecolor="yellow", linewidth=1.5))
        ax.set_axis_off()
    fig.suptitle("Lower-edge candidate window on level-4 overview")
    fig.tight_layout()
    fig.savefig(FIG / "candidate_window_overview.png", dpi=130)
    plt.close(fig)

    image = open_image(paths)
    sl = (slice(None), slice(y0, y0 + CANDIDATE_SIZE), slice(x0, x0 + CANDIDATE_SIZE))
    crop = np.asarray(image["0"][sl])
    panck0 = crop[names.index("PANCK")]
    dapi0 = crop[names.index("DAPI")]
    vim0 = crop[names.index("VIM")]
    cd310 = crop[names.index("CD31")]
    dapi20 = crop[names.index("DAPI2")]

    stats = {
        "panck_min": int(panck0.min()),
        "panck_max": int(panck0.max()),
        "panck_p99_5": float(np.percentile(panck0, 99.5)),
        "panck_ceiling_frac": float((panck0 >= 65535).mean()),
        "panck_display_clip_p99_5_frac": float((panck0 > np.percentile(panck0, 99.5)).mean()),
        "dapi_max": int(dapi0.max()),
        "dapi_ceiling_frac": float((dapi0 >= 65535).mean()),
        "vim_p99": float(np.percentile(vim0, 99)),
        "cd31_p99": float(np.percentile(cd310, 99)),
        "panck_dapi_corr": float(np.corrcoef(panck0.ravel().astype(np.float64), dapi0.ravel().astype(np.float64))[0, 1]),
        "panck_vim_corr": float(np.corrcoef(panck0.ravel().astype(np.float64), vim0.ravel().astype(np.float64))[0, 1]),
        "panck_cd31_corr": float(np.corrcoef(panck0.ravel().astype(np.float64), cd310.ravel().astype(np.float64))[0, 1]),
    }

    # Multi-scale crops around the brightest PanCK pixel inside the candidate window.
    cy, cx = np.unravel_index(int(np.argmax(panck0)), panck0.shape)
    for scale_um in (500, 200, 100, 50):
        half = int(round((scale_um / pixel) / 2))
        ys = slice(max(cy - half, 0), min(cy + half, CANDIDATE_SIZE))
        xs = slice(max(cx - half, 0), min(cx + half, CANDIDATE_SIZE))
        save_crop_panel(
            FIG / f"magnified_{scale_um}um.png",
            [dapi0[ys, xs], dapi20[ys, xs], panck0[ys, xs], vim0[ys, xs], cd310[ys, xs]],
            ["DAPI", "DAPI2", "PanCK", "VIM", "CD31"],
            pixel,
            50 if scale_um <= 100 else 100,
        )

    sat = panck0 >= 65535
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(percentile_normalize(panck0), cmap="gray")
    ax.contour(sat, levels=[0.5], colors="red", linewidths=0.4)
    ax.set_title("PanCK display with level-0 ceiling contour")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(FIG / "panck_saturation_overlay.png", dpi=140)
    plt.close(fig)

    rec = roi_coordinate_record(
        "epithelial_surface",
        (y0, x0),
        CANDIDATE_SIZE,
        (h0, w0),
        pixel,
    )
    rec.update(
        {
            "status": "provisional candidate; not added to the production benchmark",
            "selection": "lower-edge window maximizing level-4 PanCK high-signal density",
            "density_score": score,
            "level4_origin_yx": [y4, x4],
            "brightest_panck_local_yx": [int(cy), int(cx)],
            "brightest_panck_slide_yx": [y0 + int(cy), x0 + int(cx)],
            "stats": stats,
            "interpretation_limit": "The structure is not assumed to be confirmed urothelium or malignancy.",
        }
    )
    (OUT / "epithelial_surface_candidate.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: rec[k] for k in ("y_start", "x_start", "y_end_exclusive", "x_end_exclusive", "density_score")}, indent=2))
    print(stats)
    print(f"wrote {FIG}")


if __name__ == "__main__":
    main()

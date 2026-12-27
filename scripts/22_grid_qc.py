"""Independent grid-artifact detection and a limited correction pilot."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from channel_meta import load_imaging_order, marker_map
from eval_common import EVAL_ROOT, load_paths
from grid_helpers import (
    apply_additive,
    apply_multiplicative,
    detrend,
    fft_period,
    grid_amplitude,
    notch_filter,
    profile_period,
    tile_template,
)
from multiscale_panels import generate_panels
from overview_common import load_level


AF647 = ["Ki67", "HLADR", "CD163", "CD11c", "CD14", "CD45RO"]
CONTROLS = ["DAPI", "CD45", "CD3E", "PANCK", "COL1A1"]


def main() -> None:
    paths = load_paths()
    by = marker_map(load_imaging_order(paths=paths))
    fig_dir = EVAL_ROOT / "figures" / "grid_qc"
    res_dir = EVAL_ROOT / "results" / "grid_qc"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    generate_panels(
        paths, AF647, [1331.2, 500], fig_dir / "af647",
        roi_name="lymphoid", ncols=6, norm_mode="independent",
        command="scripts/22_grid_qc.py af647",
    )
    generate_panels(
        paths, CONTROLS, [500], fig_dir / "controls",
        roi_name="lymphoid", ncols=5, norm_mode="independent",
        command="scripts/22_grid_qc.py controls",
    )

    overview = load_level(paths, "4")
    dapi = overview[0].astype(np.float32)
    tissue = dapi > np.percentile(dapi, 35)
    measurements = {}
    records = load_imaging_order(paths=paths)
    pixel = float(paths["sample"]["pixel_size_um"])
    fy = paths["sample"]["image_shape_cyx"][1] / overview.shape[1]
    fx = paths["sample"]["image_shape_cyx"][2] / overview.shape[2]
    for rec in records:
        marker = rec["marker"]
        img = overview[by[marker]["channel_index"]].astype(np.float32)
        det = detrend(img, tissue)
        row = np.median(det, axis=1)
        col = np.median(det, axis=0)
        py, sy = profile_period(row)
        px, sx = profile_period(col)
        info = fft_period(det)
        period_x = info.get("period_x_px")
        period_y = info.get("period_y_px")
        phase_x = int(np.argmax(col[: int(round(period_x))])) if period_x else None
        phase_y = int(np.argmax(row[: int(round(period_y))])) if period_y else None
        if period_x:
            physical = float(period_x * fx * pixel)
        elif period_y:
            physical = float(period_y * fy * pixel)
        else:
            physical = None
        measurements[marker] = {
            "round": rec["round"],
            "fluorophore": rec["fluorophore"],
            "row_period_l4": py,
            "row_score": sy,
            "col_period_l4": px,
            "col_score": sx,
            "fft": info,
            "dominant_horizontal_period_l4": period_x,
            "dominant_vertical_period_l4": period_y,
            "physical_period_um": physical,
            "phase_yx": [phase_y, phase_x],
            "reliability": "pending",
        }
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), facecolor="white")
        axes[0].plot(row)
        axes[0].set_title(f"{marker} row median residual")
        axes[1].plot(col)
        axes[1].set_title(f"{marker} column median residual")
        fig.tight_layout()
        fig.savefig(fig_dir / f"profiles_{marker}.png", dpi=130, facecolor="white")
        plt.close(fig)

    ref_period = measurements.get("Ki67", {}).get("dominant_horizontal_period_l4")
    if ref_period:
        ref_um = float(ref_period * fx * pixel)
        for rec in records:
            marker = rec["marker"]
            img = overview[by[marker]["channel_index"]].astype(np.float32)
            det = detrend(img, tissue)
            measurements[marker]["reference_period_amplitude"] = grid_amplitude(det, ref_period)
            physical = measurements[marker]["physical_period_um"]
            measurements[marker]["reliability"] = (
                "high" if physical and abs(physical - ref_um) < 40 else "low_or_biological"
            )
            measurements[marker]["reference_period_um"] = ref_um

    # solid gray rectangles: inspect unique values on Ki67 L4
    ki67 = overview[by["Ki67"]["channel_index"]]
    # find near-constant blocks
    local_mean = ndi.uniform_filter(ki67.astype(np.float32), 9)
    local_sq = ndi.uniform_filter(ki67.astype(np.float32) ** 2, 9)
    local_std = np.sqrt(np.maximum(local_sq - local_mean ** 2, 0))
    gray = local_std < 1.0
    gray_vals = ki67[gray]
    gray_info = {
        "fraction": float(gray.mean()),
        "unique_sample": [int(v) for v in np.unique(gray_vals)[:20]] if gray_vals.size else [],
        "median": float(np.median(gray_vals)) if gray_vals.size else None,
        "min": int(gray_vals.min()) if gray_vals.size else None,
        "max": int(gray_vals.max()) if gray_vals.size else None,
    }

    # limited correction pilot on a Ki67 L2 crop from lymphoid ROI
    from multiscale_panels import resolve_roi
    lymphoid = resolve_roi(paths, "lymphoid")
    rec_y, rec_x = int(lymphoid["y_start"] // 4), int(lymphoid["x_start"] // 4)
    image_l2 = load_level(paths, "2")
    # A 1024 px crop holds too few ~462 px tiles, so train on a larger neighboring window.
    train = image_l2[by["Ki67"]["channel_index"], rec_y : rec_y + 2048, rec_x : rec_x + 2048].astype(np.float32)
    hold = image_l2[by["Ki67"]["channel_index"], rec_y : rec_y + 1024, rec_x + 2048 : rec_x + 3072].astype(np.float32)
    if hold.size == 0 or hold.shape[1] < 256:
        hold = train[:1024, :1024]
        train = train[:, 1024:]
    fft_period_l4 = measurements["Ki67"]["fft"].get("period_x_px") or measurements["Ki67"]["fft"].get("period_y_px")
    period = fft_period_l4 or measurements["Ki67"]["col_period_l4"] or measurements["Ki67"]["row_period_l4"]
    # L4 scale is ~16 and L2 scale is 4, so L2 period = L4 period * 4
    period_l2 = (period * 4) if period else None
    col_profile = np.median(hold, axis=0)
    phase_x = int(np.argmax(col_profile[: int(round(period_l2))])) if period_l2 else 0
    phase = (0, phase_x)
    tmpl = tile_template(train, period_l2, phase) if period_l2 else None
    pilot = {"period_l4_measured": period, "period_l2": period_l2, "methods": {}}
    methods = {"A_original": hold}
    if tmpl is not None:
        add_img, add_field = apply_additive(hold, tmpl, period_l2, phase)
        mul_img, mul_field = apply_multiplicative(hold, tmpl, period_l2, phase)
        methods["B_additive"] = add_img
        methods["C_multiplicative"] = mul_img
        methods["D_template"] = add_img
        pilot["template_shape"] = list(tmpl.shape)
    methods["E_notch"] = notch_filter(hold, period_l2) if period_l2 else hold
    methods["F_basic"] = None  # skipped: no tile stack or flat-field frames

    limits = (float(np.percentile(hold, 1)), float(np.percentile(hold, 99.5)))
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5), facecolor="white")
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, img) in zip(axes.ravel(), methods.items()):
        if img is None:
            ax.set_title(f"{name}: skipped")
            continue
        ax.imshow(img, cmap="gray", vmin=limits[0], vmax=limits[1])
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
        amp = grid_amplitude(img, period_l2) if period_l2 else None
        pilot["methods"][name] = {
            "median": float(np.median(img)),
            "std": float(np.std(img)),
            "grid_peak": amp,
            "p99": float(np.percentile(img, 99)),
        }
    fig.tight_layout()
    fig.savefig(fig_dir / "correction_pilot_ki67.png", dpi=150, facecolor="white")
    plt.close(fig)

    record = {
        "measurements": measurements,
        "gray_regions": gray_info,
        "pilot": pilot,
        "tile_metadata": "Original acquisition tile coordinates and stitching offsets were not found.",
        "basic": "BaSiC was not run because the environment has no tile stack or flat-field frames, and the dependency was not installed.",
        "preliminary_estimates_not_used_as_truth": {
            "rendered_px": 26,
            "level4_px": 115,
            "level0_px": 1840,
            "um": 600,
        },
    }
    # Representative profile across multiple predicted intervals. Not a correction.
    l2 = load_level(paths, "2")[by["Ki67"]["channel_index"]].astype(np.float32)
    y = rec_y + 512
    x0 = rec_x
    prof = l2[y, x0 : x0 + 2048]
    period_l2 = float(period_l2) if period_l2 else None
    fig, ax = plt.subplots(figsize=(10, 3.2), facecolor="white")
    ax.plot(prof, color="black", lw=0.8)
    if period_l2:
        for k in range(0, 6):
            ax.axvline(k * period_l2, color="#CC3333", lw=0.7, alpha=0.7)
    ax.set_title("Ki67 level-2 horizontal profile across multiple predicted intervals")
    ax.set_xlabel("level-2 pixel")
    ax.set_ylabel("intensity")
    fig.tight_layout()
    fig.savefig(fig_dir / "ki67_seam_profile.png", dpi=140, facecolor="white")
    plt.close(fig)
    if period_l2:
        seams = []
        interiors = []
        for k in range(4):
            s = int(round(k * period_l2))
            e = int(round((k + 1) * period_l2))
            if e >= prof.size:
                break
            seams.append(float(prof[s]))
            interiors.append(float(np.median(prof[s + 20 : max(s + 21, e - 20)])))
        record["seam_profile"] = {
            "seam_values": seams,
            "interior_medians": interiors,
            "seam_brighter_fraction": float(np.mean(np.array(seams[: len(interiors)]) > np.array(interiors))) if interiors else None,
        }

    (res_dir / "grid_qc.json").write_text(json.dumps(record, indent=2))
    print("Grid QC complete")


if __name__ == "__main__":
    main()

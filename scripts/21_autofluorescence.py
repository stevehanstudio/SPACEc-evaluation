"""Exploratory suspected-autofluorescence investigation."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from channel_meta import channel_label, load_imaging_order
from eval_common import EVAL_ROOT, load_paths
from multiscale_panels import generate_panels
from overview_common import load_level, open_image


def region_stats(stack, mask):
    out = {}
    for i, img in enumerate(stack):
        vals = img[mask]
        if vals.size == 0:
            out[i] = {"n": 0}
            continue
        gy, gx = np.gradient(img.astype(np.float32))
        edge = np.hypot(gy, gx)[mask]
        out[i] = {
            "n": int(vals.size),
            "median": float(np.median(vals)),
            "p95": float(np.percentile(vals, 95)),
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "edge_median": float(np.median(edge)),
            "saturation_frac": float(np.mean(vals >= 65535)),
        }
    return out


def main() -> None:
    paths = load_paths()
    records = load_imaging_order(paths=paths)
    pixel = float(paths["sample"]["pixel_size_um"])
    fig_dir = EVAL_ROOT / "figures" / "autofluorescence"
    res_dir = EVAL_ROOT / "results" / "autofluorescence"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    image = open_image(paths)
    feature_path = EVAL_ROOT / "results" / "phase2c" / "suspected_feature.json"
    if not feature_path.exists():
        raise SystemExit(
            "Missing local results/phase2c/suspected_feature.json with level-4 y/x coordinates."
        )
    feature = json.loads(feature_path.read_text())
    l4_y, l4_x = feature["level4_yx"]
    fy = image["0"].shape[1] / image["4"].shape[1]
    fx = image["0"].shape[2] / image["4"].shape[2]
    l0_y = l4_y * fy
    l0_x = l4_x * fx
    size = 4096
    y0 = int(round(l0_y - size / 2))
    x0 = int(round(l0_x - size / 2))
    y0 = max(0, min(y0, image["0"].shape[1] - size))
    x0 = max(0, min(x0, image["0"].shape[2] - size))
    center = (y0 + size / 2.0, x0 + size / 2.0)

    roi_path = EVAL_ROOT / "results" / "phase2c" / "rois.json"
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    rois = json.loads(roi_path.read_text()) if roi_path.exists() else {}
    rois["suspected_autofluorescence"] = {
        "roi": "suspected_autofluorescence",
        "y_start": y0,
        "x_start": x0,
        "y_end_exclusive": y0 + size,
        "x_end_exclusive": x0 + size,
        "center_y": center[0],
        "center_x": center[1],
        "source": "phase2c exploratory window around verified L4 feature",
        "verified_l4_yx": [l4_y, l4_x],
        "verified_l0_yx": [l0_y, l0_x],
    }
    roi_path.write_text(json.dumps(rois, indent=2))

    markers = [rec["marker"] for rec in records]
    generate_panels(
        paths, markers, [1331.2, 500, 200, 100], fig_dir / "all_channels",
        roi_name="suspected_autofluorescence", center_yx=center, ncols=6,
        norm_mode="independent", command="scripts/21_autofluorescence.py all",
    )
    for rnd in sorted({rec["round"] for rec in records}):
        chans = [rec["marker"] for rec in records if rec["round"] == rnd]
        generate_panels(
            paths, chans, [500], fig_dir / "by_round",
            roi_name="suspected_autofluorescence", center_yx=center, ncols=5,
            norm_mode="independent", command=f"scripts/21_autofluorescence.py {rnd}",
            stem_prefix=f"{rnd}",
        )
    for fluor in ["AF488", "AF555", "AF647", "AF750"]:
        chans = [rec["marker"] for rec in records if rec["fluorophore"] == fluor]
        generate_panels(
            paths, chans, [500], fig_dir / "by_fluorophore",
            roi_name="suspected_autofluorescence", center_yx=center, ncols=6,
            norm_mode="independent", command=f"scripts/21_autofluorescence.py {fluor}",
            stem_prefix=fluor,
        )
    generate_panels(
        paths, ["DAPI", "DAPI2"], [500, 200], fig_dir / "dapi_compare",
        roi_name="suspected_autofluorescence", center_yx=center, ncols=2,
        norm_mode="independent", command="scripts/21_autofluorescence.py dapi",
    )
    generate_panels(
        paths, ["DAPI", "COL1A1", "CD45", "DAPI2"], [200, 100], fig_dir / "glow_zoom",
        roi_name="suspected_autofluorescence",
        center_yx=(center[0], center[1] - 400),
        ncols=4, norm_mode="independent",
        command="scripts/21_autofluorescence.py glow",
        stem_prefix="diffuse_glow",
    )
    generate_panels(
        paths, ["DAPI", "COL1A1", "CD45", "PANCK"], [200, 100], fig_dir / "textured_zoom",
        roi_name="suspected_autofluorescence",
        center_yx=(center[0], center[1] + 500),
        ncols=4, norm_mode="independent",
        command="scripts/21_autofluorescence.py textured",
        stem_prefix="textured_signal",
    )

    # Level-2 crop for quantitative comparison
    y2, x2 = y0 // 4, x0 // 4
    s2 = size // 4
    stack = np.asarray(image["2"][:, y2 : y2 + s2, x2 : x2 + s2])
    dapi = stack[0].astype(np.float32)
    col = stack[17].astype(np.float32)
    # diffuse glow: high COL1A1, relatively smooth
    smooth = ndi.gaussian_filter(col, 6)
    glow = (smooth > np.percentile(smooth, 92)) & (dapi > np.percentile(dapi, 20))
    # textured: high local variance in DAPI or COL1A1 near glow
    local_mean = ndi.uniform_filter(dapi, 7)
    local_sq = ndi.uniform_filter(dapi ** 2, 7)
    local_std = np.sqrt(np.maximum(local_sq - local_mean ** 2, 0))
    textured = (local_std > np.percentile(local_std, 85)) & ~glow
    unaffected = (dapi > np.percentile(dapi, 40)) & (smooth < np.percentile(smooth, 60))
    background = dapi < np.percentile(dapi, 10)

    # contact sheet of region masks
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), facecolor="white")
    for ax, mask, title in zip(
        axes,
        [glow, textured, unaffected, background],
        ["diffuse glow", "textured", "nearby tissue", "background"],
    ):
        ax.imshow(dapi, cmap="gray")
        ax.contour(mask, levels=[0.5], colors=["#FFD000"], linewidths=0.6)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(fig_dir / "region_masks.png", dpi=150, facecolor="white")
    plt.close(fig)

    stats = {
        "glow": region_stats(stack, glow),
        "textured": region_stats(stack, textured),
        "unaffected": region_stats(stack, unaffected),
        "background": region_stats(stack, background),
    }
    # cross-channel correspondence in glow vs unaffected
    corr = {}
    for name, mask in [("glow", glow), ("unaffected", unaffected)]:
        mat = np.corrcoef(stack[:, mask].astype(np.float64))
        corr[name] = mat.tolist()

    # candidate reversible masks, not applied to source
    sat = np.any(stack >= 65535, axis=0)
    invalid = np.all(stack == 0, axis=0)
    np.savez_compressed(
        res_dir / "candidate_masks.npz",
        suspected_autofluorescence=glow.astype(np.uint8),
        textured=textured.astype(np.uint8),
        saturated=sat.astype(np.uint8),
        invalid=invalid.astype(np.uint8),
    )

    # effect on existing ROI cell measurements if the production mask crop is available
    mask_effect = None
    try:
        from eval_common import load_production_mask
        # production masks exist only for the three validation ROIs; skip if this window is elsewhere
        mask_effect = {"note": "suspected_autofluorescence window is outside the three production ROI masks"}
    except Exception as exc:
        mask_effect = {"error": str(exc)}

    record = {
        "l4_yx": [l4_y, l4_x],
        "l0_feature_yx": [l0_y, l0_x],
        "window": rois["suspected_autofluorescence"],
        "pixel_size_um": pixel,
        "region_fractions": {
            "glow": float(glow.mean()),
            "textured": float(textured.mean()),
            "unaffected": float(unaffected.mean()),
            "background": float(background.mean()),
        },
        "stats_by_channel_index": stats,
        "channel_labels": [channel_label(rec) for rec in records],
        "cross_channel_corr": corr,
        "mask_effect": mask_effect,
        "interpretation_limit": "Masks are exploratory candidates and were not applied to source images.",
    }
    (res_dir / "autofluorescence.json").write_text(json.dumps(record, indent=2))
    print("Autofluorescence investigation complete")


if __name__ == "__main__":
    main()

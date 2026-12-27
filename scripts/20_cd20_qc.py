"""Exploratory CD20 fluorescence-contamination investigation."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

from channel_meta import load_imaging_order, marker_map
from eval_common import EVAL_ROOT, load_paths
from multiscale_panels import generate_panels, resolve_roi
from overview_common import load_level, open_image


AF555 = ["CD3E", "CD68", "CD20", "CD38", "COL1A1", "CD56"]
ROUND3 = ["DAPI", "ACTA2", "CD20", "CD163", "CD44"]
COMPARE = ["CD20", "CD3E", "CD68", "CD38", "COL1A1", "CD56", "ACTA2", "CD163", "CD44", "DAPI", "CD45"]


SAMPLE_N = 200000
SAMPLE_SEED = 11


def shared_constant_fill(stack, n_channels=6):
    """Pixels that share one identical value across the first channels."""
    ref = stack[0]
    same = np.ones(ref.shape, dtype=bool)
    for c in range(1, min(n_channels, stack.shape[0])):
        same &= stack[c] == ref
    return same


def sample_pair(a, b, mask, max_n=SAMPLE_N, seed=SAMPLE_SEED):
    idx = np.flatnonzero(mask.ravel())
    if idx.size > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(idx, size=max_n, replace=False)
    return a.ravel()[idx], b.ravel()[idx], int(idx.size), int(mask.sum())


def corr_pair(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    finite = np.isfinite(a) & np.isfinite(b)
    a, b = a[finite], b[finite]
    if a.size < 10 or np.std(a) == 0 or np.std(b) == 0:
        return {"pearson": None, "spearman": None, "n": int(a.size)}
    wins_a = np.minimum(a, np.percentile(a, 99.5))
    wins_b = np.minimum(b, np.percentile(b, 99.5))
    return {
        "pearson": float(pearsonr(a, b).statistic),
        "spearman": float(spearmanr(a, b).statistic),
        "winsor_pearson_p995": float(pearsonr(wins_a, wins_b).statistic),
        "n": int(a.size),
    }


def high_overlap(a, b, p=99.0):
    ta, tb = np.percentile(a, p), np.percentile(b, p)
    ha, hb = a >= ta, b >= tb
    inter = np.logical_and(ha, hb).sum()
    union = np.logical_or(ha, hb).sum()
    return float(inter / union) if union else 0.0


def shifted_corr(a, b, dy, dx):
    if dy >= 0:
        a2, b2 = a[dy:, :], b[: a.shape[0] - dy or None, :]
    else:
        a2, b2 = a[:dy, :], b[-dy:, :]
    if dx >= 0:
        a2, b2 = a2[:, dx:], b2[:, : a2.shape[1] - dx or None]
    else:
        a2, b2 = a2[:, :dx], b2[:, -dx:]
    return corr_pair(a2, b2)


def main() -> None:
    paths = load_paths()
    fig_dir = EVAL_ROOT / "figures" / "cd20_qc"
    res_dir = EVAL_ROOT / "results" / "cd20_qc"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    by = marker_map(load_imaging_order(paths=paths))

    rois = ["lymphoid", "vascular", "invasive", "epithelial_surface"]
    local = EVAL_ROOT / "results" / "phase2c" / "rois.json"
    if local.exists():
        extra = json.loads(local.read_text())
        for name in extra:
            if name not in rois:
                rois.append(name)

    for roi in rois:
        try:
            rec = resolve_roi(paths, roi)
        except KeyError:
            continue
        center = (rec["center_y"], rec["center_x"])
        generate_panels(
            paths, AF555, [500, 200], fig_dir / roi / "af555",
            roi_name=roi, center_yx=center, ncols=6, norm_mode="independent",
            command=f"scripts/20_cd20_qc.py {roi} af555",
        )
        generate_panels(
            paths, ROUND3, [500, 200], fig_dir / roi / "round3",
            roi_name=roi, center_yx=center, ncols=5, norm_mode="independent",
            command=f"scripts/20_cd20_qc.py {roi} round3",
        )

    overview = load_level(paths, "4")
    dapi = overview[by["DAPI"]["channel_index"]].astype(np.float32)
    fill = shared_constant_fill(overview)
    tissue = (dapi > np.percentile(dapi, 40)) & (~fill)
    background = (dapi <= np.percentile(dapi, 15)) & (~fill)
    results = {
        "sampling": {
            "level": 4,
            "max_n": SAMPLE_N,
            "seed": SAMPLE_SEED,
            "fill_rule": "identical value across the first six channels",
            "fill_fraction": float(fill.mean()),
        },
        "whole_slide_level4": {},
        "offsets": {},
        "roi_level2": {},
        "roi_level4": {},
    }
    cd20 = overview[by["CD20"]["channel_index"]].astype(np.float32)
    for marker in COMPARE:
        other = overview[by[marker]["channel_index"]].astype(np.float32)
        tissue_a, tissue_b, tissue_n, tissue_avail = sample_pair(cd20, other, tissue)
        back_a, back_b, back_n, back_avail = sample_pair(cd20, other, background)
        results["whole_slide_level4"][marker] = {
            "tissue": {**corr_pair(tissue_a, tissue_b), "available_n": tissue_avail, "sampled_n": tissue_n},
            "background": {**corr_pair(back_a, back_b), "available_n": back_avail, "sampled_n": back_n},
            "high_overlap_p99": high_overlap(cd20[tissue], other[tissue]),
        }
        results["offsets"][marker] = {
            f"{dy},{dx}": shifted_corr(
                np.where(fill, np.nan, cd20),
                np.where(fill, np.nan, other),
                dy,
                dx,
            )
            for dy, dx in ((0, 0), (0, 2), (2, 0), (0, 8), (8, 0))
        }

    # nuclear-density residual: subtract a linear DAPI fit, then correlate
    valid = ~fill
    dapi_f = dapi[valid]
    cd20_f = cd20[valid]
    if np.std(dapi_f) > 0:
        slope = np.cov(dapi_f, cd20_f)[0, 1] / np.var(dapi_f)
        resid = cd20_f - slope * dapi_f
        results["after_dapi_linear"] = {}
        for marker in COMPARE:
            other = overview[by[marker]["channel_index"]].astype(np.float32)[valid]
            a, b, n, avail = sample_pair(resid, other, np.ones(resid.shape, dtype=bool))
            results["after_dapi_linear"][marker] = {**corr_pair(a, b), "available_n": avail, "sampled_n": n}

    image = open_image(paths)
    roi_names = ["lymphoid", "vascular", "invasive", "epithelial_surface", "suspected_autofluorescence"]
    for roi in roi_names:
        try:
            rec = resolve_roi(paths, roi)
        except KeyError:
            continue
        y0, x0 = rec["y_start"] // 4, rec["x_start"] // 4
        y1, x1 = rec["y_end_exclusive"] // 4, rec["x_end_exclusive"] // 4
        crop = {
            m: np.asarray(image["2"][by[m]["channel_index"], y0:y1, x0:x1]).astype(np.float32)
            for m in COMPARE
        }
        fill_stack = np.asarray(image["2"][:6, y0:y1, x0:x1])
        fill_roi = shared_constant_fill(fill_stack)
        results["roi_level2"][roi] = {}
        for m in COMPARE:
            mask = ~fill_roi
            a, b, n, avail = sample_pair(crop["CD20"], crop[m], mask)
            results["roi_level2"][roi][m] = {**corr_pair(a, b), "available_n": avail, "sampled_n": n}
        y4, x4 = rec["y_start"] // 16, rec["x_start"] // 16
        y4e = int(np.ceil(rec["y_end_exclusive"] / 16))
        x4e = int(np.ceil(rec["x_end_exclusive"] / 16))
        roi_mask = np.zeros(dapi.shape, dtype=bool)
        roi_mask[y4:y4e, x4:x4e] = True
        results["roi_level4"][roi] = {}
        for m in COMPARE:
            other = overview[by[m]["channel_index"]].astype(np.float32)
            mask = roi_mask & (~fill)
            a, b, n, avail = sample_pair(cd20, other, mask)
            results["roi_level4"][roi][m] = {**corr_pair(a, b), "available_n": avail, "sampled_n": n}
        fig, ax = plt.subplots(figsize=(5, 4.5), facecolor="white")
        rng = np.random.default_rng(7)
        idx = rng.choice(crop["CD20"].size, size=min(20000, crop["CD20"].size), replace=False)
        ax.scatter(crop["CD3E"].ravel()[idx], crop["CD20"].ravel()[idx], s=2, alpha=0.2)
        ax.set_xlabel("CD3E")
        ax.set_ylabel("CD20")
        ax.set_title(f"{roi}: CD20 vs CD3E scatter")
        fig.tight_layout()
        fig.savefig(fig_dir / f"scatter_cd20_cd3e_{roi}.png", dpi=140, facecolor="white")
        plt.close(fig)

    (res_dir / "cd20_qc.json").write_text(json.dumps(results, indent=2))
    print("CD20 QC complete")


if __name__ == "__main__":
    main()

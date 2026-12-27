#!/usr/bin/env python3
"""Investigate configuration D extra objects relative to configuration B."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile

from scipy.ndimage import find_objects

from eval_common import (
    EVAL_ROOT,
    border_label_set,
    channel_index,
    label_means,
    load_paths,
    load_roi_stack,
    match_objects_one_to_one,
    object_centroids,
    outlines,
    percentile_normalize,
)

MASK_DIR = EVAL_ROOT / "results" / "masks"
OUT = EVAL_ROOT / "results" / "config_d_investigation"
FIG = EVAL_ROOT / "figures" / "config_d"
EDGE_MARGIN = 16
RNG = np.random.default_rng(20261226)


def object_features(mask: np.ndarray, labels: list[int], dapi: np.ndarray, vim: np.ndarray, panck: np.ndarray) -> list[dict]:
    rows = []
    h, w = mask.shape
    edge = border_label_set(mask, EDGE_MARGIN)
    areas = np.bincount(mask.ravel())
    cents = object_centroids(mask)
    dapi_mean = label_means(mask, dapi)
    vim_mean = label_means(mask, vim)
    panck_mean = label_means(mask, panck)
    slices = find_objects(mask)
    for lab in labels:
        if lab <= 0 or lab >= areas.size or areas[lab] == 0:
            continue
        sl = slices[lab - 1]
        if sl is None:
            continue
        local = mask[sl] == lab
        dapi_median = float(np.median(dapi[sl][local]))
        cy, cx = cents[lab]
        rows.append(
            {
                "label": int(lab),
                "area": int(areas[lab]),
                "centroid_y": cy,
                "centroid_x": cx,
                "dapi_mean": float(dapi_mean[lab]),
                "dapi_median": dapi_median,
                "vim_mean": float(vim_mean[lab]),
                "panck_mean": float(panck_mean[lab]),
                "edge": lab in edge,
                "touches_border": bool(
                    sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w
                ),
            }
        )
    return rows


def save_examples(roi: str, dapi: np.ndarray, vim: np.ndarray, mask_b: np.ndarray, mask_d: np.ndarray, samples: list[dict], tag: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    dapi_n = percentile_normalize(dapi)
    vim_n = percentile_normalize(vim)
    n = min(6, len(samples))
    if n == 0:
        return
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6))
    if n == 1:
        axes = np.array(axes).reshape(2, 1)
    half = 48
    h, w = dapi.shape
    for i, rec in enumerate(samples[:n]):
        cy, cx = int(rec["centroid_y"]), int(rec["centroid_x"])
        y0, y1 = max(cy - half, 0), min(cy + half, h)
        x0, x1 = max(cx - half, 0), min(cx + half, w)
        rgb = np.dstack([dapi_n[y0:y1, x0:x1], vim_n[y0:y1, x0:x1], np.zeros((y1 - y0, x1 - x0))])
        rgb[outlines(mask_b[y0:y1, x0:x1])] = (0.1, 0.9, 1.0)
        rgb[outlines(mask_d[y0:y1, x0:x1])] = (0.4, 1.0, 0.2)
        axes[0, i].imshow(dapi_n[y0:y1, x0:x1], cmap="gray")
        axes[0, i].set_title(f"DAPI id {rec['label']}")
        axes[1, i].imshow(rgb)
        axes[1, i].set_title("B cyan / D lime")
        for ax in (axes[0, i], axes[1, i]):
            ax.set_axis_off()
    fig.suptitle(f"{roi} {tag} D-only objects")
    fig.tight_layout()
    fig.savefig(FIG / f"{roi}_{tag}_examples.png", dpi=140)
    plt.close(fig)


def main() -> None:
    paths = load_paths()
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    for roi in paths["validation_rois"]["names"]:
        stack, names = load_roi_stack(paths, roi)
        dapi = stack[channel_index(names, "DAPI")]
        vim = stack[channel_index(names, "VIM")]
        panck = stack[channel_index(names, "PANCK")]
        mask_b = tifffile.imread(MASK_DIR / f"{roi}__B_cpsam_dapi.tif").astype(np.uint32)
        mask_d = tifffile.imread(MASK_DIR / f"{roi}__D_cpsam_dapi_panck_vim.tif").astype(np.uint32)
        matched = match_objects_one_to_one(mask_b, mask_d, iou_thresh=0.5)
        d_only = matched["unmatched_cand"]
        b_only = matched["unmatched_ref"]
        d_c = matched["cand_relabelled"]
        b_c = matched["ref_relabelled"]
        d_feat = object_features(d_c, d_only, dapi, vim, panck)
        b_feat = object_features(b_c, list(range(1, matched["n_ref"] + 1)), dapi, vim, panck)
        dapi_bg = float(np.median(dapi[mask_b == 0]))
        dapi_nuc = float(np.median(dapi[mask_b > 0]))
        vim_hi = float(np.percentile(vim, 90))
        n = len(d_feat)
        convincing = sum(1 for r in d_feat if r["dapi_median"] >= dapi_nuc * 0.6)
        weak = sum(1 for r in d_feat if r["dapi_median"] < dapi_bg * 1.5)
        high_vim = sum(1 for r in d_feat if r["vim_mean"] >= vim_hi)
        edge_n = sum(1 for r in d_feat if r["edge"])
        small = sum(1 for r in d_feat if r["area"] < 0.5 * np.median([x["area"] for x in b_feat])) if b_feat else 0
        summary = {
            "roi": roi,
            "n_b": matched["n_b"] if "n_b" in matched else matched["n_ref"],
            "n_d": matched["n_cand"],
            "n_matched": matched["n_matched"],
            "n_d_only": n,
            "n_b_only": len(b_only),
            "d_only_convincing_dapi": convincing,
            "d_only_weak_dapi": weak,
            "d_only_high_vim": high_vim,
            "d_only_edge": edge_n,
            "d_only_small_vs_b_median": small,
            "dapi_nuclear_median": dapi_nuc,
            "dapi_background_median": dapi_bg,
            "matching": matched["matching"],
            "denominator_b": matched["denominator_ref"],
            "denominator_d": matched["denominator_cand"],
        }
        summaries.append(summary)
        pd.DataFrame(d_feat).to_csv(OUT / f"{roi}_d_only_objects.csv", index=False)
        (OUT / f"{roi}_summary.json").write_text(json.dumps(summary, indent=2))

        random_idx = RNG.choice(len(d_feat), size=min(6, len(d_feat)), replace=False) if d_feat else []
        random_samples = [d_feat[i] for i in random_idx]
        ranked = sorted(d_feat, key=lambda r: r["dapi_median"], reverse=True)
        representative = ranked[:3] + sorted(d_feat, key=lambda r: r["vim_mean"], reverse=True)[:3]
        save_examples(roi, dapi, vim, b_c, d_c, random_samples, "random")
        save_examples(roi, dapi, vim, b_c, d_c, representative, "representative")
        print(
            f"{roi:9s} B={matched['n_ref']} D={matched['n_cand']} D-only={n} "
            f"convincingDAPI={convincing} weakDAPI={weak} highVIM={high_vim} edge={edge_n}",
            flush=True,
        )
    pd.DataFrame(summaries).to_csv(OUT / "config_d_summary.csv", index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

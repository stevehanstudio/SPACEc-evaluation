"""Exploratory all-channel correlation matrices with duplicate-pixel protection."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from channel_meta import load_imaging_order
from eval_common import EVAL_ROOT, load_paths
from multiscale_panels import resolve_roi
from overview_common import load_level


CATEGORIES = {
    "DAPI": "nuclear",
    "DAPI2": "nuclear",
    "CD45": "immune",
    "CD3E": "immune",
    "CD8a": "immune",
    "CD20": "immune",
    "CD38": "immune",
    "CD56": "immune",
    "CD45RO": "immune",
    "CD68": "myeloid",
    "CD163": "myeloid",
    "CD11c": "myeloid",
    "CD14": "myeloid",
    "HLADR": "myeloid",
    "Ki67": "functional",
    "CD44": "functional",
    "PANCK": "epithelial",
    "EPCAM": "epithelial",
    "VIM": "stromal",
    "ACTA2": "stromal",
    "COL1A1": "stromal",
    "PDGFRA": "stromal",
    "CD31": "vascular",
}


def pearson_matrix(data):
    return np.corrcoef(data)


def spearman_matrix(data):
    ranked = np.vstack([rankdata(row) for row in data])
    return np.corrcoef(ranked)


def sample_mask(mask, max_n=80000, seed=11):
    idx = np.flatnonzero(mask.ravel())
    if idx.size > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(idx, size=max_n, replace=False)
    return idx


def unique_union(masks):
    union = np.zeros_like(next(iter(masks.values())), dtype=bool)
    for mask in masks.values():
        union |= mask
    return union


def plot_matrix(mat, labels, title, path):
    fig, ax = plt.subplots(figsize=(8.2, 7.2), facecolor="white")
    im = ax.imshow(mat, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def order_indices(records, mode):
    if mode == "index":
        return list(range(len(records)))
    if mode == "round":
        return sorted(range(len(records)), key=lambda i: (records[i]["round"], records[i]["channel_index"]))
    if mode == "fluorophore":
        return sorted(range(len(records)), key=lambda i: (records[i]["fluorophore"], records[i]["channel_index"]))
    return sorted(range(len(records)), key=lambda i: (CATEGORIES.get(records[i]["marker"], "other"), records[i]["channel_index"]))


def main() -> None:
    paths = load_paths()
    records = load_imaging_order(paths=paths)
    fig_dir = EVAL_ROOT / "figures" / "channel_correlations"
    res_dir = EVAL_ROOT / "results" / "channel_correlations"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    overview = load_level(paths, "4").astype(np.float32)
    dapi = overview[0]
    fill = np.ones(dapi.shape, dtype=bool)
    for c in range(1, min(6, overview.shape[0])):
        fill &= overview[c] == overview[0]
    tissue = (dapi > np.percentile(dapi, 40)) & (~fill)
    background = (dapi <= np.percentile(dapi, 15)) & (~fill)
    sets = {"tissue": tissue, "background": background}

    roi_masks = {}
    for name in ["lymphoid", "vascular", "invasive", "epithelial_surface", "suspected_autofluorescence"]:
        try:
            rec = resolve_roi(paths, name)
        except KeyError:
            continue
        mask = np.zeros(dapi.shape, dtype=bool)
        y0 = int(rec["y_start"] / 16)
        x0 = int(rec["x_start"] / 16)
        y1 = int(np.ceil(rec["y_end_exclusive"] / 16))
        x1 = int(np.ceil(rec["x_end_exclusive"] / 16))
        mask[y0:y1, x0:x1] = True
        mask &= ~fill
        roi_masks[name] = mask
        sets[name] = mask
    if roi_masks:
        sets["roi_union_no_duplicates"] = unique_union(roi_masks)

    results = {}
    for set_name, mask in sets.items():
        idx = sample_mask(mask)
        data = overview.reshape(overview.shape[0], -1)[:, idx]
        pear = pearson_matrix(data)
        spear = spearman_matrix(data)
        results[set_name] = {
            "n": int(idx.size),
            "pearson": pear.tolist(),
            "spearman": spear.tolist(),
        }
        for mode in ["index", "round", "fluorophore", "category"]:
            order = order_indices(records, mode)
            labels = [records[i]["marker"] for i in order]
            plot_matrix(
                pear[np.ix_(order, order)],
                labels,
                f"{set_name} Pearson, ordered by {mode}",
                fig_dir / f"{set_name}_pearson_{mode}.png",
            )

    (res_dir / "channel_correlations.json").write_text(json.dumps(results, indent=2))
    print("Channel correlations complete")


if __name__ == "__main__":
    main()

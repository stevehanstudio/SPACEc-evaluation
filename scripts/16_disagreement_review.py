#!/usr/bin/env python3
"""Segmentation disagreement counts, examples, and configuration D category clarification."""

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
    exclusive_dapi_categories,
    load_paths,
    load_production_mask,
    load_roi_manifest,
    load_roi_stack,
    match_objects_one_to_one,
    object_centroids,
    outlines,
    percentile_normalize,
    split_merge_counts,
)

FIG = EVAL_ROOT / "figures" / "disagreements"
OUT = EVAL_ROOT / "results" / "disagreement_review"
MASK_DIR = EVAL_ROOT / "results" / "masks"
RNG = np.random.default_rng(20261226)


def load_mask(roi: str, config: str, paths: dict) -> np.ndarray:
    if config == "A_production":
        return load_production_mask(paths, roi)
    return tifffile.imread(MASK_DIR / f"{roi}__{config}.tif").astype(np.uint32)


def pair_counts(ref: np.ndarray, cand: np.ndarray) -> dict:
    matched = match_objects_one_to_one(ref, cand)
    splits = split_merge_counts(ref, cand)
    return {
        "n_ref": matched["n_ref"],
        "n_cand": matched["n_cand"],
        "n_matched": matched["n_matched"],
        "match_pct_ref": 100.0 * matched["match_rate_ref"],
        "match_pct_cand": 100.0 * matched["match_rate_cand"],
        "n_unmatched_ref": matched["n_unmatched_ref"],
        "n_unmatched_cand": matched["n_unmatched_cand"],
        "unmatched_pct_ref": 100.0 * matched["n_unmatched_ref"] / matched["n_ref"] if matched["n_ref"] else 0.0,
        "unmatched_pct_cand": 100.0 * matched["n_unmatched_cand"] / matched["n_cand"] if matched["n_cand"] else 0.0,
        "potential_splits": splits["potential_splits"],
        "potential_merges": splits["potential_merges"],
        "split_pct_ref": 100.0 * splits["potential_splits"] / matched["n_ref"] if matched["n_ref"] else 0.0,
        "merge_pct_cand": 100.0 * splits["potential_merges"] / matched["n_cand"] if matched["n_cand"] else 0.0,
        "matching": matched["matching"],
        "iou_threshold": 0.5,
        "denominator_ref": matched["denominator_ref"],
        "denominator_cand": matched["denominator_cand"],
        "unmatched_ref": matched["unmatched_ref"],
        "unmatched_cand": matched["unmatched_cand"],
        "ref_relabelled": matched["ref_relabelled"],
        "cand_relabelled": matched["cand_relabelled"],
    }


def crop_example(images, masks, cy, cx, half=48):
    h, w = images[0].shape
    y0, y1 = max(cy - half, 0), min(cy + half, h)
    x0, x1 = max(cx - half, 0), min(cx + half, w)
    return [im[y0:y1, x0:x1] for im in images], [m[y0:y1, x0:x1] for m in masks]


def save_examples(path, title, panels):
    n = len(panels)
    if n == 0:
        return
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.4))
    if n == 1:
        axes = np.array(axes).reshape(2, 1)
    for i, panel in enumerate(panels):
        axes[0, i].imshow(panel["dapi"], cmap="gray")
        axes[0, i].set_title(panel["title"], fontsize=8)
        rgb = np.dstack([panel["dapi"], panel.get("dapi2", panel["dapi"]), np.zeros_like(panel["dapi"])])
        if "mask_a" in panel:
            rgb[outlines(panel["mask_a"])] = (0.1, 0.9, 1.0)
        if "mask_b" in panel:
            rgb[outlines(panel["mask_b"])] = (1.0, 0.2, 0.2)
        axes[1, i].imshow(rgb)
        axes[1, i].set_title(panel["subtitle"], fontsize=7)
        axes[0, i].set_axis_off()
        axes[1, i].set_axis_off()
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def object_record(roi, origin, mask, lab, extra):
    cents = object_centroids(mask)
    cy, cx = cents[lab]
    rec = {
        "roi": roi,
        "label": int(lab),
        "local_y": cy,
        "local_x": cx,
        "slide_y": origin[0] + cy,
        "slide_x": origin[1] + cx,
    }
    rec.update(extra)
    return rec


def main() -> None:
    paths = load_paths()
    manifest = load_roi_manifest(paths)
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    count_rows = []
    nav_rows = []
    d_clarifications = {}

    for roi in paths["validation_rois"]["names"]:
        origin = manifest[roi]["origin_yx_level0"]
        stack, names = load_roi_stack(paths, roi)
        dapi = percentile_normalize(stack[channel_index(names, "DAPI")])
        dapi2 = percentile_normalize(stack[channel_index(names, "DAPI2")])
        dapi_raw = stack[channel_index(names, "DAPI")]
        dapi2_raw = stack[channel_index(names, "DAPI2")]
        masks = {
            "A_production": load_mask(roi, "A_production", paths),
            "B_cpsam_dapi": load_mask(roi, "B_cpsam_dapi", paths),
            "F_cpsam_dapi2": load_mask(roi, "F_cpsam_dapi2", paths),
            "D_cpsam_dapi_panck_vim": load_mask(roi, "D_cpsam_dapi_panck_vim", paths),
        }
        for cfg, mask in masks.items():
            n = int(np.unique(mask[mask > 0]).size)
            count_rows.append({"roi": roi, "metric": "object_count", "config": cfg, "count": n, "percent": 100.0})

        pairs = [
            ("A_production", "B_cpsam_dapi"),
            ("A_production", "F_cpsam_dapi2"),
            ("B_cpsam_dapi", "F_cpsam_dapi2"),
            ("B_cpsam_dapi", "D_cpsam_dapi_panck_vim"),
        ]
        pair_results = {}
        for ref_name, cand_name in pairs:
            detail = pair_counts(masks[ref_name], masks[cand_name])
            pair_results[(ref_name, cand_name)] = detail
            slim = {k: v for k, v in detail.items() if k not in {"unmatched_ref", "unmatched_cand", "ref_relabelled", "cand_relabelled"}}
            slim.update({"roi": roi, "ref": ref_name, "cand": cand_name})
            count_rows.append({"roi": roi, "metric": "pair", **slim})

        bf = pair_results[("B_cpsam_dapi", "F_cpsam_dapi2")]
        bd = pair_results[("B_cpsam_dapi", "D_cpsam_dapi_panck_vim")]
        b_c = bf["ref_relabelled"]
        f_c = bf["cand_relabelled"]
        d_c = bd["cand_relabelled"]

        def sample_labels(labels, n=4):
            labels = list(labels)
            if not labels:
                return []
            if len(labels) <= n:
                return labels
            idx = RNG.choice(len(labels), size=n, replace=False)
            return [labels[i] for i in idx]

        # Random unmatched examples
        random_f = sample_labels(bf["unmatched_cand"])
        random_b = sample_labels(bf["unmatched_ref"])
        random_d = sample_labels(bd["unmatched_cand"])

        def panels_for(mask, labels, kind):
            panels = []
            cents = object_centroids(mask)
            for lab in labels:
                cy, cx = cents[lab]
                imgs, ms = crop_example([dapi, dapi2], [b_c, f_c, d_c], int(cy), int(cx))
                rec = object_record(roi, origin, mask, lab, {"category": kind, "group": "random"})
                nav_rows.append(rec)
                panels.append(
                    {
                        "dapi": imgs[0],
                        "dapi2": imgs[1],
                        "mask_a": ms[0],
                        "mask_b": ms[1] if kind != "d_only" else ms[2],
                        "title": f"{kind} id {lab}",
                        "subtitle": f"slide ({rec['slide_y']:.0f},{rec['slide_x']:.0f})",
                    }
                )
            return panels

        save_examples(FIG / f"{roi}_random_f_only.png", f"{roi} random F-only", panels_for(f_c, random_f, "f_only"))
        save_examples(FIG / f"{roi}_random_b_only.png", f"{roi} random B-only", panels_for(b_c, random_b, "b_only"))
        save_examples(FIG / f"{roi}_random_d_only.png", f"{roi} random D-only", panels_for(d_c, random_d, "d_only"))

        # Deliberately selected high-disagreement examples
        b_means = []
        cents_b = object_centroids(b_c)
        for lab, (cy, cx) in cents_b.items():
            pix = b_c == lab
            b_means.append((float(dapi_raw[pix].mean()), float(dapi2_raw[pix].mean()), lab, cy, cx))
        weak_dapi_strong_dapi2 = sorted(b_means, key=lambda t: (t[1] / max(t[0], 1.0)), reverse=True)[:4]
        strong_dapi_weak_dapi2 = sorted(b_means, key=lambda t: (t[0] / max(t[1], 1.0)), reverse=True)[:4]

        def selected_panels(items, kind):
            panels = []
            for d1, d2, lab, cy, cx in items:
                imgs, ms = crop_example([dapi, dapi2], [b_c, f_c], int(cy), int(cx))
                rec = object_record(roi, origin, b_c, lab, {"category": kind, "group": "selected", "dapi_mean": d1, "dapi2_mean": d2})
                nav_rows.append(rec)
                panels.append(
                    {
                        "dapi": imgs[0],
                        "dapi2": imgs[1],
                        "mask_a": ms[0],
                        "mask_b": ms[1],
                        "title": f"{kind} id {lab}",
                        "subtitle": f"slide ({rec['slide_y']:.0f},{rec['slide_x']:.0f})",
                    }
                )
            return panels

        save_examples(
            FIG / f"{roi}_selected_weak_dapi_strong_dapi2.png",
            f"{roi} selected weak DAPI / strong DAPI2",
            selected_panels(weak_dapi_strong_dapi2, "weak_dapi_strong_dapi2"),
        )
        save_examples(
            FIG / f"{roi}_selected_strong_dapi_weak_dapi2.png",
            f"{roi} selected strong DAPI / weak DAPI2",
            selected_panels(strong_dapi_weak_dapi2, "strong_dapi_weak_dapi2"),
        )

        # Touching nuclei with shallow DAPI2 valleys: high DAPI2 at B-B contacts.
        touch = np.zeros(b_c.shape, dtype=bool)
        touch[:, 1:] |= (b_c[:, 1:] > 0) & (b_c[:, :-1] > 0) & (b_c[:, 1:] != b_c[:, :-1])
        if touch.any():
            ys, xs = np.nonzero(touch)
            scores = dapi2_raw[ys, xs].astype(np.float64) / np.maximum(dapi_raw[ys, xs].astype(np.float64), 1.0)
            order = np.argsort(-scores)[:4]
            panels = []
            for i in order:
                cy, cx = int(ys[i]), int(xs[i])
                imgs, ms = crop_example([dapi, dapi2], [b_c, f_c], cy, cx)
                nav_rows.append(
                    {
                        "roi": roi,
                        "label": int(b_c[cy, cx]),
                        "local_y": cy,
                        "local_x": cx,
                        "slide_y": origin[0] + cy,
                        "slide_x": origin[1] + cx,
                        "category": "shallow_dapi2_valley",
                        "group": "selected",
                    }
                )
                panels.append(
                    {
                        "dapi": imgs[0],
                        "dapi2": imgs[1],
                        "mask_a": ms[0],
                        "mask_b": ms[1],
                        "title": f"valley yx {cy},{cx}",
                        "subtitle": f"slide ({origin[0]+cy},{origin[1]+cx})",
                    }
                )
            save_examples(FIG / f"{roi}_selected_shallow_dapi2_valleys.png", f"{roi} selected shallow DAPI2 valleys", panels)

        # Potential over/under segmentation from split/merge heuristic partners.
        over_labels = bf["unmatched_cand"][:4]
        under_labels = bf["unmatched_ref"][:4]
        save_examples(FIG / f"{roi}_selected_potential_oversegmentation.png", f"{roi} selected F-only candidates", panels_for(f_c, over_labels, "potential_oversegmentation"))
        save_examples(FIG / f"{roi}_selected_potential_undersegmentation.png", f"{roi} selected B-only candidates", panels_for(b_c, under_labels, "potential_undersegmentation"))

        # Clarify D categories from existing D-only table.
        d_table = pd.read_csv(EVAL_ROOT / "results" / "config_d_investigation" / f"{roi}_d_only_objects.csv")
        summary = json.loads((EVAL_ROOT / "results" / "config_d_investigation" / f"{roi}_summary.json").read_text())
        conv = summary["dapi_nuclear_median"] * 0.6
        weak = summary["dapi_background_median"] * 1.5
        cats = exclusive_dapi_categories(d_table["dapi_median"].to_numpy(), conv, weak)
        cats["roi"] = roi
        cats["denominator"] = int(len(d_table))
        cats["definition_convincing"] = "D-only object median DAPI >= 0.6 * B nuclear median"
        cats["definition_weak"] = "D-only object median DAPI < 1.5 * B background median"
        d_clarifications[roi] = cats
        print(f"{roi} D categories {cats}", flush=True)

    pd.DataFrame(count_rows).to_csv(OUT / "disagreement_counts.csv", index=False)
    pd.DataFrame(nav_rows).to_csv(OUT / "navigation_examples.csv", index=False)
    (OUT / "d_category_clarification.json").write_text(json.dumps(d_clarifications, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

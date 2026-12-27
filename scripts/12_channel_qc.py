#!/usr/bin/env python3
"""Whole-slide channel QC overviews and intensity statistics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eval_common import EVAL_ROOT, histogram_stats, load_paths
from overview_common import (
    LEVEL,
    display_limits,
    load_level,
    open_image,
    save_gray_channel,
    slide_factors,
)

FIG = EVAL_ROOT / "figures" / "channel_qc"
OUT = EVAL_ROOT / "results" / "channel_qc"
CEILING = 65535
ORDER_CSV = None


def load_channel_table(paths: dict) -> list[dict]:
    names = list(paths["channels"])
    order_path = Path(paths["bladderdive_root"]) / "qc" / "report" / "SLIDE-045_imaging_order.csv"
    rounds = {}
    notes = {}
    fluors = {}
    if order_path.exists():
        with order_path.open() as fh:
            for row in csv.DictReader(fh):
                idx = int(row["channel_index"])
                rounds[idx] = row["round"]
                fluors[idx] = row["fluorophore"]
                notes[idx] = row.get("notes") or ""
    failed = set(paths.get("failed_or_suspect_channels", {}).get("failed", []))
    contaminated = set(paths.get("failed_or_suspect_channels", {}).get("contaminated", []))
    suspect = set(paths.get("failed_or_suspect_channels", {}).get("suspect", []))
    rows = []
    for i, name in enumerate(names):
        status = "ok"
        if name in failed:
            status = "failed"
        elif name in contaminated:
            status = "contaminated"
        elif name in suspect:
            status = "suspect"
        rows.append(
            {
                "index": i,
                "name": name,
                "round": rounds.get(i, "unavailable"),
                "fluorophore": fluors.get(i, "unavailable"),
                "status": status,
                "notes": notes.get(i, ""),
            }
        )
    return rows


def tissue_mask_from_dapi(dapi: np.ndarray) -> np.ndarray:
    thresh = float(np.percentile(dapi, 20))
    return dapi > thresh


def stream_level0_stats(image, channel: int, tissue_l4: np.ndarray, slide_hw: tuple[int, int]) -> dict:
    h0, w0 = slide_hw
    h4, w4 = tissue_l4.shape
    hist_all = np.zeros(65536, dtype=np.int64)
    hist_tissue = np.zeros(65536, dtype=np.int64)
    sat_map = np.zeros((h4, w4), dtype=np.int32)
    count_map = np.zeros((h4, w4), dtype=np.int32)
    tile = 1024
    for y in range(0, h0, tile):
        y1 = min(y + tile, h0)
        arr = np.asarray(image["0"][channel, y:y1, :])
        hist_all += np.bincount(arr.ravel(), minlength=65536)
        y4 = np.minimum((np.arange(y, y1) * h4) // h0, h4 - 1)
        x4 = np.minimum((np.arange(w0) * w4) // w0, w4 - 1)
        tissue_rows = tissue_l4[y4]
        # Tissue restriction uses the downsampled DAPI mask mapped back to level-0 rows.
        tissue_tile = tissue_rows[:, x4]
        if tissue_tile.any():
            hist_tissue += np.bincount(arr[tissue_tile].ravel(), minlength=65536)
        sat = arr >= CEILING
        # Downsample saturation onto the overview grid by striding level-0 pixels.
        step_y = max(int(round(h0 / h4)), 1)
        step_x = max(int(round(w0 / w4)), 1)
        sat_small = sat[::step_y, ::step_x]
        y4_0 = min((y * h4) // h0, h4 - 1)
        y4_1 = min(y4_0 + sat_small.shape[0], h4)
        x4_1 = min(sat_small.shape[1], w4)
        sat_map[y4_0:y4_1, :x4_1] += sat_small[: y4_1 - y4_0, :x4_1].astype(np.int32)
        count_map[y4_0:y4_1, :x4_1] += 1
    return {
        "whole": histogram_stats(hist_all),
        "tissue": histogram_stats(hist_tissue),
        "hist": hist_all,
        "sat_map": sat_map,
        "count_map": count_map,
        "source": "level-0 streamed tiles",
    }


def main() -> None:
    paths = load_paths()
    pixel = float(paths["sample"]["pixel_size_um"])
    slide_hw = tuple(paths["sample"]["image_shape_cyx"][1:])
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    channels = load_channel_table(paths)
    overview = load_level(paths)
    factors = slide_factors(paths, overview.shape[1:])
    overview_pixel = pixel * ((factors[0] + factors[1]) / 2.0)
    tissue = tissue_mask_from_dapi(overview[0])
    image = open_image(paths)

    rows = []
    sat_channels = []
    contact_images = []
    contact_titles = []
    for meta in channels:
        idx = meta["index"]
        name = meta["name"]
        plane = overview[idx]
        lo, hi = display_limits(plane)
        save_gray_channel(
            FIG / f"{idx:02d}_{name}.png",
            plane,
            f"{idx} {name}  {meta['round']} {meta['fluorophore']}  [{meta['status']}]",
            overview_pixel,
            lo,
            hi,
        )
        contact_images.append(np.clip((plane.astype(np.float32) - lo) / (hi - lo), 0, 1))
        contact_titles.append(f"{idx} {name}")

        l4_stats = histogram_stats(np.bincount(plane.ravel(), minlength=65536))
        print(f"streaming level-0 {idx:02d} {name}", flush=True)
        l0 = stream_level0_stats(image, idx, tissue, slide_hw)
        rec = {
            **meta,
            "overview_level": int(LEVEL),
            "overview_shape_yx": list(plane.shape),
            "level0_shape_yx": list(slide_hw),
            "pixel_size_um_level0": pixel,
            "pixel_size_um_overview": overview_pixel,
            "display_vmin": lo,
            "display_vmax": hi,
            "display_source": "level-4 p1-p99.5",
            "level4_min": l4_stats["min"],
            "level4_max": l4_stats["max"],
            "level4_ceiling_frac": l4_stats["ceiling_frac"],
            "level0_whole": l0["whole"],
            "level0_tissue": l0["tissue"],
            "stats_source_level0": l0["source"],
            "tissue_mask_source": "level-4 DAPI > p20, mapped to level-0",
        }
        rows.append(rec)
        (OUT / f"{idx:02d}_{name}.json").write_text(json.dumps(rec, indent=2))

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        xs = np.arange(65536)
        axes[0].plot(xs, l0["hist"], color="black", linewidth=0.6)
        axes[0].set_yscale("log")
        axes[0].set_xlim(0, max(int(l0["whole"]["p99_9"]) + 50, 100))
        axes[0].set_title(f"{name} level-0 histogram")
        axes[0].set_xlabel("Intensity")
        axes[1].axis("off")
        text = (
            f"level-0 min/max {l0['whole']['min']:.0f}/{l0['whole']['max']:.0f}\n"
            f"mean/median {l0['whole']['mean']:.1f}/{l0['whole']['median']:.0f}\n"
            f"p1/p99.5 {l0['whole']['p1']:.0f}/{l0['whole']['p99_5']:.0f}\n"
            f"zero {100*l0['whole']['zero_frac']:.3f}%  ceiling {100*l0['whole']['ceiling_frac']:.4f}%\n"
            f"tissue ceiling {100*l0['tissue']['ceiling_frac']:.4f}%\n"
            f"display {lo:.0f}-{hi:.0f} from level 4\n"
            f"level-4 max {l4_stats['max']:.0f} ceiling {100*l4_stats['ceiling_frac']:.4f}%"
        )
        axes[1].text(0.02, 0.5, text, va="center", family="monospace")
        fig.tight_layout()
        fig.savefig(FIG / f"{idx:02d}_{name}_histogram.png", dpi=120)
        plt.close(fig)
        np.save(OUT / f"{idx:02d}_{name}_level0_hist.npy", l0["hist"])

        if l0["whole"]["ceiling_frac"] > 0 or name in {"PANCK", "DAPI2", "PDGFRA", "EPCAM", "CD20"}:
            sat_channels.append(name)
            frac = np.divide(l0["sat_map"], np.maximum(l0["count_map"], 1))
            from scipy.ndimage import maximum_filter
            present = maximum_filter((frac > 0).astype(np.uint8), size=5)
            fig, ax = plt.subplots(figsize=(9, 8))
            ax.imshow(present, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{name} level-0 acquisition-ceiling pixels, dilated for visibility")
            fig.tight_layout()
            fig.savefig(FIG / f"{idx:02d}_{name}_saturation_map.png", dpi=120)
            plt.close(fig)
            np.save(OUT / f"{idx:02d}_{name}_saturation_map.npy", frac)

        print(
            f"{idx:02d} {name:7s} l0 max={l0['whole']['max']:.0f} "
            f"ceiling={100*l0['whole']['ceiling_frac']:.4f}% "
            f"tissue_ceiling={100*l0['tissue']['ceiling_frac']:.4f}%",
            flush=True,
        )

    fig, axes = plt.subplots(4, 6, figsize=(16, 12))
    for ax, img, title in zip(axes.ravel(), contact_images, contact_titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=8)
        ax.set_axis_off()
    for ax in axes.ravel()[len(contact_images) :]:
        ax.set_axis_off()
    fig.suptitle("All channels, independent level-4 p1-p99.5 display")
    fig.tight_layout()
    fig.savefig(FIG / "contact_sheet_all_channels.png", dpi=130)
    plt.close(fig)

    flat_rows = []
    for rec in rows:
        flat = {
            "index": rec["index"],
            "name": rec["name"],
            "round": rec["round"],
            "fluorophore": rec["fluorophore"],
            "status": rec["status"],
            "display_vmin": rec["display_vmin"],
            "display_vmax": rec["display_vmax"],
            "level4_max": rec["level4_max"],
            "level4_ceiling_frac": rec["level4_ceiling_frac"],
        }
        for scope in ("whole", "tissue"):
            for key, value in rec[f"level0_{scope}"].items():
                flat[f"level0_{scope}_{key}"] = value
        flat_rows.append(flat)
    pd.DataFrame(flat_rows).to_csv(OUT / "channel_qc_summary.csv", index=False)
    (OUT / "channel_qc_summary.json").write_text(json.dumps(rows, indent=2))
    print(f"wrote {FIG}")
    print(f"saturation maps: {sat_channels}")


if __name__ == "__main__":
    main()

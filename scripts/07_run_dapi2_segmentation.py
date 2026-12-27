#!/usr/bin/env python3
"""Run configuration F: Cellpose-SAM on DAPI2 only, matching configuration B settings."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch

from eval_common import (
    EVAL_ROOT,
    compare_masks,
    load_paths,
    load_production_mask,
    load_roi_stack,
    summarize_mask,
)

CONFIG_NAME = "F_cpsam_dapi2"
NUCLEAR = "DAPI2"
CACHE = EVAL_ROOT / "cache" / "roi_channels"
OUT = EVAL_ROOT / "results" / "segmentation"
MASK_DIR = EVAL_ROOT / "results" / "masks"


def write_channel_dir(roi: str, stack: np.ndarray, names: list[str]) -> Path:
    dest = CACHE / roi
    dest.mkdir(parents=True, exist_ok=True)
    channel_file = dest / "channelnames.txt"
    if not channel_file.exists():
        channel_file.write_text("\n".join(names) + "\n")
    for idx, name in enumerate(names):
        path = dest / f"{name}.tif"
        if not path.exists():
            tifffile.imwrite(path, stack[idx])
    return dest


def inspect_dapi2_input(image: np.ndarray) -> dict:
    return {
        "nuclear_channel": NUCLEAR,
        "cellpose_input_shape": list(image.shape),
        "cellpose_sam_channel_axis": None,
        "note": "DAPI2-only path matches configuration B: 2D nuclear image, Cellpose-SAM internal padding.",
        "cellpose_eval_normalize_default": True,
        "membrane_channel_list": None,
    }


def run_one(roi: str, paths: dict) -> dict:
    import spacec as sp

    pixel = float(paths["sample"]["pixel_size_um"])
    existing = MASK_DIR / f"{roi}__{CONFIG_NAME}.tif"
    if existing.exists():
        mask = tifffile.imread(existing).astype(np.uint32)
        prod = load_production_mask(paths, roi)
        metrics = summarize_mask(mask, pixel)
        comparison = compare_masks(prod, mask)
        prev = OUT / CONFIG_NAME / roi / "metrics.json"
        extra = {}
        if prev.exists():
            old = json.loads(prev.read_text())
            extra = {
                "runtime_s": old.get("runtime_s"),
                "peak_gpu_alloc_gb": old.get("peak_gpu_alloc_gb"),
                "peak_gpu_reserved_gb": old.get("peak_gpu_reserved_gb"),
                "input_inspection": old.get("input_inspection"),
            }
        print(f"{roi:9s} {CONFIG_NAME:28s} reused existing mask", flush=True)
        return {
            "roi": roi,
            "config": CONFIG_NAME,
            "mask_path": str(existing),
            **extra,
            **metrics,
            **comparison,
        }

    stack, names = load_roi_stack(paths, roi)
    channel_dir = write_channel_dir(roi, stack, names)
    image_dict = {name: stack[i] for i, name in enumerate(names)}
    input_info = inspect_dapi2_input(image_dict[NUCLEAR])

    out_dir = OUT / CONFIG_NAME / roi
    out_dir.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    seg_output = sp.tl.cell_segmentation(
        file_name=str(channel_dir),
        channel_file=str(channel_dir / "channelnames.txt"),
        output_dir=str(out_dir),
        output_fname=f"{roi}_{CONFIG_NAME}",
        nuclei_channel=NUCLEAR,
        input_format="Channels",
        membrane_channel_list=None,
        model="cpsam",
        use_gpu=True,
        diameter=None,
        flow_threshold=0.4,
        cellprob_threshold=0.0,
        batch_size=8,
        save_mask=True,
        tile_size=4096,
        tile_overlap=128,
        tiling_threshold=5000,
        size_cutoff=0,
    )
    runtime = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
    peak_reserved = torch.cuda.max_memory_reserved() / 1024**3 if torch.cuda.is_available() else 0.0

    mask = None
    if isinstance(seg_output, dict):
        for key in ("masks", "mask", "segmentation_mask"):
            if key in seg_output and seg_output[key] is not None:
                mask = np.asarray(seg_output[key])
                break
        if mask is None:
            for value in seg_output.values():
                if isinstance(value, dict):
                    for key in ("masks", "mask"):
                        if key in value and value[key] is not None:
                            mask = np.asarray(value[key])
                            break
                if mask is not None:
                    break
    if mask is None:
        tifs = list(out_dir.rglob("*mask*.tif"))
        if tifs:
            mask = tifffile.imread(tifs[0])
    if mask is None:
        raise RuntimeError(f"Could not locate DAPI2 mask for {roi}")

    mask = np.squeeze(mask).astype(np.uint32)
    mask_path = MASK_DIR / f"{roi}__{CONFIG_NAME}.tif"
    tifffile.imwrite(mask_path, mask)

    prod = load_production_mask(paths, roi)
    metrics = summarize_mask(mask, pixel)
    comparison = compare_masks(prod, mask)
    record = {
        "roi": roi,
        "config": CONFIG_NAME,
        "runtime_s": runtime,
        "peak_gpu_alloc_gb": peak_alloc,
        "peak_gpu_reserved_gb": peak_reserved,
        "mask_path": str(mask_path),
        "input_inspection": input_info,
        **metrics,
        **comparison,
    }
    (out_dir / "metrics.json").write_text(json.dumps(record, indent=2))
    print(
        f"{roi:9s} {CONFIG_NAME:28s} cells={metrics['n_cells']:6d} "
        f"match={comparison['object_matching_rate_ref']:.3f} "
        f"fgIoU={comparison['foreground_iou']:.3f} {runtime:.1f}s",
        flush=True,
    )
    return record


def main() -> None:
    paths = load_paths()
    rows = []
    inspections = {}
    for roi in paths["validation_rois"]["names"]:
        rec = run_one(roi, paths)
        inspections[f"{roi}::{CONFIG_NAME}"] = rec.pop("input_inspection", None)
        rec.pop("mask_path", None)
        rows.append(rec)
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "dapi2_segmentation.csv", index=False)
    (OUT / "dapi2_input_inspection.json").write_text(json.dumps(inspections, indent=2))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run SPACEc Cellpose-SAM on validation ROIs and score against production masks."""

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

CONFIGS = {
    "B_cpsam_dapi": {"nuclear": "DAPI", "membrane": None},
    "C_cpsam_dapi_panck": {"nuclear": "DAPI", "membrane": ["PANCK"]},
    "D_cpsam_dapi_panck_vim": {"nuclear": "DAPI", "membrane": ["PANCK", "VIM"]},
    "E_cpsam_dapi_panck_cd45ro": {"nuclear": "DAPI", "membrane": ["PANCK", "CD45RO"]},
}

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


def inspect_spacec_input(image_dict: dict, nuclear: str, membrane: list[str] | None) -> dict:
    from spacec.tools._segmentation import cellpose_segmentation, prepare_segmentation_dict

    seg_dict, combined = prepare_segmentation_dict(image_dict, nuclear, membrane)
    info = {
        "segmentation_dict_keys": list(seg_dict.keys()),
        "combined_membrane_channel": combined,
        "nuclear_shape": list(seg_dict[nuclear].shape),
        "nuclear_dtype": str(seg_dict[nuclear].dtype),
    }
    if combined:
        memb = seg_dict[combined]
        info["membrane_shape"] = list(memb.shape)
        info["membrane_equals_max_projection"] = True
        if membrane:
            recon = np.zeros_like(memb)
            for ch in membrane:
                np.maximum(recon, image_dict[ch], out=recon)
            info["membrane_equals_max_projection"] = bool(np.array_equal(memb, recon))
        # Recreate the array SPACEc actually hands to Cellpose.
        stacked = np.stack([memb, np.zeros_like(seg_dict[nuclear]), seg_dict[nuclear]], axis=-1)
        info["cellpose_input_shape"] = list(stacked.shape)
        info["cellpose_channels_arg_cellpose3"] = [1, 3]
        info["cellpose_sam_channel_axis"] = -1
        info["zero_green_channel"] = bool(np.all(stacked[..., 1] == 0))
    else:
        info["cellpose_input_shape"] = list(seg_dict[nuclear].shape)
        info["cellpose_channels_arg_cellpose3"] = [0, 0]
        info["cellpose_sam_channel_axis"] = None
        info["note"] = "DAPI-only path passes a 2D nuclear image; Cellpose-SAM pads to 3 channels internally."
    info["cellpose_eval_normalize_default"] = True
    return info


def run_one(roi: str, config_name: str, cfg: dict, paths: dict) -> dict:
    import spacec as sp

    pixel = float(paths["sample"]["pixel_size_um"])
    existing = MASK_DIR / f"{roi}__{config_name}.tif"
    if existing.exists():
        mask = tifffile.imread(existing).astype(np.uint32)
        prod = load_production_mask(paths, roi)
        metrics = summarize_mask(mask, pixel)
        comparison = compare_masks(prod, mask)
        prev = OUT / config_name / roi / "metrics.json"
        extra = {}
        if prev.exists():
            old = json.loads(prev.read_text())
            extra = {
                "runtime_s": old.get("runtime_s"),
                "peak_gpu_alloc_gb": old.get("peak_gpu_alloc_gb"),
                "peak_gpu_reserved_gb": old.get("peak_gpu_reserved_gb"),
                "input_inspection": old.get("input_inspection"),
            }
        record = {
            "roi": roi,
            "config": config_name,
            "mask_path": str(existing),
            **extra,
            **metrics,
            **comparison,
        }
        print(f"{roi:9s} {config_name:28s} reused existing mask", flush=True)
        return record

    stack, names = load_roi_stack(paths, roi)
    channel_dir = write_channel_dir(roi, stack, names)
    image_dict = {name: stack[i] for i, name in enumerate(names)}
    input_info = inspect_spacec_input(image_dict, cfg["nuclear"], cfg["membrane"])

    out_dir = OUT / config_name / roi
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
        output_fname=f"{roi}_{config_name}",
        nuclei_channel=cfg["nuclear"],
        input_format="Channels",
        membrane_channel_list=cfg["membrane"],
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

    mask_candidates = list(out_dir.rglob("*mask*.tif")) + list(out_dir.rglob("*masks*.tif"))
    mask = None
    if isinstance(seg_output, dict):
        for key in ("masks", "mask", "segmentation_mask"):
            if key in seg_output and seg_output[key] is not None:
                mask = np.asarray(seg_output[key])
                break
        if mask is None:
            # SPACEc often returns region -> dict with masks
            for value in seg_output.values():
                if isinstance(value, dict):
                    for key in ("masks", "mask"):
                        if key in value and value[key] is not None:
                            mask = np.asarray(value[key])
                            break
                if mask is not None:
                    break
    if mask is None and mask_candidates:
        mask = tifffile.imread(mask_candidates[0])
    if mask is None:
        # Fall back to any tif written by save_mask
        tifs = [p for p in out_dir.rglob("*.tif") if "seg" not in p.name.lower()]
        if tifs:
            mask = tifffile.imread(tifs[0])
    if mask is None:
        raise RuntimeError(f"Could not locate mask for {roi} {config_name}; output={seg_output!r}")

    mask = np.squeeze(mask).astype(np.uint32)
    mask_path = MASK_DIR / f"{roi}__{config_name}.tif"
    tifffile.imwrite(mask_path, mask)

    prod = load_production_mask(paths, roi)
    metrics = summarize_mask(mask, pixel)
    comparison = compare_masks(prod, mask)
    record = {
        "roi": roi,
        "config": config_name,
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
        f"{roi:9s} {config_name:28s} cells={metrics['n_cells']:6d} "
        f"match={comparison['object_matching_rate_ref']:.3f} "
        f"fgIoU={comparison['foreground_iou']:.3f} {runtime:.1f}s",
        flush=True,
    )
    return record


def main() -> None:
    paths = load_paths()
    rows = []
    # Production reference rows
    pixel = float(paths["sample"]["pixel_size_um"])
    for roi in paths["validation_rois"]["names"]:
        prod = load_production_mask(paths, roi)
        rec = summarize_mask(prod, pixel)
        rec.update(
            {
                "roi": roi,
                "config": "A_production_dapi_only",
                "runtime_s": None,
                "peak_gpu_alloc_gb": None,
                "peak_gpu_reserved_gb": None,
                "object_matching_rate_ref": 1.0,
                "object_matching_rate_cand": 1.0,
                "mean_best_iou": 1.0,
                "median_best_iou": 1.0,
                "foreground_iou": 1.0,
                "potential_splits": 0,
                "potential_merges": 0,
            }
        )
        rows.append(rec)

    inspections = {}
    for config_name, cfg in CONFIGS.items():
        for roi in paths["validation_rois"]["names"]:
            rec = run_one(roi, config_name, cfg, paths)
            inspections[f"{roi}::{config_name}"] = rec.pop("input_inspection")
            rec.pop("mask_path", None)
            rows.append(rec)

    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "segmentation_benchmark.csv", index=False)
    (OUT / "spacec_input_inspection.json").write_text(json.dumps(inspections, indent=2))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

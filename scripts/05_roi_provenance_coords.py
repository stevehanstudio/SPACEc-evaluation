#!/usr/bin/env python3
"""Verify validation ROI coordinates against the whole-slide image and write overview figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import zarr
from matplotlib.patches import Rectangle

from eval_common import EVAL_ROOT, load_paths, load_roi_manifest, percentile_normalize, roi_coordinate_record

FIG = EVAL_ROOT / "figures" / "roi_overview"
OUT = EVAL_ROOT / "results" / "roi_coordinates"
ROI_COLORS = {
    "lymphoid": "#00E5FF",
    "vascular": "#FF4DFF",
    "invasive": "#FFE14D",
}


def open_zarr(path: str):
    return zarr.open(path, mode="r")


def extract_level0_crop(image, y0: int, x0: int, size: int) -> np.ndarray:
    return np.asarray(image["0"][(slice(None), slice(y0, y0 + size), slice(x0, x0 + size))])


def compare_crops(extracted: np.ndarray, existing: np.ndarray) -> dict:
    if extracted.shape != existing.shape:
        return {"shape_match": False, "extracted_shape": list(extracted.shape), "existing_shape": list(existing.shape)}
    diff = extracted.astype(np.int32) - existing.astype(np.int32)
    mae = float(np.mean(np.abs(diff)))
    exact = bool(np.array_equal(extracted, existing))
    # Orientation checks against simple transforms of the existing crop.
    dapi_e = extracted[0]
    dapi_x = existing[0]
    transforms = {
        "identity": dapi_x,
        "flip_y": np.flipud(dapi_x),
        "flip_x": np.fliplr(dapi_x),
        "rot90": np.rot90(dapi_x, 1),
        "rot180": np.rot90(dapi_x, 2),
        "rot270": np.rot90(dapi_x, 3),
        "transpose": dapi_x.T if dapi_x.shape[0] == dapi_x.shape[1] else None,
    }
    scores = {}
    for name, arr in transforms.items():
        if arr is None or arr.shape != dapi_e.shape:
            scores[name] = None
            continue
        scores[name] = float(np.mean(np.abs(dapi_e.astype(np.int32) - arr.astype(np.int32))))
    best = min((k for k, v in scores.items() if v is not None), key=lambda k: scores[k])
    return {
        "shape_match": True,
        "exact_match": exact,
        "mae": mae,
        "max_abs_diff": int(np.max(np.abs(diff))),
        "orientation_mae": scores,
        "best_orientation": best,
        "rotation_or_flip_detected": best != "identity",
    }


def add_scalebar(ax, pixel_um: float, length_um: float = 2000.0) -> None:
    length_px = length_um / pixel_um
    y = ax.get_images()[0].get_array().shape[0] - 40
    ax.add_patch(Rectangle((40, y), length_px, 10, color="white"))
    ax.text(40, y - 12, f"{int(length_um)} µm", color="white", fontsize=9)


def save_overview(paths: dict, records: list[dict]) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    image = open_zarr(paths["images"]["celldive_zarr"])
    level = "4"
    dapi = np.asarray(image[level][0])
    names = paths["channels"]
    # Multichannel tissue overview from a few structural markers, still downsampled.
    panck = np.asarray(image[level][names.index("PANCK")])
    vim = np.asarray(image[level][names.index("VIM")])
    cd31 = np.asarray(image[level][names.index("CD31")])
    factor_y = paths["sample"]["image_shape_cyx"][1] / dapi.shape[0]
    factor_x = paths["sample"]["image_shape_cyx"][2] / dapi.shape[1]
    pixel_um = float(paths["sample"]["pixel_size_um"]) * ((factor_y + factor_x) / 2.0)

    def draw(ax, background, title):
        ax.imshow(background, cmap="gray" if background.ndim == 2 else None)
        for rec in records:
            y0 = rec["y_start"] / factor_y
            x0 = rec["x_start"] / factor_x
            h = rec["height_px"] / factor_y
            w = rec["width_px"] / factor_x
            color = ROI_COLORS[rec["roi"]]
            ax.add_patch(Rectangle((x0, y0), w, h, fill=False, edgecolor=color, linewidth=1.8))
            ax.text(x0 + 6, y0 + 18, rec["roi"], color=color, fontsize=10, weight="bold")
        ax.set_xlabel("X (downsampled px)")
        ax.set_ylabel("Y (downsampled px)")
        ax.set_title(title)
        add_scalebar(ax, pixel_um, 2000)

    fig, ax = plt.subplots(figsize=(10, 8))
    draw(ax, percentile_normalize(dapi), "DAPI overview with validation ROIs")
    fig.tight_layout()
    fig.savefig(FIG / "dapi_overview.png", dpi=140)
    plt.close(fig)

    rgb = np.dstack(
        [
            percentile_normalize(panck),
            percentile_normalize(vim),
            percentile_normalize(cd31),
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    draw(ax, rgb, "Tissue overview: PanCK / VIM / CD31")
    fig.tight_layout()
    fig.savefig(FIG / "multichannel_overview.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    draw(ax, percentile_normalize(dapi), "ROI locations on DAPI")
    fig.tight_layout()
    fig.savefig(FIG / "roi_locations.png", dpi=140)
    plt.close(fig)


def main() -> None:
    paths = load_paths()
    manifest = load_roi_manifest(paths)
    pixel = float(paths["sample"]["pixel_size_um"])
    slide_hw = tuple(paths["sample"]["image_shape_cyx"][1:])
    image = open_zarr(paths["images"]["celldive_zarr"])
    mask = open_zarr(paths["masks"]["production_dapi_only_zarr"])
    roi_dir = Path(paths["validation_rois"]["directory"])
    OUT.mkdir(parents=True, exist_ok=True)

    records = []
    verifications = {}
    for roi in paths["validation_rois"]["names"]:
        meta = manifest[roi]
        rec = roi_coordinate_record(
            roi,
            meta["origin_yx_level0"],
            int(meta["size_px"]),
            slide_hw,
            pixel,
        )
        rec["selection_markers"] = meta["markers"]
        rec["density_score"] = meta["density_score"]
        records.append(rec)

        y0, x0 = meta["origin_yx_level0"]
        size = int(meta["size_px"])
        extracted = extract_level0_crop(image, y0, x0, size)
        existing = tifffile.imread(roi_dir / f"{roi}.ome.tif")
        image_cmp = compare_crops(extracted, existing)
        extracted_mask = np.asarray(mask["0"][y0 : y0 + size, x0 : x0 + size])
        existing_mask = tifffile.imread(roi_dir / f"{roi}_mask_dapi_only.tif")
        mask_cmp = {
            "exact_match": bool(np.array_equal(extracted_mask, existing_mask)),
            "mae": float(np.mean(np.abs(extracted_mask.astype(np.int64) - existing_mask.astype(np.int64)))),
        }
        # Offset probe: shift by 1 px and confirm identity degrades.
        shifted = extract_level0_crop(image, y0 + 1, x0, size)[0]
        offset_mae = float(np.mean(np.abs(shifted.astype(np.int32) - existing[0].astype(np.int32))))
        verifications[roi] = {
            "image": image_cmp,
            "mask": mask_cmp,
            "offset_plus1_y_mae": offset_mae,
        }
        print(
            f"{roi:9s} y=[{rec['y_start']},{rec['y_end_exclusive']}) "
            f"x=[{rec['x_start']},{rec['x_end_exclusive']}) "
            f"exact={image_cmp.get('exact_match')} orient={image_cmp.get('best_orientation')}",
            flush=True,
        )

    payload = {
        "slide_shape_cyx": paths["sample"]["image_shape_cyx"],
        "pixel_size_um": pixel,
        "coordinate_origin": "top-left of level-0 image; array index [y, x]",
        "axis_convention": "Y row downward, X column rightward",
        "end_coordinates": "exclusive",
        "search_level": 4,
        "rois": records,
        "verification": verifications,
    }
    (OUT / "roi_coordinates.json").write_text(json.dumps(payload, indent=2))
    save_overview(paths, records)
    print(f"wrote {OUT / 'roi_coordinates.json'}")
    print(f"wrote figures to {FIG}")


if __name__ == "__main__":
    main()

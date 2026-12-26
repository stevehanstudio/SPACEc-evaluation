#!/usr/bin/env python3
"""Interactive napari comparison of production and Cellpose-SAM ROI masks.

Launch from the evaluation root with a napari-capable environment:

    conda activate napari-env
    python scripts/napari_compare_rois.py
    python scripts/napari_compare_rois.py --roi vascular
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tifffile
import yaml

EVAL_ROOT = Path(__file__).resolve().parents[1]
PATHS = yaml.safe_load((EVAL_ROOT / "configs" / "paths.yaml").read_text())
ROI_DIR = Path(PATHS["validation_rois"]["directory"])
MASK_DIR = EVAL_ROOT / "results" / "masks"
PIXEL_UM = float(PATHS["sample"]["pixel_size_um"])

CONFIG_COLORS = {
    "production": "yellow",
    "B_cpsam_dapi": "cyan",
    "C_cpsam_dapi_panck": "magenta",
    "D_cpsam_dapi_panck_vim": "lime",
    "E_cpsam_dapi_panck_cd45ro": "orange",
}


def load_roi(roi: str):
    import json

    manifest = json.loads((ROI_DIR / "rois.json").read_text())
    names = manifest[roi]["channels"]
    stack = tifffile.imread(ROI_DIR / f"{roi}.ome.tif")
    prod = tifffile.imread(ROI_DIR / f"{roi}_mask_dapi_only.tif")
    masks = {"production": prod}
    for cfg in CONFIG_COLORS:
        if cfg == "production":
            continue
        path = MASK_DIR / f"{roi}__{cfg}.tif"
        if path.exists():
            masks[cfg] = tifffile.imread(path)
    return stack, names, masks


def add_roi_layers(viewer, roi: str) -> None:
    stack, names, masks = load_roi(roi)
    viewer.layers.clear()
    for idx, name in enumerate(names):
        viewer.add_image(
            stack[idx],
            name=f"{roi}:{name}",
            colormap="gray",
            blending="additive",
            visible=name in {"DAPI", "PANCK", "VIM"},
            scale=(PIXEL_UM, PIXEL_UM),
            metadata={"roi": roi, "channel": name},
        )
    for cfg, mask in masks.items():
        viewer.add_labels(
            mask.astype(np.uint32),
            name=f"{roi}:{cfg}",
            opacity=0.35,
            scale=(PIXEL_UM, PIXEL_UM),
            metadata={"roi": roi, "config": cfg},
        )
        layer = viewer.layers[f"{roi}:{cfg}"]
        color = CONFIG_COLORS[cfg]
        # Distinct contour-like display: keep labels but start production/SAM visible.
        layer.visible = cfg in {"production", "B_cpsam_dapi"}
        try:
            layer.contour = 1
        except Exception:
            pass
        layer.metadata["preferred_color"] = color


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi", default="lymphoid", choices=PATHS["validation_rois"]["names"])
    args = parser.parse_args()

    import napari
    from magicgui import magicgui

    viewer = napari.Viewer(title="SPACEc ROI segmentation comparison")
    add_roi_layers(viewer, args.roi)

    @magicgui(roi={"choices": PATHS["validation_rois"]["names"]}, call_button="Switch ROI")
    def switch_roi(roi: str = args.roi):
        add_roi_layers(viewer, roi)

    viewer.window.add_dock_widget(switch_roi, area="right")
    napari.run()


if __name__ == "__main__":
    main()

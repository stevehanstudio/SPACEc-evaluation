#!/usr/bin/env python3
"""Local manual-validation reviewer. Saves and resumes annotations; assigns no expert labels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile
import yaml

EVAL_ROOT = Path(__file__).resolve().parents[1]
PATHS = yaml.safe_load((EVAL_ROOT / "configs" / "paths.yaml").read_text())
ROI_DIR = Path(PATHS["validation_rois"]["directory"])
REVIEW = EVAL_ROOT / "results" / "manual_validation" / "review_set.json"
ANNOT = EVAL_ROOT / "results" / "manual_validation" / "annotations.json"
MASK_DIR = EVAL_ROOT / "results" / "masks"
PIXEL_UM = float(PATHS["sample"]["pixel_size_um"])


def load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text())
    return default


def main() -> None:
    import napari
    from magicgui import magicgui

    review = load_json(REVIEW, None)
    if review is None:
        raise FileNotFoundError("Run scripts/11_prepare_manual_validation.py first.")
    saved = load_json(ANNOT, {"annotations": {}, "categories": review["categories"]})

    samples = []
    for roi, groups in review["rois"].items():
        for group_name in ("representative_random", "high_disagreement"):
            for item in groups[group_name]:
                samples.append({**item, "roi": roi})

    viewer = napari.Viewer(title="SPACEc manual validation")
    state = {"index": 0}

    def show(index: int) -> None:
        sample = samples[index]
        roi = sample["roi"]
        y, x, size = sample["y"], sample["x"], sample["size"]
        stack = tifffile.imread(ROI_DIR / f"{roi}.ome.tif")
        names = json.loads((ROI_DIR / "rois.json").read_text())[roi]["channels"]
        dapi = stack[names.index("DAPI")][y : y + size, x : x + size]
        prod = tifffile.imread(ROI_DIR / f"{roi}_mask_dapi_only.tif")[y : y + size, x : x + size]
        b = tifffile.imread(MASK_DIR / f"{roi}__B_cpsam_dapi.tif")[y : y + size, x : x + size]
        viewer.layers.clear()
        viewer.add_image(dapi, name="DAPI", colormap="gray", scale=(PIXEL_UM, PIXEL_UM))
        viewer.add_labels(prod.astype(np.uint32), name="Production", opacity=0.5, scale=(PIXEL_UM, PIXEL_UM))
        viewer.add_labels(b.astype(np.uint32), name="B — Cellpose-SAM / DAPI", opacity=0.5, scale=(PIXEL_UM, PIXEL_UM))
        current = saved["annotations"].get(sample["id"], {})
        viewer.status = (
            f"{sample['id']} group={sample['group']} "
            f"{index + 1}/{len(samples)} saved={current.get('category', 'unlabeled')}"
        )

    @magicgui(
        category={"choices": review["categories"]},
        notes={"widget_type": "LineEdit"},
        call_button="Save annotation",
    )
    def annotate(category: str = review["categories"][0], notes: str = ""):
        sample = samples[state["index"]]
        saved["annotations"][sample["id"]] = {
            "category": category,
            "notes": notes,
            "group": sample["group"],
            "roi": sample["roi"],
            "y": sample["y"],
            "x": sample["x"],
        }
        ANNOT.parent.mkdir(parents=True, exist_ok=True)
        ANNOT.write_text(json.dumps(saved, indent=2))
        viewer.status = f"Saved {sample['id']} as {category}"

    @magicgui(call_button="Next sample")
    def next_sample():
        state["index"] = (state["index"] + 1) % len(samples)
        show(state["index"])

    @magicgui(call_button="Previous sample")
    def prev_sample():
        state["index"] = (state["index"] - 1) % len(samples)
        show(state["index"])

    viewer.window.add_dock_widget(annotate, area="right")
    viewer.window.add_dock_widget(next_sample, area="right")
    viewer.window.add_dock_widget(prev_sample, area="right")
    show(0)
    napari.run()


if __name__ == "__main__":
    main()

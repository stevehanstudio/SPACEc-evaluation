"""Write a local acquisition-matrix report and inventory missing controls."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from channel_meta import load_imaging_order, validate_against_image_labels
from eval_common import EVAL_ROOT, load_paths
from overview_common import open_image


def main() -> None:
    paths = load_paths()
    records = load_imaging_order(paths=paths)
    image = open_image(paths)
    labels = [ch["label"] for ch in image.attrs["omero"]["channels"]]
    problems = validate_against_image_labels(records, labels)
    out_dir = EVAL_ROOT / "results" / "acquisition"
    fig_dir = EVAL_ROOT / "figures" / "acquisition"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rounds = sorted({rec["round"] for rec in records})
    fluors = ["AF", "AF488", "AF555", "AF647", "AF750"]
    grid = np.full((len(rounds), len(fluors)), "", dtype=object)
    for rec in records:
        r = rounds.index(rec["round"])
        f = fluors.index(rec["fluorophore"]) if rec["fluorophore"] in fluors else 0
        grid[r, f] = rec["marker"]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor="white")
    ax.axis("off")
    table = ax.table(
        cellText=grid,
        rowLabels=rounds,
        colLabels=fluors,
        loc="center",
        cellLoc="center",
    )
    table.scale(1.1, 1.6)
    ax.set_title("Acquisition matrix from local imaging-order table")
    fig.tight_layout()
    fig.savefig(fig_dir / "acquisition_matrix.png", dpi=160, facecolor="white")
    plt.close(fig)

    inventory = {
        "imaging_order_rows": records,
        "image_labels": labels,
        "validation_problems": problems,
        "pyramid_shapes": {str(k): list(image[str(k)].shape) for k in range(5)},
        "available": {
            "stitched_ome_tiff": True,
            "ome_zarr_pyramid": True,
            "per_channel_exported_tiffs": True,
            "imaging_order_csv": True,
            "ome_channel_names": True,
            "pixel_size_um": paths["sample"]["pixel_size_um"],
        },
        "not_found": [
            "prestaining autofluorescence images",
            "dye-inactivation verification images",
            "background or blank images",
            "original unstitched acquisition tiles",
            "exposure times",
            "camera settings",
            "flat-field correction data",
            "registration transforms",
            "tile acquisition coordinates",
            "image-processing logs",
        ],
        "processing_notes": [
            "The available multiplex image is an Aivia 14.1 OME-TIFF export, not raw camera frames.",
            "Exported images should be treated as processed, stitched products.",
            "Automated image QC previously reported illumination and bleedthrough warnings; those metrics are not a substitute for missing controls.",
        ],
    }
    (out_dir / "acquisition_inventory.json").write_text(json.dumps(inventory, indent=2))

    lines = [
        "# Acquisition metadata",
        "",
        "The imaging-order CSV was read directly and compared with the OME channel labels.",
        "",
        f"Validation problems: {problems or 'none'}",
        "",
        "| Index | Round | Fluorophore | Marker | Image label | Notes |",
        "| ---: | --- | --- | --- | --- | --- |",
    ]
    for rec, label in zip(records, labels):
        lines.append(
            f"| {rec['channel_index']} | {rec['round']} | {rec['fluorophore']} | "
            f"{rec['marker']} | {label} | {rec['notes'] or ''} |"
        )
    lines += [
        "",
        "## Availability",
        "",
        "Available locally: stitched OME-TIFF, OME-Zarr pyramid, per-channel exported TIFFs, imaging-order CSV, OME channel names, pixel size.",
        "",
        "Not found: prestain autofluorescence images, dye-inactivation verification images, blanks, original unstitched tiles, exposure times, camera settings, flat-field data, registration transforms, tile coordinates, processing logs.",
        "",
        "The exported images are Aivia products and should not be treated as completely unprocessed fluorescence measurements.",
        "",
        "Figure: `figures/acquisition/acquisition_matrix.png`",
    ]
    (EVAL_ROOT / "reports" / "11b_acquisition_metadata.md").write_text("\n".join(lines) + "\n")
    print("Wrote acquisition metadata")


if __name__ == "__main__":
    main()

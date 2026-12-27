#!/usr/bin/env python3
"""Generate biologically motivated whole-slide overview composites."""

from __future__ import annotations

import json

from eval_common import EVAL_ROOT, load_paths
from overview_common import composite_rgb, load_level, save_composite, slide_factors

FIG = EVAL_ROOT / "figures" / "composites"
OUT = EVAL_ROOT / "results" / "composites"

COMPOSITES = [
    ("01_tissue_architecture", ["PANCK", "VIM", "CD31"], "Tissue architecture"),
    ("02_epithelial_stromal", ["PANCK", "VIM", "DAPI"], "Epithelial and stromal distribution"),
    ("03_immune_distribution", ["CD68", "CD45RO", "DAPI"], "Immune distribution"),
    ("04_macrophage_associated", ["CD163", "CD68", "DAPI"], "Macrophage-associated staining"),
    ("05_vascular_structures", ["CD31", "VIM", "DAPI"], "Vascular structures"),
    ("06_proliferation", ["Ki67", "PANCK", "DAPI"], "Proliferation"),
    ("07_extracellular_matrix", ["COL1A1", "VIM", "DAPI"], "Extracellular matrix"),
]
LEGEND_COLORS = [("R", "#FF3030"), ("G", "#30C030"), ("B", "#3090FF")]


def main() -> None:
    paths = load_paths()
    names = list(paths["channels"])
    overview = load_level(paths)
    factors = slide_factors(paths, overview.shape[1:])
    pixel = float(paths["sample"]["pixel_size_um"]) * ((factors[0] + factors[1]) / 2.0)
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for key, markers, title in COMPOSITES:
        missing = [m for m in markers if m not in names]
        if missing:
            print(f"skip {key}: missing {missing}")
            continue
        planes = [overview[names.index(m)] for m in markers]
        rgb = composite_rgb(planes)
        legend = [(f"{rgb_name}: {marker}", color) for (rgb_name, color), marker in zip(LEGEND_COLORS, markers)]
        for suffix, draw in (("with_rois", True), ("no_rois", False)):
            path = FIG / f"{key}_{suffix}.png"
            save_composite(
                path,
                rgb,
                f"{title}: {markers[0]} / {markers[1]} / {markers[2]}",
                legend,
                pixel,
                paths,
                factors,
                draw_rois=draw,
            )
        records.append(
            {
                "id": key,
                "title": title,
                "rgb": {"R": markers[0], "G": markers[1], "B": markers[2]},
                "normalization": "independent per-channel percentile 1-99.5 on pyramid level 4",
                "level": 4,
                "existing_multichannel_overview_equivalent": key == "01_tissue_architecture",
            }
        )
        print(f"wrote {key}", flush=True)
    existing = {
        "file": "figures/roi_overview/multichannel_overview.png",
        "R": "PANCK",
        "G": "VIM",
        "B": "CD31",
        "normalization": "independent percentile_normalize p1-p99.5 on pyramid level 4",
        "roi_rectangles": True,
        "note": "Overlapping display colors are not single-cell co-expression evidence.",
    }
    (OUT / "composite_settings.json").write_text(json.dumps({"existing": existing, "composites": records}, indent=2))
    print(f"wrote {FIG}")


if __name__ == "__main__":
    main()

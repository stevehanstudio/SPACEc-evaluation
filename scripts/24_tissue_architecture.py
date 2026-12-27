"""Whole-slide architecture composites and epithelial-surface panels."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from channel_meta import load_imaging_order, marker_map
from eval_common import EVAL_ROOT, load_paths
from multiscale_panels import generate_panels, render_rgb, resolve_roi
from overview_common import open_image
from overview_common import add_scalebar, load_level, percentile_normalize, slide_factors


COMPOSITES = {
    "1_muscle_ecm": ("ACTA2", "COL1A1", "DAPI"),
    "2_vascular": ("ACTA2", "CD31", "COL1A1"),
    "3_epithelial_muscle": ("PANCK", "ACTA2", "DAPI"),
    "4_epithelial_ecm": ("PANCK", "COL1A1", "VIM"),
}
PANELS = {
    "A_organization": ["DAPI", "PANCK", "VIM", "ACTA2", "COL1A1"],
    "B_immune": ["DAPI", "PANCK", "CD45", "CD3E", "CD8a"],
    "C_proliferation": ["DAPI", "PANCK", "Ki67", "CD44", "CD45"],
    "D_vascular": ["DAPI", "PANCK", "CD31", "ACTA2", "VIM"],
}


def main() -> None:
    paths = load_paths()
    by = marker_map(load_imaging_order(paths=paths))
    fig_arch = EVAL_ROOT / "figures" / "tissue_architecture"
    fig_epi = EVAL_ROOT / "figures" / "epithelial_surface_phase2c"
    fig_arch.mkdir(parents=True, exist_ok=True)
    fig_epi.mkdir(parents=True, exist_ok=True)

    candidate = json.loads((EVAL_ROOT / "results" / "epithelial_surface" / "epithelial_surface_candidate.json").read_text())
    required = ("x_start", "y_start", "x_end_exclusive", "y_end_exclusive")
    if any(key not in candidate for key in required):
        raise SystemExit("Epithelial-surface candidate JSON is missing coordinates")

    overview = load_level(paths, "4")
    fy, fx = slide_factors(paths, overview.shape[1:])
    pixel = float(paths["sample"]["pixel_size_um"]) * ((fy + fx) / 2.0)
    for name, (r, g, b) in COMPOSITES.items():
        rgb = np.dstack(
            [
                percentile_normalize(overview[by[r]["channel_index"]]),
                percentile_normalize(overview[by[g]["channel_index"]]),
                percentile_normalize(overview[by[b]["channel_index"]]),
            ]
        )
        fig, ax = plt.subplots(figsize=(8.5, 7.2), facecolor="white")
        ax.imshow(rgb)
        add_scalebar(ax, pixel, 1000)
        ax.set_title(f"{name}: R {r}  G {g}  B {b}")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(fig_arch / f"{name}.png", dpi=150, facecolor="white")
        plt.close(fig)
        generate_panels(
            paths, [r, g, b, "DAPI"] if "DAPI" not in (r, g, b) else [r, g, b],
            [500], fig_arch / "grayscale",
            roi_name="epithelial_surface", ncols=4, norm_mode="independent",
            command=f"scripts/24_tissue_architecture.py {name}",
        )

    generate_panels(
        paths,
        ["DAPI", "PANCK", "VIM", "ACTA2", "COL1A1", "CD31", "CD45", "CD3E"],
        [1331.2],
        fig_epi / "roi_overview",
        roi_name="epithelial_surface",
        ncols=4,
        norm_mode="independent",
        command="scripts/24_tissue_architecture.py roi overview",
    )
    # Do not assume the informative epithelium sits at the ROI center.
    rec = resolve_roi(paths, "epithelial_surface")
    image = open_image(paths)
    y0, x0 = rec["y_start"] // 16, rec["x_start"] // 16
    y1, x1 = rec["y_end_exclusive"] // 16, rec["x_end_exclusive"] // 16
    panck = np.asarray(image["4"][by["PANCK"]["channel_index"], y0:y1, x0:x1]).astype(np.float32)
    from scipy.ndimage import gaussian_filter
    sm = gaussian_filter(panck, 2)
    py, px = np.unravel_index(np.argmax(sm), sm.shape)
    fy = paths["sample"]["image_shape_cyx"][1] / image["4"].shape[1]
    fx = paths["sample"]["image_shape_cyx"][2] / image["4"].shape[2]
    panck_center = (rec["y_start"] + (py + 0.5) * fy, rec["x_start"] + (px + 0.5) * fx)
    for name, channels in PANELS.items():
        generate_panels(
            paths, channels, [1331.2, 500, 200, 100], fig_epi / name,
            roi_name="epithelial_surface", center_yx=panck_center, ncols=5, norm_mode="fixed_channel",
            command=f"scripts/24_tissue_architecture.py {name}",
        )
    print("Tissue architecture figures complete")


if __name__ == "__main__":
    main()

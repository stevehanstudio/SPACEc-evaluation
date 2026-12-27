"""Exploratory lymphoid-ROI investigation. Does not classify TLS or germinal centers."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from channel_meta import load_imaging_order, marker_map
from eval_common import EVAL_ROOT, load_paths, load_roi_manifest
from multiscale_panels import generate_panels, render_rgb, extract_level_crop, crop_box, fov_px, choose_level
from overview_common import open_image


PANELS = {
    "A_lymphocyte": ["DAPI", "CD45", "CD3E", "CD8a", "CD20"],
    "B_proliferation": ["DAPI", "CD20", "Ki67", "HLADR", "CD38"],
    "C_myeloid": ["DAPI", "CD68", "CD163", "CD11c", "CD14"],
    "D_architecture": ["DAPI", "CD31", "ACTA2", "COL1A1", "VIM"],
    "E_epithelial": ["DAPI", "PANCK", "CD45", "CD3E", "CD20"],
}
FOVS = [1331.2, 1000, 500, 200, 100, 50]
COMPOSITES = {
    "A_cd20_cd3e_dapi": ("CD20", "CD3E", "DAPI"),
    "B_cd20_cd8a_dapi": ("CD20", "CD8a", "DAPI"),
    "C_cd20_ki67_dapi": ("CD20", "Ki67", "DAPI"),
    "D_cd45_cd31_dapi": ("CD45", "CD31", "DAPI"),
}


def load_roi_channels(paths, roi, channels):
    manifest = load_roi_manifest(paths)
    y0, x0 = manifest[roi]["origin_yx_level0"]
    size = int(manifest[roi]["size_px"])
    image = open_image(paths)
    by = marker_map(load_imaging_order(paths=paths))
    stack = {
        ch: np.asarray(image["0"][by[ch]["channel_index"], y0 : y0 + size, x0 : x0 + size])
        for ch in channels
    }
    return stack, (y0, x0, size)


def propose_aggregate(dapi, cd45):
    """Delineate a densely nucleated structure from DAPI, then check CD45 support.

    CD20 is intentionally unused. A high DAPI*CD45 percentile previously selected
    only a bright immune rim rather than the rounded aggregate.
    """
    dapi_s = ndi.gaussian_filter(dapi.astype(np.float32), 18)
    cd45_s = ndi.gaussian_filter(cd45.astype(np.float32), 12)
    thresh = np.percentile(dapi_s, 72)
    mask = dapi_s >= thresh
    mask = ndi.binary_opening(mask, iterations=3)
    mask = ndi.binary_closing(mask, iterations=8)
    mask = ndi.binary_fill_holes(mask)
    labeled, n = ndi.label(mask)
    if n == 0:
        return None
    sizes = ndi.sum(mask, labeled, index=range(1, n + 1))
    best = int(np.argmax(sizes)) + 1
    region = labeled == best
    if region.mean() < 0.08 or region.mean() > 0.55:
        return None
    cy, cx = ndi.center_of_mass(region)
    ys, xs = np.where(region)
    cd45_in = float(np.median(cd45_s[region]))
    cd45_out = float(np.median(cd45_s[~region])) if (~region).any() else 0.0
    return {
        "center_yx_local": [float(cy), float(cx)],
        "bbox_local": [int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1],
        "area_fraction": float(region.mean()),
        "cd45_median_inside": cd45_in,
        "cd45_median_outside": cd45_out,
        "method": "smoothed DAPI 72nd percentile, fill holes, largest component; CD45 used only as support",
        "mask": region,
        "score": dapi_s,
    }


def perimeter_point(mask, center, origin):
    cy, cx = center
    h, w = mask.shape
    best = None
    for angle in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        last = None
        for radius in range(1, max(h, w)):
            y = int(round(cy + radius * np.sin(angle)))
            x = int(round(cx + radius * np.cos(angle)))
            if y < 0 or x < 0 or y >= h or x >= w:
                break
            if mask[y, x]:
                last = (y, x)
            elif last is not None:
                dist = radius
                if best is None or dist > best[0]:
                    best = (dist, last)
                break
    if best is None:
        return (origin[0] + cy, origin[1] + cx)
    y, x = best[1]
    return (origin[0] + y, origin[1] + x)


def radial_profiles(stack, mask, center, pixel_um, bands_um):
    """Circular distance bands restricted to the proposed aggregate mask.

    Circular bands do not follow the irregular aggregate contour. Area is the
    number of in-mask pixels in each band, so outer bands are not assumed to
    cover a full annulus.
    """
    yy, xx = np.indices(mask.shape)
    dist = np.sqrt((yy - center[0]) ** 2 + (xx - center[1]) ** 2) * pixel_um
    # nuclear-like pixels: DAPI above ROI median
    nuclei = stack["DAPI"] > np.median(stack["DAPI"])
    rows = []
    for lo, hi in bands_um:
        band = (dist >= lo) & (dist < hi) & mask
        rec = {
            "band_um": [lo, hi],
            "n_nuclear_pixels": int((nuclei & band).sum()),
            "usable_area_um2": float(band.sum() * pixel_um * pixel_um),
            "nuclear_density": float((nuclei & band).sum() / max(band.sum(), 1)),
            "geometry": "circular distance band intersected with DAPI aggregate mask",
        }
        for ch, img in stack.items():
            vals = img[nuclei & band]
            rec[ch] = {
                "n": int(vals.size),
                "median": float(np.median(vals)) if vals.size else None,
                "q25": float(np.percentile(vals, 25)) if vals.size else None,
                "q75": float(np.percentile(vals, 75)) if vals.size else None,
            }
        rows.append(rec)
    return rows


def main() -> None:
    paths = load_paths()
    pixel = float(paths["sample"]["pixel_size_um"])
    fig_dir = EVAL_ROOT / "figures" / "lymphoid"
    res_dir = EVAL_ROOT / "results" / "lymphoid"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_roi_manifest(paths)
    y0, x0 = manifest["lymphoid"]["origin_yx_level0"]
    size = int(manifest["lymphoid"]["size_px"])
    verified = {
        "y_start": int(y0),
        "x_start": int(x0),
        "y_end_exclusive": int(y0) + size,
        "x_end_exclusive": int(x0) + size,
    }
    if size <= 0:
        raise SystemExit(f"Invalid lymphoid ROI: {verified}")

    stack, origin = load_roi_channels(paths, "lymphoid", ["DAPI", "CD45", "CD20", "CD3E", "CD8a", "Ki67", "HLADR", "CD38"])
    proposal = propose_aggregate(stack["DAPI"], stack["CD45"])
    cd20_s = ndi.gaussian_filter(stack["CD20"].astype(np.float32), 8)
    cd20_peak = np.unravel_index(np.argmax(cd20_s), cd20_s.shape)

    overlay = np.dstack([
        np.clip(stack["DAPI"] / max(np.percentile(stack["DAPI"], 99.5), 1), 0, 1),
        np.clip(stack["CD45"] / max(np.percentile(stack["CD45"], 99.5), 1), 0, 1),
        np.clip(stack["CD20"] / max(np.percentile(stack["CD20"], 99.5), 1), 0, 1),
    ])
    fig, ax = plt.subplots(figsize=(6.5, 6.5), facecolor="white")
    ax.imshow(overlay)
    if proposal:
        ax.contour(proposal["mask"], levels=[0.5], colors=["#FFD000"], linewidths=1.0)
        ax.plot(proposal["center_yx_local"][1], proposal["center_yx_local"][0], "o", color="#FFD000", ms=4)
    ax.plot(cd20_peak[1], cd20_peak[0], "x", color="#00E5FF", ms=6)
    ax.set_title("Lymphoid ROI: DAPI-defined proposed boundary (yellow)\nCD20 density peak (cyan). CD45 is support only. Selection is exploratory.")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(fig_dir / "aggregate_proposal_overlay.png", dpi=160, facecolor="white")
    plt.close(fig)

    if proposal:
        cy = origin[0] + proposal["center_yx_local"][0]
        cx = origin[1] + proposal["center_yx_local"][1]
        peri = perimeter_point(proposal["mask"], proposal["center_yx_local"], origin)
        transition = ((cy + peri[0]) / 2.0, (cx + peri[1]) / 2.0)
        # surrounding tissue: continue past the perimeter, stay inside the original ROI
        vy, vx = peri[0] - cy, peri[1] - cx
        norm = max((vy ** 2 + vx ** 2) ** 0.5, 1.0)
        surround = (
            min(max(peri[0] + 180 * vy / norm, origin[0] + 80), origin[0] + size - 80),
            min(max(peri[1] + 180 * vx / norm, origin[1] + 80), origin[1] + size - 80),
        )
        centers = {
            "aggregate_center": (cy, cx),
            "aggregate_perimeter": peri,
            "center_perimeter_transition": transition,
            "adjacent_surrounding": surround,
        }
    else:
        cy = origin[0] + size / 2.0
        cx = origin[1] + size / 2.0
        centers = {"roi_center": (cy, cx)}

    # Keep a complete original-ROI overview, then inspect the aggregate center.
    roi_center = (origin[0] + size / 2.0, origin[1] + size / 2.0)
    panel_center = centers.get("aggregate_center", roi_center)
    for name, channels in PANELS.items():
        generate_panels(
            paths,
            channels=channels,
            fov_ums=[1331.2],
            output_dir=fig_dir / name / "original_roi",
            roi_name="lymphoid",
            center_yx=roi_center,
            ncols=5,
            norm_mode="fixed_channel",
            nested=False,
            annotate=True,
            command="scripts/19_lymphoid_investigation.py original ROI",
        )
        generate_panels(
            paths,
            channels=channels,
            fov_ums=FOVS,
            output_dir=fig_dir / name,
            roi_name="lymphoid",
            center_yx=panel_center,
            ncols=5,
            norm_mode="fixed_channel",
            nested=True,
            annotate=True,
            command="scripts/19_lymphoid_investigation.py",
        )
        generate_panels(
            paths,
            channels=channels,
            fov_ums=FOVS,
            output_dir=fig_dir / name,
            roi_name="lymphoid",
            center_yx=panel_center,
            ncols=5,
            norm_mode="fixed_channel",
            nested=False,
            annotate=False,
            command="scripts/19_lymphoid_investigation.py --plain",
        )

    for loc_name, center in centers.items():
        generate_panels(
            paths,
            channels=PANELS["A_lymphocyte"],
            fov_ums=[100, 50],
            output_dir=fig_dir / "small_fields" / loc_name,
            roi_name="lymphoid",
            center_yx=center,
            ncols=5,
            norm_mode="fixed_channel",
            nested=True,
            annotate=True,
            command=f"scripts/19_lymphoid_investigation.py {loc_name}",
        )

    by = marker_map(load_imaging_order(paths=paths))
    h0, w0 = paths["sample"]["image_shape_cyx"][1:]
    for fov in (500, 200, 100):
        box = crop_box(panel_center, fov_px(fov, pixel), (h0, w0))
        level = choose_level(fov)
        for cname, (r, g, b) in COMPOSITES.items():
            crops = [
                extract_level_crop(paths, by[ch]["channel_index"], box, level)
                for ch in (r, g, b)
            ]
            limits = [(float(np.percentile(c, 1)), float(np.percentile(c, 99.5))) for c in crops]
            render_rgb(
                crops[0], crops[1], crops[2], limits,
                fig_dir / "composites" / f"{cname}_{fov:g}um.png",
                title=f"Lymphoid {cname}",
                legend=f"R {r}  G {g}  B {b}. CD20 retains the existing contamination concern. Overlap is not co-expression proof.",
                pixel_size_um=pixel * ((open_image(paths)["0"].shape[1] / open_image(paths)[level].shape[1] + open_image(paths)["0"].shape[2] / open_image(paths)[level].shape[2]) / 2.0),
                fov_um=fov,
            )

    profiles = None
    if proposal:
        bands = [(0, 25), (25, 50), (50, 100), (100, 200), (200, 400), (400, 700)]
        profiles = {
            "dapi_center": radial_profiles(stack, proposal["mask"], proposal["center_yx_local"], pixel, bands),
            "cd20_peak_center": radial_profiles(stack, proposal["mask"], cd20_peak, pixel, bands),
        }
        yy, xx = np.indices(proposal["mask"].shape)
        dist_um = np.sqrt((yy - proposal["center_yx_local"][0]) ** 2 + (xx - proposal["center_yx_local"][1]) ** 2) * pixel
        eq_radius = np.sqrt(proposal["mask"].sum() * pixel * pixel / np.pi)
        compartments = {
            "central": proposal["mask"] & (dist_um <= 0.4 * eq_radius),
            "peripheral": proposal["mask"] & (dist_um > 0.4 * eq_radius),
            "surrounding": ~proposal["mask"],
        }
        compartment_stats = {}
        nuclei = stack["DAPI"] > np.median(stack["DAPI"])
        for name, region in compartments.items():
            compartment_stats[name] = {
                "definition": {
                    "central": "inside DAPI mask and <= 0.4 equivalent radius from DAPI center",
                    "peripheral": "inside DAPI mask and > 0.4 equivalent radius from DAPI center",
                    "surrounding": "inside original ROI and outside DAPI mask",
                }[name],
                "area_um2": float(region.sum() * pixel * pixel),
                "n_nuclear_pixels": int((nuclei & region).sum()),
            }
            for ch, img in stack.items():
                vals = img[nuclei & region]
                compartment_stats[name][ch] = {
                    "n": int(vals.size),
                    "median": float(np.median(vals)) if vals.size else None,
                    "q25": float(np.percentile(vals, 25)) if vals.size else None,
                    "q75": float(np.percentile(vals, 75)) if vals.size else None,
                }
        fig, axes = plt.subplots(2, 4, figsize=(12, 6), facecolor="white")
        markers = ["CD45", "CD3E", "CD8a", "CD20", "Ki67", "HLADR", "CD38"]
        for ax, marker in zip(axes.ravel(), markers):
            xs = [0.5 * (b["band_um"][0] + b["band_um"][1]) for b in profiles["dapi_center"]]
            ys = [b[marker]["median"] for b in profiles["dapi_center"]]
            ax.plot(xs, ys, marker="o")
            ax.set_title(marker)
            ax.set_xlabel("distance from DAPI center, in-mask pixels (µm)")
        axes.ravel()[-1].axis("off")
        fig.suptitle("Exploratory radial medians; descriptive only; CD20-selected ROI")
        fig.tight_layout()
        fig.savefig(fig_dir / "radial_profiles.png", dpi=160, facecolor="white")
        plt.close(fig)

    record = {
        "roi_verified": verified,
        "original_selection": "algorithmic CD20 density; not independent evidence of a B-cell aggregate",
        "proposal": None if not proposal else {k: v for k, v in proposal.items() if k not in {"mask", "score"}},
        "cd20_peak_local_yx": [int(cd20_peak[0]), int(cd20_peak[1])],
        "centers_level0_yx": {k: [float(v[0]), float(v[1])] for k, v in centers.items()},
        "manual_correction": "boundary and centers are exploratory and may be edited in this JSON",
        "profiles": profiles,
        "compartments": compartment_stats if proposal else None,
        "area_mm2": float(proposal["mask"].sum() * pixel * pixel / 1e6) if proposal else None,
        "equivalent_diameter_um": float(2 * np.sqrt(proposal["mask"].sum() * pixel * pixel / np.pi)) if proposal else None,
    }
    if proposal:
        np.save(res_dir / "proposed_aggregate_mask.npy", proposal["mask"].astype(np.uint8))
    (res_dir / "lymphoid_investigation.json").write_text(json.dumps(record, indent=2))

    # local ROI registry for later scripts
    roi_path = EVAL_ROOT / "results" / "phase2c" / "rois.json"
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    rois = json.loads(roi_path.read_text()) if roi_path.exists() else {}
    rois["lymphoid"] = {
        "roi": "lymphoid",
        "y_start": verified["y_start"],
        "x_start": verified["x_start"],
        "y_end_exclusive": verified["y_end_exclusive"],
        "x_end_exclusive": verified["x_end_exclusive"],
        "center_y": verified["y_start"] + size / 2.0,
        "center_x": verified["x_start"] + size / 2.0,
        "source": "validation_rois",
    }
    roi_path.write_text(json.dumps(rois, indent=2))
    print("Lymphoid investigation complete")


if __name__ == "__main__":
    main()

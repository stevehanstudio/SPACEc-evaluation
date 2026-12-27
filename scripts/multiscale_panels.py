"""Reusable registered grayscale channel panels at multiple physical scales.

Coordinates use level-0 pixels, origin top-left, Y down, X right, ends exclusive.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from channel_meta import channel_label, load_imaging_order, marker_map
from eval_common import EVAL_ROOT, load_paths, load_roi_manifest
from overview_common import open_image


def fov_px(fov_um: float, pixel_size_um: float) -> int:
    return max(1, int(round(fov_um / pixel_size_um)))


def crop_box(center_yx: tuple[float, float], size_px: int, slide_hw: tuple[int, int]) -> dict:
    """Return an exclusive level-0 box centered on center_yx, clipped to the slide."""
    cy, cx = center_yx
    half = size_px / 2.0
    y0 = int(math.floor(cy - half))
    x0 = int(math.floor(cx - half))
    y1 = y0 + size_px
    x1 = x0 + size_px
    h, w = slide_hw
    y0c, x0c = max(0, y0), max(0, x0)
    y1c, x1c = min(h, y1), min(w, x1)
    return {
        "y_start": y0c,
        "x_start": x0c,
        "y_end_exclusive": y1c,
        "x_end_exclusive": x1c,
        "requested_y_start": y0,
        "requested_x_start": x0,
        "requested_y_end_exclusive": y1,
        "requested_x_end_exclusive": x1,
        "center_y": float(cy),
        "center_x": float(cx),
        "size_px": int(size_px),
    }


def choose_level(fov_um: float, target_px: int = 1024) -> str:
    """Pick a pyramid level whose native crop is near the target display size."""
    # Level 0 is 0.325 um; each coarser level is about 2x.
    # Prefer the finest level that still keeps the crop manageable.
    if fov_um <= 220:
        return "0"
    if fov_um <= 550:
        return "1"
    if fov_um <= 1200:
        return "2"
    if fov_um <= 2500:
        return "3"
    return "4"


def level_scale(paths: dict, level: str) -> tuple[float, float]:
    image = open_image(paths)
    h0, w0 = image["0"].shape[1:]
    h, w = image[str(level)].shape[1:]
    return h0 / h, w0 / w


def extract_level_crop(paths: dict, channel: int, box: dict, level: str) -> np.ndarray:
    image = open_image(paths)
    fy, fx = level_scale(paths, level)
    y0 = int(math.floor(box["y_start"] / fy))
    x0 = int(math.floor(box["x_start"] / fx))
    y1 = int(math.ceil(box["y_end_exclusive"] / fy))
    x1 = int(math.ceil(box["x_end_exclusive"] / fx))
    h, w = image[str(level)].shape[1:]
    y0, x0 = max(0, y0), max(0, x0)
    y1, x1 = min(h, y1), min(w, x1)
    return np.asarray(image[str(level)][channel, y0:y1, x0:x1])


def display_limits_for(
    crops: list[np.ndarray],
    mode: str,
    provided: tuple[float, float] | None = None,
    shared: bool = False,
) -> list[tuple[float, float]]:
    if mode == "user" and provided is not None:
        return [provided] * len(crops)
    if mode == "shared" or shared:
        stacked = np.concatenate([c.ravel() for c in crops]) if crops else np.array([0.0])
        lo, hi = np.percentile(stacked, [1.0, 99.5])
        if hi <= lo:
            hi = lo + 1.0
        return [(float(lo), float(hi))] * len(crops)
    limits = []
    for crop in crops:
        lo, hi = np.percentile(crop, [1.0, 99.5])
        if hi <= lo:
            hi = lo + 1.0
        limits.append((float(lo), float(hi)))
    return limits


def normalize_crop(crop: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    lo, hi = limits
    scaled = (crop.astype(np.float32) - lo) / (hi - lo)
    return np.clip(scaled, 0.0, 1.0)


def add_scalebar(ax, width_px: int, pixel_size_um: float, length_um: float | None = None) -> float:
    if length_um is None:
        target = max(10.0, width_px * pixel_size_um * 0.2)
        for candidate in (10, 20, 25, 50, 100, 200, 250, 500, 1000):
            if candidate <= target * 1.2:
                length_um = float(candidate)
        length_um = length_um or 10.0
    length_px = length_um / pixel_size_um
    y = ax.get_images()[0].get_array().shape[0] - max(8, width_px * 0.04)
    x0 = max(6, width_px * 0.04)
    ax.plot([x0, x0 + length_px], [y, y], color="white", lw=2.2, solid_capstyle="butt")
    ax.text(
        x0,
        y - max(6, width_px * 0.03),
        f"{int(length_um) if float(length_um).is_integer() else length_um} µm",
        color="white",
        fontsize=8,
        va="bottom",
    )
    return float(length_um)


def nested_rect_in_parent(parent: dict, child: dict) -> tuple[float, float, float, float]:
    """Return child rectangle in parent pixel coordinates: x, y, w, h."""
    x = child["x_start"] - parent["x_start"]
    y = child["y_start"] - parent["y_start"]
    w = child["x_end_exclusive"] - child["x_start"]
    h = child["y_end_exclusive"] - child["y_start"]
    return float(x), float(y), float(w), float(h)


def resolve_roi(paths: dict, name: str) -> dict:
    if name in {"lymphoid", "vascular", "invasive"}:
        manifest = load_roi_manifest(paths)
        rec = manifest[name]
        y0, x0 = rec["origin_yx_level0"]
        size = int(rec["size_px"])
        return {
            "roi": name,
            "y_start": int(y0),
            "x_start": int(x0),
            "y_end_exclusive": int(y0) + size,
            "x_end_exclusive": int(x0) + size,
            "center_y": float(y0) + size / 2.0,
            "center_x": float(x0) + size / 2.0,
            "source": "validation_rois",
        }
    local = EVAL_ROOT / "results" / "phase2c" / "rois.json"
    if local.exists():
        data = json.loads(local.read_text())
        if name in data:
            return data[name]
    candidate = EVAL_ROOT / "results" / "epithelial_surface" / "epithelial_surface_candidate.json"
    if name == "epithelial_surface" and candidate.exists():
        rec = json.loads(candidate.read_text())
        return {
            "roi": name,
            "y_start": int(rec["y_start"]),
            "x_start": int(rec["x_start"]),
            "y_end_exclusive": int(rec["y_end_exclusive"]),
            "x_end_exclusive": int(rec["x_end_exclusive"]),
            "center_y": float(rec["center_y"]),
            "center_x": float(rec["center_x"]),
            "source": "epithelial_surface_candidate",
        }
    raise KeyError(f"Unknown ROI {name}")


def render_panel(
    images: list[np.ndarray],
    labels: list[str],
    limits: list[tuple[float, float]],
    output: Path,
    title: str,
    pixel_size_um: float,
    fov_um: float,
    ncols: int,
    nested: dict | None = None,
    parent_box: dict | None = None,
    annotate: bool = True,
    dpi: int = 160,
) -> None:
    n = len(images)
    ncols = max(1, min(ncols, n))
    nrows = int(math.ceil(n / ncols))
    fig_w = 3.1 * ncols
    fig_h = 3.25 * nrows + (0.45 if annotate else 0.15)
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), facecolor="white")
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.set_facecolor("black")
        if i >= n:
            ax.axis("off")
            ax.set_facecolor("white")
            continue
        ax.imshow(normalize_crop(images[i], limits[i]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        if annotate:
            ax.set_title(labels[i], fontsize=9, color="black")
            add_scalebar(ax, images[i].shape[1], pixel_size_um)
            if nested and parent_box:
                x, y, w, h = nested_rect_in_parent(parent_box, nested)
                # Convert level-0 nested box into the displayed crop pixels.
                sy = images[i].shape[0] / max(parent_box["y_end_exclusive"] - parent_box["y_start"], 1)
                sx = images[i].shape[1] / max(parent_box["x_end_exclusive"] - parent_box["x_start"], 1)
                ax.add_patch(
                    Rectangle((x * sx, y * sy), w * sx, h * sy, fill=False, edgecolor="#FFD000", lw=1.2)
                )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#222222")
    if annotate:
        fig.suptitle(f"{title}  |  FOV {fov_um:g} µm", fontsize=11, color="black")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)


def render_rgb(
    red: np.ndarray,
    green: np.ndarray,
    blue: np.ndarray,
    limits: list[tuple[float, float]],
    output: Path,
    title: str,
    legend: str,
    pixel_size_um: float,
    fov_um: float,
    annotate: bool = True,
    dpi: int = 160,
) -> None:
    rgb = np.dstack(
        [
            normalize_crop(red, limits[0]),
            normalize_crop(green, limits[1]),
            normalize_crop(blue, limits[2]),
        ]
    )
    fig, ax = plt.subplots(figsize=(6.2, 6.4), facecolor="white")
    ax.set_facecolor("black")
    ax.imshow(rgb, interpolation="nearest")
    if annotate:
        add_scalebar(ax, rgb.shape[1], pixel_size_um)
        ax.set_title(f"{title}\n{legend}  |  FOV {fov_um:g} µm", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)


def generate_panels(
    paths: dict,
    channels: list[str],
    fov_ums: list[float],
    output_dir: Path,
    roi_name: str | None = None,
    center_yx: tuple[float, float] | None = None,
    ncols: int = 5,
    level: str | None = None,
    norm_mode: str = "fixed_channel",
    user_limits: dict[str, tuple[float, float]] | None = None,
    nested: bool = True,
    annotate: bool = True,
    command: str = "",
    stem_prefix: str | None = None,
) -> list[Path]:
    records = load_imaging_order(paths=paths)
    by_marker = marker_map(records)
    pixel = float(paths["sample"]["pixel_size_um"])
    h0, w0 = paths["sample"]["image_shape_cyx"][1:]
    if center_yx is None:
        if not roi_name:
            raise ValueError("Provide --roi or --center-yx")
        roi = resolve_roi(paths, roi_name)
        center_yx = (roi["center_y"], roi["center_x"])
        roi_id = roi_name
    else:
        roi_id = roi_name or "custom"

    # Fixed per-channel limits from the largest requested FOV, reused at finer scales.
    largest = max(fov_ums)
    largest_box = crop_box(center_yx, fov_px(largest, pixel), (h0, w0))
    largest_level = level or choose_level(largest)
    reference_crops = [
        extract_level_crop(paths, by_marker[ch]["channel_index"], largest_box, largest_level)
        for ch in channels
    ]
    if norm_mode == "independent":
        fixed_limits = None
    elif norm_mode == "user" and user_limits:
        fixed_limits = [user_limits[ch] for ch in channels]
    elif norm_mode == "shared":
        fixed_limits = display_limits_for(reference_crops, "shared")
    else:
        fixed_limits = display_limits_for(reference_crops, "independent")

    written = []
    boxes = []
    for fov in sorted(fov_ums, reverse=True):
        size = fov_px(fov, pixel)
        box = crop_box(center_yx, size, (h0, w0))
        boxes.append((fov, box))
    box_by_fov = {fov: box for fov, box in boxes}

    for i, fov in enumerate(sorted(fov_ums, reverse=True)):
        box = box_by_fov[fov]
        src_level = level or choose_level(fov)
        fy, fx = level_scale(paths, src_level)
        display_pixel = pixel * ((fy + fx) / 2.0)
        crops = [
            extract_level_crop(paths, by_marker[ch]["channel_index"], box, src_level)
            for ch in channels
        ]
        if norm_mode == "independent" or fixed_limits is None:
            limits = display_limits_for(crops, "independent")
        else:
            limits = fixed_limits
        labels = [channel_label(by_marker[ch]) for ch in channels]
        child = None
        smaller = [f for f in fov_ums if f < fov]
        if nested and smaller:
            child = box_by_fov[max(smaller)]
        stem = f"{stem_prefix or roi_id}_{fov:g}um"
        out = output_dir / f"{stem}{'' if annotate else '_plain'}.png"
        render_panel(
            crops,
            labels,
            limits,
            out,
            title=f"{roi_id}: " + ", ".join(channels),
            pixel_size_um=display_pixel,
            fov_um=fov,
            ncols=ncols,
            nested=child,
            parent_box=box,
            annotate=annotate,
        )
        sidecar = {
            "roi": roi_id,
            "source_level": src_level,
            "source_shape_cyx": list(open_image(paths)[src_level].shape),
            "level0_box": box,
            "center_yx": [center_yx[0], center_yx[1]],
            "fov_um": fov,
            "pixel_size_um_level0": pixel,
            "display_pixel_size_um": display_pixel,
            "channels": [
                {
                    "marker": ch,
                    "round": by_marker[ch]["round"],
                    "fluorophore": by_marker[ch]["fluorophore"],
                    "display_limits": list(limits[j]),
                }
                for j, ch in enumerate(channels)
            ],
            "normalization": norm_mode,
            "output": out.name,
            "output_shape": list(crops[0].shape),
            "command": command,
            "nested_child_fov_um": max(smaller) if smaller else None,
        }
        out.with_suffix(".json").write_text(json.dumps(sidecar, indent=2))
        written.append(out)
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate registered multiscale channel panels.")
    p.add_argument("--roi", default=None)
    p.add_argument("--center-yx", nargs=2, type=float, default=None)
    p.add_argument("--channels", nargs="+", required=True)
    p.add_argument("--fov-um", nargs="+", type=float, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ncols", type=int, default=5)
    p.add_argument("--level", default=None)
    p.add_argument("--norm", default="fixed_channel", choices=["independent", "fixed_channel", "shared", "user"])
    p.add_argument("--no-nested", action="store_true")
    p.add_argument("--plain", action="store_true")
    p.add_argument("--contact-sheet", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = load_paths()
    center = tuple(args.center_yx) if args.center_yx else None
    command = "python scripts/multiscale_panels.py " + " ".join(shlex.quote(a) for a in (argv or sys.argv[1:]))
    written = generate_panels(
        paths,
        channels=args.channels,
        fov_ums=args.fov_um,
        output_dir=args.output,
        roi_name=args.roi,
        center_yx=center,
        ncols=args.ncols,
        level=args.level,
        norm_mode=args.norm,
        nested=not args.no_nested,
        annotate=not args.plain,
        command=command,
    )
    if args.contact_sheet and written:
        print(f"Wrote {len(written)} panels to {args.output}")
    else:
        print(f"Wrote {len(written)} panels to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

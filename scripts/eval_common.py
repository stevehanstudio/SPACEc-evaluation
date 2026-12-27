"""Shared helpers for local SPACEc evaluation runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

EVAL_ROOT = Path(__file__).resolve().parents[1]
PATHS_FILE = EVAL_ROOT / "configs" / "paths.yaml"


def load_paths() -> dict:
    if not PATHS_FILE.exists():
        raise FileNotFoundError(
            f"Missing {PATHS_FILE}. Copy configs/paths.example.yaml to configs/paths.yaml."
        )
    with PATHS_FILE.open() as fh:
        return yaml.safe_load(fh)


def roi_dir(paths: dict) -> Path:
    return Path(paths["validation_rois"]["directory"])


def load_roi_manifest(paths: dict) -> dict:
    return json.loads(Path(paths["validation_rois"]["metadata"]).read_text())


def load_roi_stack(paths: dict, roi: str) -> tuple[np.ndarray, list[str]]:
    import tifffile

    manifest = load_roi_manifest(paths)
    names = list(manifest[roi]["channels"])
    stack = tifffile.imread(roi_dir(paths) / f"{roi}.ome.tif")
    if stack.shape[0] != len(names):
        raise ValueError(f"{roi}: {stack.shape[0]} planes vs {len(names)} channel names")
    return stack, names


def load_production_mask(paths: dict, roi: str) -> np.ndarray:
    import tifffile

    return tifffile.imread(roi_dir(paths) / f"{roi}_mask_dapi_only.tif").astype(np.uint32)


def channel_index(names: list[str], channel: str) -> int:
    try:
        return names.index(channel)
    except ValueError as exc:
        raise KeyError(f"Channel {channel} not in {names}") from exc


def mask_areas(mask: np.ndarray) -> np.ndarray:
    counts = np.bincount(mask.ravel())
    if counts.size <= 1:
        return np.array([], dtype=np.int64)
    areas = counts[1:]
    return areas[areas > 0]


def equivalent_diameter(areas: np.ndarray) -> np.ndarray:
    return 2.0 * np.sqrt(areas / np.pi)


def touching_mask_percentage(mask: np.ndarray) -> float:
    labeled = mask > 0
    if not labeled.any():
        return 0.0
    touch = np.zeros(mask.shape, dtype=bool)
    touch[:, 1:] |= labeled[:, 1:] & labeled[:, :-1] & (mask[:, 1:] != mask[:, :-1])
    touch[:, :-1] |= labeled[:, 1:] & labeled[:, :-1] & (mask[:, 1:] != mask[:, :-1])
    touch[1:, :] |= labeled[1:, :] & labeled[:-1, :] & (mask[1:, :] != mask[:-1, :])
    touch[:-1, :] |= labeled[1:, :] & labeled[:-1, :] & (mask[1:, :] != mask[:-1, :])
    return 100.0 * float(touch.sum()) / float(labeled.sum())


def object_count(mask: np.ndarray) -> int:
    labels = np.unique(mask)
    return int(np.count_nonzero(labels > 0))


def border_object_fraction(mask: np.ndarray) -> float:
    labels = np.unique(
        np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    )
    labels = labels[labels > 0]
    n = object_count(mask)
    if n == 0:
        return 0.0
    return float(len(labels)) / float(n)


def border_label_set(mask: np.ndarray, margin_px: int = 0) -> set[int]:
    h, w = mask.shape
    m = max(int(margin_px), 0)
    strips = [
        mask[: m + 1, :].ravel(),
        mask[h - m - 1 :, :].ravel(),
        mask[:, : m + 1].ravel(),
        mask[:, w - m - 1 :].ravel(),
    ]
    labels = np.unique(np.concatenate(strips))
    return {int(v) for v in labels if v > 0}


def object_centroids(mask: np.ndarray) -> dict[int, tuple[float, float]]:
    """Return label -> (y, x) centroid in pixel coordinates."""
    flat = mask.ravel()
    if flat.size == 0 or int(flat.max()) == 0:
        return {}
    counts = np.bincount(flat)
    ys, xs = np.indices(mask.shape)
    sum_y = np.bincount(flat, weights=ys.ravel(), minlength=counts.size)
    sum_x = np.bincount(flat, weights=xs.ravel(), minlength=counts.size)
    centers = {}
    for lab in range(1, counts.size):
        if counts[lab] > 0:
            centers[lab] = (float(sum_y[lab] / counts[lab]), float(sum_x[lab] / counts[lab]))
    return centers


def label_means(mask: np.ndarray, image: np.ndarray) -> np.ndarray:
    flat = mask.ravel()
    counts = np.bincount(flat)
    sums = np.bincount(flat, weights=image.ravel().astype(np.float64), minlength=counts.size)
    means = np.zeros(counts.size, dtype=np.float64)
    valid = counts > 0
    means[valid] = sums[valid] / counts[valid]
    return means


def object_areas(mask: np.ndarray) -> dict[int, int]:
    counts = np.bincount(mask.ravel())
    return {int(i): int(counts[i]) for i in range(1, counts.size) if counts[i] > 0}


def match_objects_one_to_one(
    ref: np.ndarray, cand: np.ndarray, iou_thresh: float = 0.5
) -> dict:
    """Greedy one-to-one matching by descending IoU.

    A pair is eligible when IoU >= iou_thresh. Each object is used at most once.
    Denominators are the consecutive object counts of each mask.
    """
    ref_c, n_ref = relabel_consecutive(ref)
    cand_c, n_cand = relabel_consecutive(cand)
    both = (ref_c > 0) & (cand_c > 0)
    matches: list[dict] = []
    if both.any() and n_ref and n_cand:
        keys = ref_c[both].astype(np.int64) * (n_cand + 1) + cand_c[both].astype(np.int64)
        uniq, inter = np.unique(keys, return_counts=True)
        ref_ids = (uniq // (n_cand + 1)).astype(np.int32)
        cand_ids = (uniq % (n_cand + 1)).astype(np.int32)
        ref_area = np.bincount(ref_c.ravel(), minlength=n_ref + 1)
        cand_area = np.bincount(cand_c.ravel(), minlength=n_cand + 1)
        union = ref_area[ref_ids] + cand_area[cand_ids] - inter
        iou = inter / np.maximum(union, 1)
        order = np.argsort(-iou)
        used_ref: set[int] = set()
        used_cand: set[int] = set()
        ref_cent = object_centroids(ref_c)
        cand_cent = object_centroids(cand_c)
        for idx in order:
            if iou[idx] < iou_thresh:
                break
            r = int(ref_ids[idx])
            c = int(cand_ids[idx])
            if r in used_ref or c in used_cand:
                continue
            used_ref.add(r)
            used_cand.add(c)
            ry, rx = ref_cent[r]
            cy, cx = cand_cent[c]
            matches.append(
                {
                    "ref_id": r,
                    "cand_id": c,
                    "iou": float(iou[idx]),
                    "intersection": int(inter[idx]),
                    "ref_area": int(ref_area[r]),
                    "cand_area": int(cand_area[c]),
                    "area_diff": int(cand_area[c] - ref_area[r]),
                    "centroid_dy": float(cy - ry),
                    "centroid_dx": float(cx - rx),
                    "centroid_disp_px": float(np.hypot(cy - ry, cx - rx)),
                }
            )
        unmatched_ref = [i for i in range(1, n_ref + 1) if i not in used_ref]
        unmatched_cand = [i for i in range(1, n_cand + 1) if i not in used_cand]
    else:
        unmatched_ref = list(range(1, n_ref + 1))
        unmatched_cand = list(range(1, n_cand + 1))

    return {
        "matching": "greedy one-to-one by descending IoU",
        "iou_threshold": iou_thresh,
        "n_ref": n_ref,
        "n_cand": n_cand,
        "n_matched": len(matches),
        "denominator_ref": n_ref,
        "denominator_cand": n_cand,
        "match_rate_ref": (len(matches) / n_ref) if n_ref else 0.0,
        "match_rate_cand": (len(matches) / n_cand) if n_cand else 0.0,
        "unmatched_ref": unmatched_ref,
        "unmatched_cand": unmatched_cand,
        "n_unmatched_ref": len(unmatched_ref),
        "n_unmatched_cand": len(unmatched_cand),
        "matches": matches,
        "ref_relabelled": ref_c,
        "cand_relabelled": cand_c,
    }


def split_merge_counts(ref: np.ndarray, cand: np.ndarray, frac_thresh: float = 0.10) -> dict:
    overlap, ref_area, cand_area = _label_overlap(ref, cand)
    n_ref = int(ref_area.size - 1)
    n_cand = int(cand_area.size - 1)
    splits = 0
    merges = 0
    if n_ref and n_cand:
        for r in range(1, n_ref + 1):
            row = overlap[r, 1:]
            partners = np.flatnonzero(row > 0)
            if partners.size > 1:
                frac = row[partners] / max(ref_area[r], 1)
                if np.count_nonzero(frac >= frac_thresh) > 1:
                    splits += 1
        for c in range(1, n_cand + 1):
            col = overlap[1:, c]
            partners = np.flatnonzero(col > 0)
            if partners.size > 1:
                frac = col[partners] / max(cand_area[c], 1)
                if np.count_nonzero(frac >= frac_thresh) > 1:
                    merges += 1
    return {
        "potential_splits": splits,
        "potential_merges": merges,
        "split_merge_fraction_threshold": frac_thresh,
        "split_denominator": n_ref,
        "merge_denominator": n_cand,
    }


def expand_nuclear_mask(mask: np.ndarray, radius_px: float) -> tuple[np.ndarray, dict]:
    """Distance-limited, non-overlapping expansion that keeps original label IDs.

    Shared territory is assigned by nearest original nuclear pixel. Original
    nuclear pixels are never overwritten.
    """
    from scipy.ndimage import distance_transform_edt

    if radius_px < 0:
        raise ValueError("radius_px must be >= 0")
    nuclear = mask.astype(np.uint32, copy=True)
    if radius_px == 0 or not np.any(nuclear):
        return nuclear, {
            "radius_px": float(radius_px),
            "n_labels": object_count(nuclear),
            "identity_preserved": True,
        }

    background = nuclear == 0
    dist, indices = distance_transform_edt(background, return_indices=True)
    nearest = nuclear[indices[0], indices[1]]
    expand = background & (dist <= float(radius_px)) & (nearest > 0)
    expanded = nuclear.copy()
    expanded[expand] = nearest[expand]

    # Competition: pixels within radius of more than a nearest-only assignment
    # are already resolved by EDT. Record how often a label failed to claim
    # pixels that lie within its own radius because a neighbor was closer.
    identity_ok = bool(np.array_equal(expanded[nuclear > 0], nuclear[nuclear > 0]))
    labels_before = set(np.unique(nuclear[nuclear > 0]).tolist())
    labels_after = set(np.unique(expanded[expanded > 0]).tolist())
    return expanded, {
        "radius_px": float(radius_px),
        "n_labels": object_count(expanded),
        "identity_preserved": identity_ok and labels_before == labels_after,
        "n_expanded_pixels": int(expand.sum()),
        "nearest_label_assignment": True,
    }


def expansion_metrics(
    nuclear: np.ndarray, expanded: np.ndarray, radius_px: float, pixel_size_um: float
) -> dict:
    from scipy.ndimage import distance_transform_edt

    nuc_areas = object_areas(nuclear)
    exp_areas = object_areas(expanded)
    labels = sorted(nuc_areas)
    added = []
    effective = []
    limited = 0
    background = nuclear == 0
    dist_bg, indices = distance_transform_edt(background, return_indices=True)
    nearest = nuclear[indices[0], indices[1]]
    max_lab = int(max(labels) if labels else 0)
    unrestricted_counts = np.bincount(
        nearest[background & (dist_bg <= radius_px)].ravel(), minlength=max_lab + 1
    )
    ring_mask = (expanded > 0) & background
    for lab in labels:
        n_area = nuc_areas[lab]
        e_area = exp_areas.get(lab, n_area)
        add = e_area - n_area
        added.append(add)
        ring = ring_mask & (expanded == lab)
        if ring.any():
            effective.append(float(dist_bg[ring].mean()))
        else:
            effective.append(0.0)
        unrestricted = int(unrestricted_counts[lab]) if lab < unrestricted_counts.size else 0
        if unrestricted > 0 and add < 0.95 * unrestricted:
            limited += 1
        elif unrestricted == 0 and add == 0 and radius_px > 0:
            limited += 1

    n = len(labels)
    return {
        "n_nuclei": n,
        "median_nuclear_area_px": float(np.median(list(nuc_areas.values()))) if n else 0.0,
        "median_expanded_area_px": float(np.median([exp_areas.get(l, 0) for l in labels])) if n else 0.0,
        "median_added_ring_area_px": float(np.median(added)) if added else 0.0,
        "mean_added_ring_area_px": float(np.mean(added)) if added else 0.0,
        "median_nuclear_area_um2": float(np.median(list(nuc_areas.values())) * pixel_size_um**2) if n else 0.0,
        "median_expanded_area_um2": float(
            np.median([exp_areas.get(l, 0) for l in labels]) * pixel_size_um**2
        )
        if n
        else 0.0,
        "median_added_ring_area_um2": float(np.median(added) * pixel_size_um**2) if added else 0.0,
        "mask_coverage_frac": float((expanded > 0).mean()),
        "nuclear_coverage_frac": float((nuclear > 0).mean()),
        "touching_mask_pct": touching_mask_percentage(expanded),
        "median_effective_expansion_px": float(np.median(effective)) if effective else 0.0,
        "median_effective_expansion_um": float(np.median(effective) * pixel_size_um) if effective else 0.0,
        "crowding_limited_objects": int(limited),
        "crowding_limited_frac": (limited / n) if n else 0.0,
        "radius_px": float(radius_px),
        "radius_um": float(radius_px * pixel_size_um),
    }


def roi_coordinate_record(
    roi: str,
    origin_yx: list[int] | tuple[int, int],
    size_px: int,
    slide_hw: tuple[int, int],
    pixel_size_um: float,
    pyramid_level: int = 0,
    downsample_factor: float = 1.0,
) -> dict:
    y0, x0 = int(origin_yx[0]), int(origin_yx[1])
    h, w = int(slide_hw[0]), int(slide_hw[1])
    y1 = y0 + int(size_px)
    x1 = x0 + int(size_px)
    cy = y0 + size_px / 2.0
    cx = x0 + size_px / 2.0
    return {
        "roi": roi,
        "origin_convention": "level-0 (y, x); Y increases downward, X increases rightward",
        "end_coordinates": "exclusive",
        "pyramid_level": pyramid_level,
        "downsample_factor": downsample_factor,
        "pixel_size_um": pixel_size_um,
        "slide_height_px": h,
        "slide_width_px": w,
        "y_start": y0,
        "x_start": x0,
        "y_end_exclusive": y1,
        "x_end_exclusive": x1,
        "center_y": cy,
        "center_x": cx,
        "height_px": int(size_px),
        "width_px": int(size_px),
        "height_um": float(size_px * pixel_size_um),
        "width_um": float(size_px * pixel_size_um),
        "y_start_pct": 100.0 * y0 / h,
        "x_start_pct": 100.0 * x0 / w,
        "center_y_pct": 100.0 * cy / h,
        "center_x_pct": 100.0 * cx / w,
    }


def local_to_slide(
    y_local: float, x_local: float, origin_yx: list[int] | tuple[int, int]
) -> tuple[float, float]:
    return float(origin_yx[0]) + float(y_local), float(origin_yx[1]) + float(x_local)


def slide_to_physical(y_slide: float, x_slide: float, pixel_size_um: float) -> tuple[float, float]:
    return float(y_slide) * pixel_size_um, float(x_slide) * pixel_size_um


def summarize_mask(mask: np.ndarray, pixel_size_um: float) -> dict:
    areas = mask_areas(mask)
    n_cells = int(areas.size)
    area_mm2 = (mask.shape[0] * pixel_size_um / 1000.0) * (
        mask.shape[1] * pixel_size_um / 1000.0
    )
    diam = equivalent_diameter(areas) if n_cells else np.array([])
    return {
        "n_cells": n_cells,
        "density_per_mm2": n_cells / area_mm2 if area_mm2 else 0.0,
        "median_area_px": float(np.median(areas)) if n_cells else 0.0,
        "median_area_um2": float(np.median(areas) * pixel_size_um**2) if n_cells else 0.0,
        "median_equivalent_diameter_px": float(np.median(diam)) if n_cells else 0.0,
        "median_equivalent_diameter_um": float(np.median(diam) * pixel_size_um)
        if n_cells
        else 0.0,
        "mask_coverage_frac": float((mask > 0).mean()),
        "touching_mask_pct": touching_mask_percentage(mask),
        "border_object_frac": border_object_fraction(mask),
        "roi_area_mm2": area_mm2,
    }


def relabel_consecutive(mask: np.ndarray) -> tuple[np.ndarray, int]:
    labels = np.unique(mask)
    labels = labels[labels > 0]
    mapping = np.zeros(int(mask.max()) + 1 if mask.size else 1, dtype=np.int32)
    mapping[labels] = np.arange(1, labels.size + 1, dtype=np.int32)
    return mapping[mask], int(labels.size)


def _label_overlap(ref: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref, n_ref = relabel_consecutive(ref)
    cand, n_cand = relabel_consecutive(cand)
    both = (ref > 0) & (cand > 0)
    if not both.any() or n_ref == 0 or n_cand == 0:
        return (
            np.zeros((n_ref + 1, n_cand + 1), dtype=np.int64),
            np.bincount(ref.ravel(), minlength=n_ref + 1),
            np.bincount(cand.ravel(), minlength=n_cand + 1),
        )
    keys = ref[both].astype(np.int64) * (n_cand + 1) + cand[both].astype(np.int64)
    overlap = np.bincount(keys, minlength=(n_ref + 1) * (n_cand + 1)).reshape(
        n_ref + 1, n_cand + 1
    )
    ref_area = np.bincount(ref.ravel(), minlength=n_ref + 1)
    cand_area = np.bincount(cand.ravel(), minlength=n_cand + 1)
    return overlap, ref_area, cand_area


def compare_masks(ref: np.ndarray, cand: np.ndarray, iou_thresh: float = 0.5) -> dict:
    overlap, ref_area, cand_area = _label_overlap(ref, cand)
    n_ref = int(ref_area.size - 1)
    n_cand = int(cand_area.size - 1)
    matched_ref = 0
    matched_cand = 0
    ious = []
    splits = 0
    merges = 0

    if n_ref and n_cand:
        for r in range(1, n_ref + 1):
            row = overlap[r, 1:]
            partners = np.flatnonzero(row > 0)
            if partners.size == 0:
                continue
            if partners.size > 1:
                # Count a split only when at least two partners each cover >=10% of the ref object.
                frac = row[partners] / max(ref_area[r], 1)
                if np.count_nonzero(frac >= 0.10) > 1:
                    splits += 1
            best = int(partners[np.argmax(row[partners])]) + 1
            inter = int(overlap[r, best])
            union = int(ref_area[r] + cand_area[best] - inter)
            iou = inter / union if union else 0.0
            ious.append(iou)
            if iou >= iou_thresh:
                matched_ref += 1

        for c in range(1, n_cand + 1):
            col = overlap[1:, c]
            partners = np.flatnonzero(col > 0)
            if partners.size > 1:
                frac = col[partners] / max(cand_area[c], 1)
                if np.count_nonzero(frac >= 0.10) > 1:
                    merges += 1
            if partners.size:
                best = int(partners[np.argmax(col[partners])]) + 1
                inter = int(overlap[best, c])
                union = int(ref_area[best] + cand_area[c] - inter)
                iou = inter / union if union else 0.0
                if iou >= iou_thresh:
                    matched_cand += 1

    inter_fg = int(((ref > 0) & (cand > 0)).sum())
    union_fg = int(((ref > 0) | (cand > 0)).sum())
    return {
        "n_ref": n_ref,
        "n_cand": n_cand,
        "object_matching_rate_ref": matched_ref / n_ref if n_ref else 0.0,
        "object_matching_rate_cand": matched_cand / n_cand if n_cand else 0.0,
        "mean_best_iou": float(np.mean(ious)) if ious else 0.0,
        "median_best_iou": float(np.median(ious)) if ious else 0.0,
        "foreground_iou": inter_fg / union_fg if union_fg else 0.0,
        "potential_splits": splits,
        "potential_merges": merges,
        "iou_threshold": iou_thresh,
    }


def histogram_stats(hist: np.ndarray) -> dict:
    """Exact intensity statistics from a uint16 histogram."""
    hist = np.asarray(hist, dtype=np.int64)
    n = int(hist.sum())
    if n == 0:
        return {"n": 0}
    values = np.flatnonzero(hist)
    cdf = np.cumsum(hist)
    def percentile(p: float) -> float:
        target = (p / 100.0) * (n - 1)
        idx = int(np.searchsorted(cdf, target + 1, side="left"))
        return float(min(idx, hist.size - 1))
    weighted = float(np.dot(np.arange(hist.size, dtype=np.float64), hist) / n)
    return {
        "n": n,
        "min": float(values[0]),
        "max": float(values[-1]),
        "mean": weighted,
        "median": percentile(50),
        "p1": percentile(1),
        "p5": percentile(5),
        "p25": percentile(25),
        "p75": percentile(75),
        "p95": percentile(95),
        "p99": percentile(99),
        "p99_5": percentile(99.5),
        "p99_9": percentile(99.9),
        "zero_frac": float(hist[0] / n),
        "ceiling_frac": float(hist[-1] / n) if hist.size >= 65536 else 0.0,
    }


def exclusive_dapi_categories(dapi_median: np.ndarray, convincing_thresh: float, weak_thresh: float) -> dict:
    """Partition objects into mutually exclusive DAPI categories."""
    dapi_median = np.asarray(dapi_median)
    convincing = dapi_median >= convincing_thresh
    weak = dapi_median < weak_thresh
    return {
        "n": int(dapi_median.size),
        "convincing_inclusive": int(convincing.sum()),
        "weak_inclusive": int(weak.sum()),
        "overlap_inclusive": int((convincing & weak).sum()),
        "neither_inclusive": int((~convincing & ~weak).sum()),
        "exclusive_weak": int((weak & ~convincing).sum()),
        "exclusive_overlap": int((convincing & weak).sum()),
        "exclusive_convincing_only": int((convincing & ~weak).sum()),
        "exclusive_neither": int((~convincing & ~weak).sum()),
        "convincing_thresh": float(convincing_thresh),
        "weak_thresh": float(weak_thresh),
    }


def percentile_normalize(image: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.5) -> np.ndarray:
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape, dtype=np.float32)
    lo, hi = np.percentile(finite, [p_lo, p_hi])
    if hi <= lo:
        return np.zeros(image.shape, dtype=np.float32)
    out = (image.astype(np.float32) - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0)


def outlines(mask: np.ndarray) -> np.ndarray:
    edge = np.zeros(mask.shape, dtype=bool)
    edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    edge[1:, :] |= mask[1:, :] != mask[:-1, :]
    return edge & ((mask > 0) | np.pad(mask[:, 1:] != mask[:, :-1], ((0, 0), (1, 0))))

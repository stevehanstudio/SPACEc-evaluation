"""Grid detection and limited correction helpers."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def detrend(img, tissue):
    work = img.astype(np.float32).copy()
    if tissue.any():
        fill = float(np.median(work[tissue]))
        work[~tissue] = fill
    smooth = ndi.gaussian_filter(work, 12)
    return work - smooth


def profile_period(profile):
    profile = profile - np.median(profile)
    if np.allclose(profile, 0):
        return None, None
    corr = np.correlate(profile, profile, mode="full")
    corr = corr[corr.size // 2 :]
    corr = corr / max(corr[0], 1e-9)
    peaks = []
    for i in range(8, min(len(corr) - 1, 400)):
        if corr[i] > corr[i - 1] and corr[i] >= corr[i + 1] and corr[i] > 0.15:
            peaks.append((corr[i], i))
    if not peaks:
        return None, None
    peaks.sort(reverse=True)
    return int(peaks[0][1]), float(peaks[0][0])


def fft_period(img):
    win = img - img.mean()
    spec = np.abs(np.fft.rfft2(win))
    spec[0, 0] = 0
    spec[:2, :2] = 0
    peak = float(spec.max())
    candidates = np.argwhere(spec >= 0.85 * peak) if peak > 0 else np.empty((0, 2), dtype=int)
    # Prefer the fundamental: among near-maximal peaks, keep the lowest non-zero frequency.
    best = None
    for ky_i, kx_i in candidates:
        freq = (ky_i / img.shape[0]) + (kx_i / max(img.shape[1], 1))
        if freq <= 0:
            continue
        if best is None or freq < best[0]:
            best = (freq, int(ky_i), int(kx_i))
    if best is None:
        ky, kx = np.unravel_index(np.argmax(spec), spec.shape)
    else:
        _, ky, kx = best
    fy = ky / img.shape[0]
    fx = kx / max(img.shape[1], 1)
    # Fold negative y frequencies from the second half of the spectrum.
    if ky > img.shape[0] / 2:
        fy = (img.shape[0] - ky) / img.shape[0]
    period_y = (1.0 / fy) if fy > 0 else None
    period_x = (1.0 / fx) if fx > 0 else None
    return {
        "peak_ky": int(ky),
        "peak_kx": int(kx),
        "period_y_px": period_y,
        "period_x_px": period_x,
        "peak_magnitude": float(spec[ky, kx]),
    }


def tile_template(img, period, phase):
    period = int(round(period))
    if period < 8:
        return None
    h, w = img.shape
    acc = np.zeros((period, period), dtype=np.float64)
    cnt = np.zeros((period, period), dtype=np.float64)
    y0 = int(phase[0]) % period
    x0 = int(phase[1]) % period
    for y in range(y0, h - period, period):
        for x in range(x0, w - period, period):
            tile = img[y : y + period, x : x + period]
            if tile.shape != (period, period):
                continue
            if np.median(tile) <= 0:
                continue
            acc += tile
            cnt += 1
    if cnt.max() < 4:
        return None
    return acc / np.maximum(cnt, 1)


def apply_additive(img, tmpl, period, phase):
    period = int(round(period))
    out = img.astype(np.float32).copy()
    field = np.zeros_like(out)
    y0 = int(phase[0]) % period
    x0 = int(phase[1]) % period
    centered = tmpl - np.median(tmpl)
    for y in range(y0 - period, out.shape[0], period):
        for x in range(x0 - period, out.shape[1], period):
            ys, ye = max(0, y), min(out.shape[0], y + period)
            xs, xe = max(0, x), min(out.shape[1], x + period)
            ty0, tx0 = ys - y, xs - x
            patch = centered[ty0 : ty0 + (ye - ys), tx0 : tx0 + (xe - xs)]
            out[ys:ye, xs:xe] -= patch
            field[ys:ye, xs:xe] = patch
    return out, field


def apply_multiplicative(img, tmpl, period, phase):
    period = int(round(period))
    out = img.astype(np.float32).copy()
    field = np.ones_like(out)
    y0 = int(phase[0]) % period
    x0 = int(phase[1]) % period
    scale = tmpl / max(np.median(tmpl), 1e-3)
    scale = np.clip(scale, 0.5, 2.0)
    for y in range(y0 - period, out.shape[0], period):
        for x in range(x0 - period, out.shape[1], period):
            ys, ye = max(0, y), min(out.shape[0], y + period)
            xs, xe = max(0, x), min(out.shape[1], x + period)
            ty0, tx0 = ys - y, xs - x
            patch = scale[ty0 : ty0 + (ye - ys), tx0 : tx0 + (xe - xs)]
            out[ys:ye, xs:xe] /= np.maximum(patch, 0.5)
            field[ys:ye, xs:xe] = patch
    return out, field


def notch_filter(img, period):
    work = img.astype(np.float32)
    spec = np.fft.rfft2(work)
    h, w = work.shape
    ky = int(round(h / period)) if period else 0
    kx = int(round(w / period)) if period else 0
    kx = min(kx, spec.shape[1] - 1)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            yy = ky + dy
            xx = kx + dx
            if 0 <= yy < spec.shape[0] and 0 <= xx < spec.shape[1]:
                spec[yy, xx] *= 0.05
            if 0 <= h - yy < spec.shape[0] and 0 <= xx < spec.shape[1]:
                spec[h - yy, xx] *= 0.05
    return np.fft.irfft2(spec, s=work.shape).astype(np.float32)


def grid_amplitude(img, period):
    """Return Fourier amplitude at the expected grid frequency, not the global peak."""
    work = np.asarray(img, dtype=np.float32)
    if not period or period <= 0:
        return None
    spec = np.abs(np.fft.rfft2(work - work.mean()))
    h, w = work.shape
    ky = int(round(h / period))
    kx = int(round(w / period))
    ky = min(max(ky, 0), spec.shape[0] - 1)
    kx = min(max(kx, 0), spec.shape[1] - 1)
    vals = [spec[ky, 0], spec[0, kx]]
    if ky > 0:
        vals.append(spec[h - ky, 0] if h - ky < spec.shape[0] else spec[ky, 0])
    return float(max(vals))

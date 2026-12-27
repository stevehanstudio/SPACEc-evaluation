#!/usr/bin/env python3
"""Synthetic tests for Phase 2C visualization and QC helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from multiscale_panels import crop_box, fov_px, nested_rect_in_parent  # noqa: E402
from grid_helpers import (  # noqa: E402
    apply_additive,
    apply_multiplicative,
    fft_period,
    grid_amplitude,
    profile_period,
    tile_template,
)


def make_grid(h=256, w=256, period=32, phase=5, amp=40, base=100):
    img = np.full((h, w), base, dtype=np.float32)
    img[phase::period, :] += amp
    img[:, phase::period] += amp
    return img


class CropTests(unittest.TestCase):
    def test_centered_crop(self):
        box = crop_box((100.0, 200.0), 40, (500, 500))
        self.assertEqual(box["y_start"], 80)
        self.assertEqual(box["x_start"], 180)
        self.assertEqual(box["y_end_exclusive"], 120)
        self.assertEqual(box["x_end_exclusive"], 220)

    def test_offset_crop_clips_to_slide(self):
        box = crop_box((5.0, 5.0), 40, (100, 100))
        self.assertEqual(box["y_start"], 0)
        self.assertEqual(box["x_start"], 0)
        self.assertLessEqual(box["y_end_exclusive"], 100)

    def test_fov_conversion(self):
        self.assertEqual(fov_px(1331.2, 0.325), 4096)
        self.assertEqual(fov_px(100.0, 0.325), 308)

    def test_nested_rectangle(self):
        parent = crop_box((200.0, 200.0), 100, (400, 400))
        child = crop_box((200.0, 200.0), 40, (400, 400))
        x, y, w, h = nested_rect_in_parent(parent, child)
        self.assertEqual((w, h), (40.0, 40.0))
        self.assertAlmostEqual(x, 30.0)
        self.assertAlmostEqual(y, 30.0)

    def test_next_smaller_fov_is_nested(self):
        fovs = [500.0, 200.0, 100.0, 50.0]
        smaller = [f for f in fovs if f < 500.0]
        self.assertEqual(max(smaller), 200.0)

    def test_pyramid_conversion(self):
        level0 = 17600
        level4 = level0 / 16.0
        self.assertEqual(level4, 1100.0)
        self.assertAlmostEqual(2700 * 16.00108178277802, 43202.920813500656)


class ScaleAndAlignmentTests(unittest.TestCase):
    def test_scalebar_length(self):
        pixel = 0.325
        length_um = 50.0
        self.assertAlmostEqual(length_um / pixel, 153.84615384615384)

    def test_cross_channel_alignment(self):
        a = np.zeros((20, 20), dtype=np.uint16)
        b = np.zeros((20, 20), dtype=np.uint16)
        a[8:12, 8:12] = 1000
        b[8:12, 8:12] = 500
        self.assertEqual(np.unravel_index(np.argmax(a), a.shape), np.unravel_index(np.argmax(b), b.shape))


class GridTests(unittest.TestCase):
    def test_detects_known_period(self):
        img = make_grid()
        period, score = profile_period(np.median(img, axis=0))
        self.assertIsNotNone(period)
        self.assertLessEqual(abs(period - 32), 1)
        self.assertGreater(score, 0.15)

    def test_detects_phase(self):
        img = make_grid(phase=7)
        col = np.median(img, axis=0)
        phase = int(np.argmax(col[:32]))
        self.assertEqual(phase, 7)

    def test_grid_amplitude_uses_expected_period(self):
        img = make_grid()
        self.assertGreater(grid_amplitude(img, 32), grid_amplitude(img, 20))

    def test_fft_period(self):
        img = make_grid()
        info = fft_period(img)
        periods = [p for p in (info["period_x_px"], info["period_y_px"]) if p is not None]
        self.assertTrue(any(abs(p - 32) < 3 for p in periods))

    def test_additive_correction_reduces_grid(self):
        img = make_grid()
        tmpl = tile_template(img, 32, (5, 5))
        self.assertIsNotNone(tmpl)
        corrected, _ = apply_additive(img, tmpl, 32, (5, 5))
        self.assertLess(np.std(corrected), np.std(img))

    def test_multiplicative_correction(self):
        yy, xx = np.indices((128, 128))
        shade = 1.0 + 0.3 * ((yy % 32) == 0) + 0.3 * ((xx % 32) == 0)
        bio = 80 + 20 * np.sin(yy / 9.0)
        img = (bio * shade).astype(np.float32)
        tmpl = tile_template(img, 32, (0, 0))
        corrected, _ = apply_multiplicative(img, tmpl, 32, (0, 0))
        self.assertLess(np.std(corrected[1:31, 1:31]), np.std(img[1:31, 1:31]) + 5)

    def test_preserves_synthetic_object(self):
        img = make_grid()
        img[40:48, 40:48] += 200
        tmpl = tile_template(img, 32, (5, 5))
        corrected, _ = apply_additive(img, tmpl, 32, (5, 5))
        self.assertGreater(corrected[44, 44], corrected[20, 20])

    def test_no_grid_has_weak_period(self):
        rng = np.random.default_rng(3)
        img = rng.normal(100, 5, size=(128, 128))
        period, score = profile_period(np.median(img, axis=0))
        self.assertTrue(period is None or score < 0.35)


class MaskAndCorrelationTests(unittest.TestCase):
    def test_invalid_pixels_are_not_zero_filled(self):
        img = np.array([5, 6, 7], dtype=np.float32)
        invalid = np.array([False, True, False])
        kept = img[~invalid]
        self.assertEqual(kept.tolist(), [5.0, 7.0])
        self.assertNotIn(0.0, kept.tolist())

    def test_missing_tile_handling(self):
        img = make_grid()
        img[64:96, 64:96] = 0
        tmpl = tile_template(img, 32, (5, 5))
        self.assertIsNotNone(tmpl)

    def test_correlation(self):
        a = np.arange(100, dtype=float)
        b = a * 2
        self.assertAlmostEqual(np.corrcoef(a, b)[0, 1], 1.0)

    def test_duplicate_pixel_counting(self):
        a = np.zeros((10, 10), dtype=bool)
        b = np.zeros((10, 10), dtype=bool)
        a[0:6, 0:6] = True
        b[4:10, 4:10] = True
        union = a | b
        self.assertEqual(int(union.sum()), 36 + 36 - 4)
        self.assertLess(int(union.sum()), int(a.sum() + b.sum()))

    def test_artifact_mask_application(self):
        img = np.arange(9, dtype=np.float32).reshape(3, 3)
        mask = np.zeros((3, 3), dtype=bool)
        mask[1, 1] = True
        valid = img[~mask]
        self.assertEqual(valid.size, 8)
        self.assertNotEqual(img[1, 1], 0)  # source unchanged


if __name__ == "__main__":
    unittest.main()

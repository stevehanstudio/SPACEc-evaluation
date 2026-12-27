#!/usr/bin/env python3
"""Automated tests for expansion, matching, and coordinate consistency."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_common import (  # noqa: E402
    expand_nuclear_mask,
    local_to_slide,
    match_objects_one_to_one,
    roi_coordinate_record,
    slide_to_physical,
)


class ExpansionTests(unittest.TestCase):
    def test_identity_preserved_and_non_overlapping(self):
        mask = np.zeros((40, 40), dtype=np.uint32)
        mask[8:14, 8:14] = 7
        mask[8:14, 22:28] = 11
        expanded, info = expand_nuclear_mask(mask, radius_px=3.0)
        self.assertTrue(info["identity_preserved"])
        self.assertTrue(np.array_equal(expanded[mask > 0], mask[mask > 0]))
        self.assertEqual(set(np.unique(expanded)) - {0}, {7, 11})
        # No pixel can carry two labels.
        self.assertEqual(expanded.dtype, np.uint32)

    def test_distance_limit(self):
        mask = np.zeros((31, 31), dtype=np.uint32)
        mask[15, 15] = 1
        expanded, _ = expand_nuclear_mask(mask, radius_px=4.0)
        ys, xs = np.nonzero(expanded == 1)
        dist = np.hypot(ys - 15, xs - 15)
        self.assertTrue(np.all(dist <= 4.0 + 1e-6))
        self.assertGreater(int((expanded == 1).sum()), 1)

    def test_nearest_label_competition(self):
        mask = np.zeros((21, 41), dtype=np.uint32)
        mask[10, 10] = 1
        mask[10, 20] = 2
        expanded, _ = expand_nuclear_mask(mask, radius_px=8.0)
        # Midpoint is closer to neither uniquely? x=15 is equidistant; EDT assigns one label.
        self.assertIn(int(expanded[10, 15]), {1, 2})
        self.assertEqual(int(expanded[10, 12]), 1)
        self.assertEqual(int(expanded[10, 18]), 2)
        self.assertEqual(int(expanded[10, 10]), 1)
        self.assertEqual(int(expanded[10, 20]), 2)


class MatchingTests(unittest.TestCase):
    def test_one_to_one_and_denominator(self):
        ref = np.zeros((20, 20), dtype=np.uint32)
        cand = np.zeros((20, 20), dtype=np.uint32)
        ref[2:8, 2:8] = 50
        ref[2:8, 12:18] = 90
        cand[2:8, 2:8] = 1
        cand[12:18, 12:18] = 2
        result = match_objects_one_to_one(ref, cand, iou_thresh=0.5)
        self.assertEqual(result["n_ref"], 2)
        self.assertEqual(result["n_cand"], 2)
        self.assertEqual(result["denominator_ref"], 2)
        self.assertEqual(result["n_matched"], 1)
        self.assertEqual(result["n_unmatched_ref"], 1)
        self.assertEqual(result["n_unmatched_cand"], 1)
        self.assertAlmostEqual(result["match_rate_ref"], 0.5)

    def test_greedy_prevents_double_assignment(self):
        ref = np.zeros((16, 16), dtype=np.uint32)
        cand = np.zeros((16, 16), dtype=np.uint32)
        ref[2:10, 2:10] = 1
        cand[2:10, 2:10] = 3
        cand[3:9, 3:9] = 4
        result = match_objects_one_to_one(ref, cand, iou_thresh=0.3)
        self.assertEqual(result["n_matched"], 1)
        self.assertEqual(result["n_unmatched_cand"], 1)
        # The inner candidate has higher IoU with the reference object.
        self.assertGreater(result["matches"][0]["iou"], 0.5)


class CoordinateTests(unittest.TestCase):
    def test_roi_corners_and_center(self):
        rec = roi_coordinate_record("demo", (21600, 58560), 4096, (64624, 73957), 0.325)
        self.assertEqual(rec["y_end_exclusive"], 25696)
        self.assertEqual(rec["x_end_exclusive"], 62656)
        self.assertEqual(rec["end_coordinates"], "exclusive")
        y, x = local_to_slide(0, 0, (21600, 58560))
        self.assertEqual((y, x), (21600.0, 58560.0))
        y, x = local_to_slide(4095, 4095, (21600, 58560))
        self.assertEqual((y, x), (25695.0, 62655.0))
        y, x = local_to_slide(2048, 2048, (21600, 58560))
        self.assertEqual((y, x), (23648.0, 60608.0))
        self.assertEqual((rec["center_y"], rec["center_x"]), (23648.0, 60608.0))
        py, px = slide_to_physical(y, x, 0.325)
        self.assertAlmostEqual(py, 23648.0 * 0.325)
        self.assertAlmostEqual(px, 60608.0 * 0.325)

    def test_exclusive_end_is_outside_roi(self):
        rec = roi_coordinate_record("demo", (10, 20), 4, (100, 100), 0.5)
        y, x = local_to_slide(4, 0, (10, 20))
        self.assertEqual(y, rec["y_end_exclusive"])
        self.assertNotEqual(y, rec["y_start"] + rec["height_px"] - 1)


if __name__ == "__main__":
    unittest.main()

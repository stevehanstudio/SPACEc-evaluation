#!/usr/bin/env python3
"""Tests for channel QC statistics and exclusive DAPI categories."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_common import exclusive_dapi_categories, histogram_stats  # noqa: E402


class HistogramTests(unittest.TestCase):
    def test_exact_uint16_stats(self):
        values = np.array([0, 0, 10, 20, 65535], dtype=np.uint16)
        hist = np.bincount(values, minlength=65536)
        stats = histogram_stats(hist)
        self.assertEqual(stats["n"], 5)
        self.assertEqual(stats["min"], 0)
        self.assertEqual(stats["max"], 65535)
        self.assertAlmostEqual(stats["zero_frac"], 0.4)
        self.assertAlmostEqual(stats["ceiling_frac"], 0.2)
        self.assertEqual(stats["median"], 10)


class ExclusiveCategoryTests(unittest.TestCase):
    def test_overlapping_inclusive_counts_are_partitioned(self):
        values = np.array([1000, 2200, 2300, 3000], dtype=float)
        result = exclusive_dapi_categories(values, convincing_thresh=2152.2, weak_thresh=2394.0)
        self.assertEqual(result["convincing_inclusive"], 3)
        self.assertEqual(result["weak_inclusive"], 3)
        self.assertEqual(result["overlap_inclusive"], 2)
        self.assertEqual(
            result["exclusive_weak"]
            + result["exclusive_overlap"]
            + result["exclusive_convincing_only"]
            + result["exclusive_neither"],
            4,
        )


if __name__ == "__main__":
    unittest.main()

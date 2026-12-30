#!/usr/bin/env python3
"""Unit tests for tools/calibrate_route_share.py."""
from __future__ import annotations

import math
import unittest

from tools import calibrate_route_share as cal


class CalibrateRouteShareTest(unittest.TestCase):
    def test_format_share_arg(self):
        self.assertEqual(cal.format_share_arg(0.1, "uniform"), "0.1")
        self.assertEqual(cal.format_share_arg(0.2, "disk-only"), "0,0.2")
        self.assertEqual(cal.format_share_arg(0.1, "paired", 2.0), "0.1,0.2")
        self.assertEqual(cal.format_share_arg(0.6, "paired", 2.0), "0.6,0.95")
        self.assertEqual(cal.format_share_arg(0.15, "paired", 1.0), "0.15")

    def test_parse_drop_pct(self):
        log = (
            "basalt deepseek41: TIER final: route-tail-share 0.1,0.2: "
            "29796 of 205451 routed entries no GPU held dropped (14.5%); 13.1% of all 228000 entries\n"
        )
        self.assertEqual(cal.parse_drop_pct(log), (205451, 14.5))
        self.assertEqual(cal.parse_drop_pct("no route line"), (None, None))

    def test_compare_score_rows(self):
        ref = {
            0: (0.2, 10, {10: math.log(0.8), 11: math.log(0.2)}),
            1: (0.5, 20, {20: math.log(0.6), 21: math.log(0.4)}),
        }
        n, kld, top1, dnll, ppl, ratio = cal.compare_score_rows(ref, ref)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(kld, 0.0, places=7)
        self.assertEqual(top1, 100.0)
        self.assertAlmostEqual(dnll, 0.0, places=7)
        self.assertAlmostEqual(ratio, 1.0, places=7)
        self.assertAlmostEqual(ppl, math.exp(0.35), places=6)

        cand = {
            0: (0.4, 10, {10: math.log(0.65), 11: math.log(0.35)}),
            1: (0.9, 21, {21: math.log(0.55), 20: math.log(0.45)}),
        }
        n2, kld2, top1_2, dnll2, _, ratio2 = cal.compare_score_rows(ref, cand)
        self.assertEqual(n2, 2)
        self.assertGreater(kld2, 0.01)
        self.assertEqual(top1_2, 50.0)
        self.assertGreater(dnll2, 0.1)
        self.assertGreater(ratio2, 1.0)

    def test_select_conservative_prefers_ground_truth_on_close_drops(self):
        pts = [
            cal.Point(0.06, "0.06,0.12", 256, 0.004, 99.2, 0.01, 1.13, 1.003, 10000, 12.0),
            cal.Point(0.09, "0.09,0.18", 256, 0.009, 98.8, 0.02, 1.14, 1.009, 10000, 12.6),
            cal.Point(0.14, "0.14,0.28", 256, 0.022, 97.5, 0.05, 1.16, 1.025, 10000, 21.0),
        ]
        # 0.09 is within 1.0 pp drop of 0.06 -> bias toward safer 0.06 closer to ground truth
        chosen = cal.select_conservative(pts, target_kld=0.01, drop_tol_pp=1.0)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.flag_arg, "0.06,0.12")
        # With tighter drop_tol_pp=0.2, picks highest passing (0.09), never exceeding target_kld
        chosen2 = cal.select_conservative(pts, target_kld=0.01, drop_tol_pp=0.2)
        self.assertIsNotNone(chosen2)
        self.assertEqual(chosen2.flag_arg, "0.09,0.18")
        # When none pass target_kld, returns None
        self.assertIsNone(cal.select_conservative(pts, target_kld=0.001))


if __name__ == "__main__":
    unittest.main()

"""Regression tests for the dashboard's independent SVG diagnostics."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from roundtrip_bench import evaluate_roundtrip as ev
from roundtrip_diagnostics import _visible_ink, geometry_cost, measure
from run_roundtrip_bench import _save_json


class DiagnosticsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dst = Path(folder.name)

    def test_numpy_ink_edge_counts_survive_report_export(self):
        target = self.dst / "summary.json"
        _save_json(target, {"track_b": [{"planar": {"ink_edges": np.int64(93)}}]})
        count = json.loads(target.read_text(encoding="utf-8"))["track_b"][0]["planar"]["ink_edges"]
        self.assertIs(type(count), int)
        self.assertEqual(count, 93)
        with self.assertRaises(TypeError):
            _save_json(target, {"invalid": object()})
        self.assertIn('"ink_edges": 93', target.read_text(encoding="utf-8"))

    def svg(self, name, body, size=512):
        target = self.dst / (name + ".svg")
        target.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
            f'<rect width="{size}" height="{size}" fill="#fff"/>{body}</svg>',
            encoding="utf-8",
        )
        return target

    def test_later_paint_occludes_line_and_pen_width_is_normalized(self):
        gt = self.svg("gt", '<path d="M20 128 H480" stroke="black" stroke-width="7" fill="none"/>'
                            '<rect x="100" y="100" width="200" height="70" fill="#111111"/>')
        out = self.svg("out", '<g fill="none" stroke="black" stroke-width="2">'
                              '<path d="M40 256 H200 M600 256 H960"/></g>', 1024)
        rep = ev.evaluate_pair(gt, out, track="B")
        before = json.dumps(rep)
        values = measure(gt, out, rep)
        self.assertEqual(before, json.dumps(rep))
        self.assertEqual(values["segments"], rep["parsimony"]["pred_ref_segments"])
        self.assertEqual(values["gt_segments"], rep["parsimony"]["gt_ref_segments"])
        self.assertEqual(values["open_ends"], rep["topology"]["endpoints"]["pred"])
        self.assertEqual(values["gt_open_ends"], rep["topology"]["endpoints"]["gt"])
        self.assertEqual(values["ink_segments"], 2)
        self.assertEqual(values["max_px"], 0)
        self.assertEqual(values["missing_ink_pct"], 0)
        self.assertEqual(values["extra_ink_pct"], 0)

    def test_missing_and_extra_are_directional(self):
        short = self.svg("short", '<path d="M20 50 H420" stroke="black" fill="none"/>')
        both = self.svg("both", '<path d="M20 50 H420 M20 150 H420" stroke="black" fill="none"/>')
        for gt, out, missing, extra in ((both, short, 50, 0), (short, both, 0, 50)):
            values = measure(gt, out, ev.evaluate_pair(gt, out))
            self.assertEqual(values["missing_ink_pct"], missing)
            self.assertEqual(values["extra_ink_pct"], extra)
            self.assertEqual(values["max_px"], 100)
            self.assertEqual(values["p95_px"], 100)
            self.assertIn("P95", str(values["issues"]))
            self.assertIn("漏笔" if missing else "多笔", str(values["issues"]))

    def test_reused_open_outline_must_have_a_shared_closing_side(self):
        body = ('<g id="fills"><use fill="#FAE3BD" stroke="none" xlink:href="#outline"/></g>'
                '<g id="ink" stroke="black" stroke-width="3" stroke-linecap="round" fill="none">'
                '<path id="outline" d="M100 100 H320 L100 320"/>{}</g>')
        gt = self.svg("gt", body.format('<line x1="100" y1="100" x2="100" y2="320"/>'))
        out = self.svg("out", body.format(""))
        good = measure(gt, gt, ev.evaluate_pair(gt, gt))
        self.assertEqual((good["closed_fills"], good["fills"]), (1, 1))
        self.assertEqual(good["ink_segments"], 3)
        self.assertFalse(good["issues"])
        bad = measure(gt, out, ev.evaluate_pair(gt, out))
        self.assertEqual((bad["closed_fills"], bad["fills"]), (0, 1))
        self.assertIn("未闭合", str(bad["issues"]))
        self.assertIn("闭环", str(bad["issues"]))

    def test_cost_counts_actual_closures_and_expanded_instances(self):
        shapes = ('<rect width="55" height="80" rx="4"/>'
                  '<circle cx="230" cy="90" r="8"/>'
                  '<ellipse cx="100" cy="110" rx="5" ry="9"/>'
                  '<path d="M55 44 H85 V70 Z M110 110 H130 V120"/>')
        self.assertEqual(geometry_cost(self.svg("cost", shapes).read_bytes()), (18, 18))
        # A stroke reused as a fill has two explicit sides and one implicit
        # closure. Neither the canvas nor an already closed subpath adds cost.
        body = ('<g fill="none" stroke="black"><path id="a" d="M10 90 H40 V120"/>'
                '<path d="M40 120 L10 90"/></g><use xlink:href="#a" fill="#abcdef"/>')
        self.assertEqual(geometry_cost(self.svg("use", body).read_bytes()), (3, 6))

    def test_empty_ink_has_no_finite_nearest_point(self):
        gt = self.svg("gt", '<circle cx="180" cy="180" r="90" fill="none" stroke="black"/>')
        out = self.svg("out", '<path fill="red" d="M50 50 H300 V300 Z M75 75 H90 V100"/>')
        values = measure(gt, out, ev.evaluate_pair(gt, out))
        self.assertEqual(values["missing_ink_pct"], 100)
        self.assertEqual(values["closed_fills"], 0)
        self.assertEqual(values["fills"], 1)
        self.assertIsNone(values["p95_px"])
        self.assertIsNone(values["max_px"])
        json.dumps(values, allow_nan=False)

    def test_t_junction_chord_may_be_part_of_a_longer_stroke(self):
        # A real exported T junction. Its rounded interior vertex is
        # 0.000696 SVG units off the through edge after decimal formatting.
        body = ('<g id="fills"><use fill="#FAE3BD" stroke="none" xlink:href="#outline"/></g>'
                '<g id="ink" stroke="black" fill="none">'
                '<path id="outline" d="M354.929 238.005 L396.485 238.326 '
                'L397.637 269.692 L354.723 269.999"/>'
                '<path d="{}"/></g>')
        for stroke, expected in (
            ("M354.929 238.005 L354.653 281.016", 1),
            ("M354.653 281.016 L354.929 238.005", 1),
            ("M354.929 238.005 L354.723 269.998", 0),  # stops short
            ("M354.929 238.005 L354.657 281.016", 0),  # exceeds rounding bound
            ("M354.929 238.005 L354.855 250 M354.8 260 L354.723 269.999", 0),
            ("M354.929 238.005 Q371 245 354.723 269.999", 0),
        ):
            with self.subTest(stroke=stroke):
                out = self.svg("merged", body.format(stroke))
                _, _, closed, fills = _visible_ink(out, count=True)
                self.assertEqual((closed, fills), (expected, 1))


if __name__ == "__main__":
    unittest.main()

"""Visibility, closure and export invariants of the optional scaled layer fit."""
import unittest
import xml.etree.ElementTree as ET

import cairosvg
import cv2
import numpy as np

import paint_regions as paint
from planar_layer_fit import Shape
from planar_layer_guard import _folds, _match_ids, _properties, untwist
from planar_layers import _format, _segments
from planar_svg import clear_paint, prepare


def polygon(key, points):
    p = np.asarray(points, float)
    return Shape(key, (255, 194, 42), 2., None,
                 [np.array([a, b]) for a, b in zip(p, np.roll(p, -1, axis=0))])


def compose(*layers):
    return _format(layers, (255, 255, 255), "#ffffff", (512, 512))


class LayerTests(unittest.TestCase):
    def test_small_crossing_is_removed_without_changing_curve_order_or_ids(self):
        shape = polygon(7, [(20, 100), (103, 100), (100, 98), (100, 160), (20, 160)])
        self.assertTrue(_folds(shape, 1.))
        repaired, cuts, pending = untwist(shape, 1.)
        self.assertEqual((cuts, pending), (1, 0))
        self.assertEqual((repaired.key, repaired.arcs), (7, 4))
        self.assertFalse(_folds(repaired, 1.))
        self.assertEqual(_properties(compose(repaired)), (4, 1))
        points = [c[0].tolist() for c in repaired.curves]
        self.assertIn([100., 100.], points)
        ids, _ = paint.visible_ids(compose(repaired))
        self.assertEqual(ids[240, 120], 7)

    def test_loop_inside_one_cubic_is_excised_but_visible_legs_remain(self):
        shape = polygon(2, [(100, 100), (105, 100), (105, 130), (100, 130)])
        shape.curves[0] = np.array([[100, 100], [110, 82], [94, 82], [105, 100]], float)
        repaired, cuts, pending = untwist(shape, 1.)
        self.assertEqual((cuts, pending), (1, 0))
        self.assertEqual(sum(len(c) == 4 for c in repaired.curves), 2)
        for a, b in zip(repaired.curves, repaired.curves[1:]+repaired.curves[:1]):
            np.testing.assert_array_equal(a[-1], b[0])
        self.assertFalse(_folds(repaired, 1.))

    def test_same_colour_does_not_justify_hiding_or_moving_a_target(self):
        large = polygon(1, [(70, 50), (350, 50), (350, 410), (70, 410)])
        tiny = polygon(2, [(119, 150), (129, 150), (129, 156), (119, 156)])
        original = compose(large, tiny)
        self.assertEqual(_match_ids(original, original), "")
        self.assertIn("coverage", _match_ids(original, compose(tiny, large)))
        self.assertEqual(_match_ids(original, compose(large)), "region set")

    def test_white_line_art_occludes_the_lower_pen_and_preserves_the_upper_pen(self):
        left = polygon(1, [(70, 50), (230, 50), (230, 410), (70, 410)])
        right = polygon(2, [(150, 200), (380, 200), (380, 321), (150, 321)])
        root = ET.fromstring(compose(left, right))
        self.assertTrue(clear_paint(root))
        png = cairosvg.svg2png(bytestring=ET.tostring(root))
        gray = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(gray[240, 229], 255)
        self.assertEqual(gray[168, 229], 0)
        self.assertEqual(gray[240, 149], 0)

    def test_serialized_details_include_the_real_closing_edge(self):
        self.assertEqual(len(list(_segments("M 1 1 L 9 1 L 7 7 Z"))), 3)
        with self.assertRaises(ValueError):
            list(_segments("L 1 2 L 9 9"))

    def test_visible_underpaint_keeps_the_separate_hit_geometry_unchanged(self):
        art = ('<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512">'
               '<rect width="512" height="512" fill="white"/>'
               '<g stroke="black" stroke-width="3" stroke-linejoin="round" stroke-linecap="round">'
               '<rect x="45" y="60" width="420" height="350" fill="#9ceaf0"/>'
               '<ellipse cx="206" cy="250" rx="150" ry="105" fill="#ee6655"/>'
               '<circle cx="341" cy="242" r="98" fill="#ffe987"/>'
               '<path d="M90 380 Q250 209 420 374 Z" fill="#72bb76"/>'
               '<ellipse cx="220" cy="170" rx="156" ry="30" fill="#6faaff"/>'
               '</g></svg>').encode()
        raw = cairosvg.svg2png(bytestring=art)
        rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        d = prepare(rgb)
        fixed = d.export(stroke_mode="fixed", stroke_width=1.6)
        svg, stats = d.export()
        summary = stats["layered"]
        self.assertFalse(summary["fallback"])
        self.assertLess(summary["stored_after"], summary["stored_before"])
        self.assertEqual(summary["stored_after"], _properties(svg)[0])
        self.assertEqual(summary["pending"], 0)
        self.assertEqual(stats["num_regions"], 5)
        review = paint.compare(paint.reference_ids(art), *paint.visible_ids(svg))
        for k in ("missing", "split", "spill", "islands", "buried"):
            self.assertEqual(review[k], 0, k)
        self.assertEqual(fixed, d.export(stroke_mode="fixed", stroke_width=1.6))
        self.assertNotIn("layered", d.export(stroke_color="#381422")[1])
        self.assertNotIn("layered", d.export(stroke_width=2.8)[1])


if __name__ == "__main__":
    unittest.main()

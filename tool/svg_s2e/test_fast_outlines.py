"""The verifier must see the same contour vertices in exactly the same order."""
import unittest
import xml.etree.ElementTree as ET

import numpy as np

if __package__:
    from .fast_outlines import outlines
    from .fast_raster import FastDrawing
    from .paint_level import _outlines
else:
    from fast_outlines import outlines
    from fast_raster import FastDrawing
    from paint_level import _outlines


class OutlineTest(unittest.TestCase):
    def assert_contours(self, fills, drawing=None):
        expected = [_outlines(el) for el in fills]
        actual = outlines(fills, drawing)
        self.assertEqual(len(expected), len(actual))
        for rings, result in zip(expected, actual):
            self.assertEqual(len(rings), len(result))
            for points, contour in zip(rings, result):
                self.assertTrue(contour.flags.c_contiguous)
                np.testing.assert_array_equal(points, contour, strict=True)

    def test_arcs_holes_and_empty_rings(self):
        nodes = [
            ET.Element("path", d="M 3 4 Z"),
            ET.Element("path", d="M 1 2 L 17 8 L 32 4 Z"),
            ET.Element("path", d="M 0 4 A 17 9 38 1 1 18 32 C 14 12 1 4 0 4 Z "
                                 "M 4 8 A 0 2 0 0 1 6 10 L 3 15 Z"),
            ET.Element("path", d="M 7 2 A 3 4 45 0 1 7 2 Z"),
        ]
        self.assert_contours(nodes)
        self.assert_contours(nodes[:2])
        self.assert_contours([])

    def test_different_subdivision_depths_and_thresholds(self):
        # The scalar implementation uses <= 3 * .01, including ties.
        nodes = [
            ET.Element("path", d=f"M 0 0 C {x} {y} 0 0 0 0 Z")
            for x, y in [(.01, 0), (.006, .008), (.009999999999999998, 0),
                         (.010000000000000002, 0), (800.11, 412.05)]
        ]
        self.assert_contours(nodes)

    def test_cached_source_and_newly_spliced_paths(self):
        raw = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="16">'
            '<g id="fills"><rect width="32" height="16" fill="#ffffff"/>'
            '<path data-region-idx="1" d="M 0 0 L 8 0 L 8 8 C 5 2 3 6 0 0 Z"/>'
            '<path data-region-idx="2" d="M 8 0 L 16 0 L 16 8 L 8 8 Z"/>'
            '<path data-region-idx="3" d="M 17 4 C 27 0 32 3 30 6 L 19 9 Z"/>'
            '</g></svg>'
        )
        drawing = FastDrawing(raw)
        self.assert_contours(list(drawing.nodes.values()), drawing)
        merged = drawing.export({1: {1, 2}, 3: {3}}, {1: "#334455", 3: "#445566"})
        nodes = ET.fromstring(merged).find("./*[@id='fills']")[1:]
        self.assert_contours(nodes, drawing)
        drawing.raster_ids(merged, 32)
        self.assert_contours(nodes, drawing)

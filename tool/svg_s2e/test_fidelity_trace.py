"""Regression checks on the original fixed raster fixtures, without ink extraction."""
from pathlib import Path
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from . import fidelity_game, fidelity_trace as trace, flat_game, flat_native, measure_fidelity
from .paint_topology import rings


class TestSmoothBoundaries(unittest.TestCase):
    def test_cubic_signed_area_is_not_control_polygon_area(self):
        # The arch encloses 3/5 of the unit square. Its chord lies on y=0.
        planar, _, _ = flat_native.engine()
        a, b, c, d = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
        curve = planar.Segment(a, b, (c, d))
        self.assertAlmostEqual(trace._area(curve), -.6)
        self.assertAlmostEqual(trace._area(curve.reverse()), .6)
        self.assertEqual(trace._area(planar.Segment(a, b)), 0.)

    def test_contact_on_long_diagonal_does_not_expand_to_pixel_corners(self):
        planar, _, _ = flat_native.engine()
        # Horizontal and vertical pixel walks for a shallow sloping boundary.
        points = [(0., 0.)]
        for x in range(1, 121):
            points.append((x, points[-1][1]))
            if x % 4 == 2:
                points.append((x, points[-1][1]+1))
        edge = SimpleNamespace(points=np.array(points), left=1, right=2,
                               closed=False, anchored=True)
        for stage in range(len(trace._REFITS)):
            fit = trace._guarded(planar, edge, stage, [np.array([58., 14.5])])
            np.testing.assert_array_equal(fit[0].start, points[0])
            np.testing.assert_array_equal(fit[-1].end, points[-1])
            self.assertLess(len(fit), 10)
            for first, second in zip(fit, fit[1:]):
                np.testing.assert_array_equal(first.end, second.start)

    def test_production_paths_on_slanted_and_curved_benchmarks(self):
        root = Path(__file__).with_name("roundtrip_bench")
        for fixture, limit in (
            ("track_a/png_512/a01_lines_w3p0.png", 550),
            ("track_b/png_1024/b10_shared_s.png", 200),
            ("track_b/png_1024/b11_tilted_rings.png", 320),
        ):
            with self.subTest(fixture=fixture):
                png = root / fixture
                level = fidelity_game.build_level(png)
                meta = level["meta"]
                self.assertLess(meta["sharedSegments"], limit)
                self.assertEqual(meta["crossings"], 0)
                self.assertEqual(meta["excludedRegionIds"], [])
                svg = level["svg"]
                metrics = measure_fidelity.measure(flat_game.read_redraw(png), svg)
                self.assertGreater(min(metrics["edgeRecall"], metrics["edgePrecision"]), 98.)
                for node in ET.fromstring(svg).findall(".//*[@data-region-idx]"):
                    for ring in rings(node.get("d")):
                        self.assertEqual(ring[0].a, ring[-1].b)
                        # A per-corner fillet has a 0.5 px step in both axes.
                        # Detect repeated chains even when straight runs separate them.
                        count = 0
                        for s in ring:
                            dx, dy = (abs(x-y) for x, y in zip(s.a, s.b))
                            if len(s.params) == 4 and dx == dy == .5:
                                count += 1
                            elif s.params or min(dx, dy) or max(dx, dy) > 8:
                                count = 0
                            self.assertLess(count, 8)

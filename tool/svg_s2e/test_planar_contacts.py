"""Geometric and rendered regressions for grazing contacts and disk occlusion."""
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import cairosvg
import cv2
import numpy as np

from planar_contacts import _arrival, _intersection, _supported
from roundtrip_svg_engine import vectorize_track_b


class ContactTest(unittest.TestCase):
    def test_recover_hidden_intersection_after_rotation_and_scaling(self):
        center = np.array([0., 80.])
        expected = np.array([np.sqrt(80.**2-76.**2), 4.])
        for angle, scale in ((0., 1.), (.78, 1.), (2.35, 2.)):
            xs = np.arange(30., 123., 1./scale)
            points = np.column_stack([xs, np.full(len(xs), 4.)])
            points[0, 1] = 80.-np.sqrt(80.**2-30.**2)
            c, s = np.cos(angle), np.sin(angle)
            matrix = scale*np.array([[c, s], [-s, c]])
            hit = _arrival(points@matrix, center@matrix, 80.*scale, scale)
            np.testing.assert_allclose(hit, expected@matrix, atol=.001)

    def test_tangency_and_corner_do_not_certify_an_intersection(self):
        center = np.array([0., 80.])
        line = np.column_stack([np.arange(4., 88.), np.zeros(84)])
        self.assertIsNone(_arrival(line, center, 80., 1.))
        line[:, 1] = 4.
        line[17:, 1] += np.arange(67)
        self.assertIsNone(_arrival(line, center, 80., 1.))

    def test_an_open_channel_cannot_be_crossed(self):
        gray = np.zeros((48, 64), np.uint8)
        a, b, c = (np.array([x, 18.5]) for x in (32., 44., 12.))
        self.assertTrue(_supported(gray, a, b, c, 20., 1.))
        gray[:, 39] = 230
        self.assertFalse(_supported(gray, a, b, c, 20., 1.))

    def test_pick_the_near_arc_and_reject_tangent_disks(self):
        c, d = np.array([0., 0.]), np.array([6., 0.])
        anchor = np.array([3., -3.5])
        np.testing.assert_allclose(_intersection(c, 5., d, 5., anchor), [3., -4.])
        self.assertIsNone(_intersection(c, 3., d, 3., anchor))

    def test_pupil_cap_cannot_bite_into_glints(self):
        path = Path(__file__).parent / "roundtrip_bench/track_b/png_512/b04_eye_nested.png"
        svg, _ = vectorize_track_b(path)
        root = ET.fromstring(svg)
        for x, y, r in ((232, 238, 11), (278, 284, 6)):
            root.set("viewBox", f"{x-r} {y-r} {2*r} {2*r}")
            raw = cairosvg.svg2png(bytestring=ET.tostring(root),
                                   output_width=32*r, output_height=32*r)
            rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            rows, cols = np.nonzero(rgb.min(axis=2) < 128)
            distances = np.hypot(rows+.5-r*16, cols+.5-r*16)/16
            self.assertAlmostEqual(float(distances.min()), r-.75, delta=.10)


if __name__ == "__main__":
    unittest.main()

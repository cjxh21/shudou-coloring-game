"""Regression tests for open strokes in a flat drawing."""
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch
import xml.etree.ElementTree as ET

import cairosvg
import cv2
import numpy as np

import planar_open_ink as oi
import planar_svg as ps
from roundtrip_svg_engine import vectorize_track_b


class ContactTests(TestCase):
    def setUp(self):
        self.points = np.c_[np.arange(15.5, 28.5), np.full(13, 16.5)]
        self.wall = np.c_[np.full(24, 8.5), np.arange(4.5, 28.5)]
        self.cover = np.ones((32, 32), np.float32)

    def contact(self):
        return oi._contact(self.points, self.wall, self.cover, 1., 3., straight=True)

    def test_join_observed_stroke_to_existing_wall(self):
        np.testing.assert_allclose(self.contact(), [8.5, 16.5])

    def test_do_not_jump_a_clear_gap(self):
        self.cover[:, 11:13] = 0.
        self.assertIsNone(self.contact())

    def test_do_not_close_a_faint_one_pixel_gap(self):
        # Even a thresholded ink mask would mark this sample as opaque.
        gray = np.zeros((32, 32), np.uint8)
        gray[:, 12] = 88
        colors = [np.zeros(3), np.full(3, 200)]
        self.cover = oi._owner_coverage(gray, np.ones_like(gray), colors)
        self.assertGreater(float(self.cover[0, 12]), .5)
        self.assertIsNone(self.contact())

    def test_no_sideways_attachment(self):
        self.wall[:, 0] = np.arange(4.5, 28.5)
        self.wall[:, 1] = 13.
        self.assertIsNone(self.contact())

    def test_both_flanks_of_the_pen_must_support_an_air_gap(self):
        p = np.array([[15.5, 20.5], [14.5, 20.5], [13.5, 20.5]])
        t = np.array([20.5, 20.5])
        coverage = np.ones((48, 48), np.float32)

        def cap():
            return oi._air_gap(p, t, t[None], coverage, 1., 4., 4.)

        self.assertIsNone(cap())
        coverage[20, 18] = .66
        self.assertIsNone(cap())
        coverage[:, 18] = .73
        self.assertGreater(np.linalg.norm(t-cap()), 4.)
        coverage[:, :19] = .73
        self.assertIsNone(cap())

    def test_two_short_remnants_need_unbroken_ink(self):
        first = np.array([[10., 14.], [12., 14.], [14., 14.]])
        last = np.array([[28., 14.], [26., 14.], [24., 14.]])
        fragments = [(first, 3.), (last, 3.)]
        self.assertEqual(len(oi._join_halves([], self.cover, 1., fragments)), 1)
        self.assertFalse(oi._join_halves([], self.cover, 1., fragments[:1]))
        self.cover[:, 19:21] = 0.
        self.assertFalse(oi._join_halves([], self.cover, 1., fragments))

    def test_a_sharp_tip_is_not_a_pen_lift(self):
        pts = np.array([[9.5, 12.5], [10.5, 12.5], [11.5, 12.5], [12.5, 12.5]])
        wall = np.array([[8.5, 12.25], [8.5, 12.75], [10.5, 12.5]])
        gap = np.array([.25, 0., 1., 2.])

        def tip():
            return oi._tip_extension(pts, wall, gap, self.cover, 1., 3.)

        np.testing.assert_allclose(tip(), pts[[1, 3]])
        self.cover[11:12, 12] = 0.
        self.assertIsNone(tip())
        self.cover[:] = 1.
        wall = np.vstack((wall, [8.5, 16.5]))
        self.assertIsNone(tip())

    def test_diagonal_survives_thinning(self):
        for angle in (0, 1):
            raw = np.zeros((32, 32), np.uint8)
            cv2.line(raw, (6, 6), (24, 24), 1, 3)
            thin = oi._thin(raw if angle == 0 else raw[::-1])
            self.assertGreaterEqual(int(thin.sum()), 16)
            self.assertEqual(cv2.connectedComponents(np.uint8(thin), connectivity=8)[0], 2)


# Test landmarks are confined to verification. Check the rendered ink alone.
CONTACTS = {
    23: [((209, 237), (255, 265)), ((325, 164), (389, 248))],
    29: [((304, 280), (317, 271)), ((332, 282), (317, 271))],
    34: [((278, 438), (274, 458))],
    41: [((314, 343), (294, 361))],
}


def connected(line, start, end):
    x, y = np.minimum(start, end) - 7
    x1, y1 = np.maximum(start, end) + 7
    crop = np.uint8(line[y:y1, x:x1] < 128)
    labels = cv2.connectedComponents(crop, connectivity=8)[1]
    yy, xx = np.indices(labels.shape)

    def touched(p):
        nearby = (xx+x+.5-p[0])**2 + (yy+y+.5-p[1])**2 < 4.
        return set(np.unique(labels[nearby])) - {0}

    return bool(touched(start) & touched(end))


def lineart(svg):
    root = ET.fromstring(svg)
    ps.clear_paint(root)
    raw = cairosvg.svg2png(bytestring=ET.tostring(root), background_color="#fff")
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)


class StrokeIntegrationTests(TestCase):
    def test_branch_contacts_and_separate_eyebrows(self):
        directory = Path(__file__).parent / "roundtrip_bench" / "track_b" / "png_512"
        for number, landmarks in CONTACTS.items():
            with self.subTest(number=number):
                source = next(directory.glob(f"b{number:02d}_*.png"))
                svg, _ = vectorize_track_b(source)
                line = lineart(svg)
                for start, end in landmarks:
                    self.assertTrue(connected(line, start, end), (number, start))
                if number == 41:
                    brows = np.uint8(line[128:149, 196:298] < 128)
                    self.assertEqual(cv2.connectedComponents(brows, connectivity=8)[0]-1, 2)

    def test_h3_ignores_flat_stroke_fitter(self):
        image = np.full((96, 96, 3), 240, np.uint8)
        cv2.circle(image, (48, 48), 31, (0, 0, 0), 3)
        with patch.object(ps, 'flat_details', side_effect=AssertionError('flat called')):
            svg, _ = ps.vectorize(image, profile="h3")
        self.assertIn('id="ink"', svg)


if __name__ == "__main__":
    main()

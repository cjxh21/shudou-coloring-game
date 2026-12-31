"""Narrow strips must still be real, separate paint targets after vectorization."""
from pathlib import Path
import unittest

import cv2
import numpy as np

import paint_regions as paint
from planar_passages import _closest, _corridor, recover_diagonals
from planar_pigment import seed_filaments
from planar_svg import prepare


BENCH = Path(__file__).with_name("roundtrip_bench")/"track_b"


def prepare_case(number, variant):
    path = next((BENCH/variant).glob(f"b{number:02}_*.png"))
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return prepare(rgb), (BENCH/"svg"/(path.stem+".svg")).read_bytes()


class PassageTests(unittest.TestCase):
    copper = np.array([216, 141, 62])

    def corridor(self):
        labels = np.full((30, 44), 3, np.int32)
        labels[7:23, :17] = 1
        labels[7:23, 27:] = 2
        colors = [None, self.copper, self.copper, np.array([40, 123, 221])]
        rgb = np.zeros(labels.shape+(3,), np.uint8)
        rgb[labels != 3] = self.copper
        rgb[13:15, 17:27] = self.copper*.33
        return rgb, labels, colors

    def test_dim_slope_needs_four_connected_light_and_matching_color(self):
        for cut in ("none", "black", "different", "diagonal"):
            rgb, labels, colors = self.corridor()
            if cut == "black":
                rgb[:, 22] = 0
            if cut == "different":
                rgb[13:15, 22] = colors[3]*.4
            if cut == "diagonal":
                rgb[13, 21] = 0
                rgb[14, 22] = 0
            out, palette, joined = recover_diagonals(rgb, labels, colors, 1.)
            if cut == "none":
                self.assertEqual(joined, {1})
                self.assertEqual(len(palette), len(colors)-1)
                self.assertTrue((out[14, :] == 1).all())
            else:
                self.assertFalse(joined, cut)
                np.testing.assert_array_equal(out, labels)

    def test_weak_boundary_pixel_is_not_a_second_core(self):
        palette = np.asarray([[0., 0., 0.], self.copper, self.copper], np.float32)
        labels = np.ones((12, 18), np.int32)
        labels[:, 9:] = 2
        rgb = np.zeros((12, 18, 3), np.uint8)
        rgb[:, :8] = rgb[:, 12:] = self.copper
        rgb[6, 8:10] = self.copper*.56
        self.assertIsNone(_corridor(rgb, labels, palette, 1, 2, 1.))
        rgb[6, 10:12] = self.copper*.35
        self.assertIsNotNone(_corridor(rgb, labels, palette, 1, 2, 1.))
        rgb[:, 8:12] = self.copper*.35
        self.assertIsNone(_corridor(rgb, labels, palette, 1, 2, 1.))

    def test_dust_and_neutral_ringing_do_not_create_colorable_strips(self):
        for mode in ("stripe", "dust", "gray", "unrelated", "occupied"):
            rgb = np.zeros((32, 32, 3), np.uint8)
            colors = [None, self.copper]
            seeds = np.zeros(rgb.shape[:2], np.int32)
            ink = np.ones_like(seeds, bool)
            x = np.arange(8, 22)
            y = 9+(x-8)//4
            rgb[y, x] = self.copper*.54
            if mode == "dust":
                rgb[:, 12:] = 0
            if mode == "gray":
                rgb[y, x] = 88
            if mode == "unrelated":
                rgb[y, x] = [120, 20, 85]
            if mode == "occupied":
                seeds[9, 9] = 1
            hits = seed_filaments(rgb, seeds, colors, ink, 1.)
            self.assertEqual(len(hits), int(mode == "stripe"), mode)
            if hits:
                np.testing.assert_array_equal(colors[-1], self.copper)
                self.assertTrue((seeds[y, x] == 2).all())
                self.assertFalse(ink[y, x].any())

    def test_nearest_parameters_refer_to_the_original_side(self):
        p = np.array([[0., 1.], [10., 1.]])
        q = np.array([[6., 3.], [6., 8.]])
        for a, b, ts in ((p, q, [.6, 0]), (q, p, [0, .6])):
            distance, (u, t), (v, s) = _closest(a, b)
            self.assertAlmostEqual(distance, 2.)
            np.testing.assert_allclose([t, s], ts)
            np.testing.assert_allclose(u, (1-t)*a[0]+t*a[1])
            np.testing.assert_allclose(v, (1-s)*b[0]+s*b[1])

    def test_jpeg_bridge_does_not_leave_a_hidden_one_pixel_ring(self):
        for number in (7, 8):
            drawing, gt = prepare_case(number, "png_512_noisy")
            self.assertGreater(drawing.stats["reconnected_faces"], 0)
            self.assertEqual(drawing.stats["crossings"], 0)
            ref = paint._reference_ids(gt, 8)
            for options in ({}, dict(stroke_mode="fixed", stroke_width=1.6)):
                svg, stats = drawing.export(**options)
                q = paint.compare(ref, *paint.visible_ids(svg, scale=8), scale=8)
                self.assertEqual(q["visible"], stats["num_regions"])
                for key in ("missing", "split", "spill", "buried", "islands"):
                    self.assertEqual(q[key], 0, (number, options, key))

    def test_isolated_pigment_can_be_visible_without_any_opaque_seed(self):
        drawing, gt = prepare_case(35, "png_512")
        self.assertEqual(drawing.stats["pigment_filaments"], 1)
        svg, _ = drawing.export()
        ref = paint._reference_ids(gt, 8)
        ids, colors = paint.visible_ids(svg, scale=8)
        q = paint.compare(ref, ids, colors, scale=8)
        self.assertEqual((q["missing"], q["spill"], q["buried"]), (0, 0, 0))
        key = ref[2002, 1078]
        self.assertNotEqual(key, 0)
        paint_here = ids[ref == key]
        visible = np.unique(paint_here[paint_here > 0])
        self.assertEqual(len(visible), 1)
        self.assertEqual(colors[visible[0]].upper(), "#9C5844")


if __name__ == "__main__":
    unittest.main()

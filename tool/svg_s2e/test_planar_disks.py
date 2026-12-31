"""Infer nested circular ink from color evidence, preserving both walks."""
import unittest
import xml.etree.ElementTree as ET

import cairosvg
import cv2
import numpy as np

import paint_regions
from planar_disks import insert_circles, nested_circles
from planar_graph import trace
from planar_svg import _partition, vectorize


def bitmap(body, scale=1):
    drawing = ('<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" '
               'viewBox="0 0 512 512"><rect width="512" height="512" fill="white"/>'
               '<g stroke="black" stroke-width="3" stroke-linejoin="round">'
               '<rect x="30" y="40" width="420" height="400" fill="#ffe7ab"/>'
               '<circle cx="210" cy="199" r="19" fill="#ffffff"/>'
               + body + '</g></svg>')
    raw = cairosvg.svg2png(bytestring=drawing.encode(), output_width=512*scale)
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def disks(rgb, scale=1):
    labels, colors, _, _ = _partition(rgb, scale, 6*scale**2, 5.5, False)
    return nested_circles(rgb, labels, colors, scale)


class DiskTests(unittest.TestCase):
    detail = ('<circle cx="217" cy="201" r="10" fill="#24395c"/>'
              '<circle cx="220" cy="197" r="4" stroke-width="1.5" fill="white"/>')

    def test_touching_strokes_keep_separate_circular_boundaries(self):
        for scale in (1, 2):
            rgb = bitmap(self.detail, scale)
            labels, fitted = disks(rgb, scale)
            self.assertEqual(len(fitted), 3)
            graph = trace(labels)
            insert_circles(graph, fitted)
            for i, (expected, d) in enumerate(zip((4, 10, 19), fitted)):
                self.assertAlmostEqual(d.radius/scale, expected, delta=.25)
                a, b = graph.rings[-6:][2*i:2*i+2]
                self.assertEqual((a.face, b.face), (d.face, d.parent))
                self.assertEqual(a.refs, [-k for k in b.refs])
                self.assertAlmostEqual(a.area+b.area, 0.)
                self.assertEqual(len(graph.segments(a)), 2)
                self.assertTrue(all(s.arc for s in graph.segments(b)))

    def test_bare_glint_does_not_inherit_black_from_its_dark_host(self):
        body = ('<circle cx="214" cy="201" r="12" fill="#343238"/>'
                '<circle cx="210" cy="197" r="4" stroke="none" fill="white"/>')
        for scale in (1, 2):
            labels, fits = disks(bitmap(body, scale), scale)
            glint = min(fits, key=lambda d: d.radius)
            self.assertEqual(glint.pen, 0.)
            self.assertAlmostEqual(glint.radius/scale, 4., delta=.12)
            graph = trace(labels)
            insert_circles(graph, fits)
            edge = next(e for e in graph.edges if e.right == glint.face)
            self.assertFalse(edge.ink)
            np.testing.assert_allclose(glint.center/scale, [210., 197.], atol=.12)

    def test_each_color_remains_independently_paintable_with_actual_holes(self):
        rgb = bitmap(self.detail)
        for mode in ("scaled", "fixed"):
            out, stats = vectorize(rgb, stroke_mode=mode)
            ids, colors = paint_regions.visible_ids(out)
            self.assertEqual(stats["num_regions"], 4)
            core, glint, white = ids[406, 430], ids[394, 440], ids[398, 400]
            self.assertEqual(colors[core], "#24395C")
            self.assertEqual(colors[glint], "#FFFFFF")
            self.assertNotEqual(glint, white)
            self.assertEqual(colors[white], "#FFFFFF")
            if mode == "fixed":
                root = ET.fromstring(out)
                iris = root.find(f".//*[@data-region-idx='{core}']")
                self.assertEqual(iris.get("d").count("M"), 2)

    def test_triangle_and_true_occlusion_do_not_turn_into_a_nested_disk(self):
        for body in ('<path d="M203 190 L221 198 L207 211 Z" fill="#263544"/>',
                     '<circle cx="224" cy="202" r="12" fill="#345789"/>',
                     '<ellipse cx="210" cy="199" rx="6" ry="12" fill="#235599"/>'):
            with self.subTest(body=body):
                _, fits = disks(bitmap(body))
                self.assertFalse(fits)


if __name__ == "__main__":
    unittest.main()

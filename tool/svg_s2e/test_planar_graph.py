"""Regression tests for the pixel subdivision, fitting and exported SVG layers."""

import tempfile
import unittest
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cairosvg
import cv2
import numpy as np

import curve_stress
from planar_fit import fit_edge
from planar_graph import Edge, trace
from planar_svg import _sample_edge, vectorize
from roundtrip_bench import evaluate_roundtrip as ev
from roundtrip_svg_engine import vectorize_track_b
from rounded_box import fit_rounded_box


class SubdivisionTest(unittest.TestCase):
    def test_strokes_separated_by_two_bright_rows_keep_their_centers(self):
        # Both lines enter the sampling strip. Their widths and centroids
        # must be estimated independently, even next to a narrow highlight.
        gray = np.full((32, 96), 240, np.uint8)
        gray[12:14] = gray[16:18] = 0
        palette = [None, np.full(3, 240), np.full(3, 240)]
        for y in (13, 17):
            edge = Edge(1, 2, np.array([[x, y] for x in range(8, 88)], float), True)
            _sample_edge(edge, gray, palette, 1., real=True)
            self.assertTrue(edge.ink)
            self.assertAlmostEqual(edge.width, 2., places=2)
            np.testing.assert_allclose(edge.points[:, 1], y, atol=.05)

    def check_graph(self, labels):
        graph = trace(labels)
        refs = [r for ring in graph.rings for r in ring.refs]
        self.assertCountEqual(refs, [s*i for i in range(1, len(graph.edges)+1) for s in (1, -1)])
        areas = defaultdict(float)
        for ring in graph.rings:
            areas[ring.face] += ring.area
            for r, nxt in zip(ring.refs, ring.refs[1:] + ring.refs[:1]):
                e = graph.edge(r)
                self.assertIs(e, graph.edge(-r))
                self.assertEqual(e.right if r > 0 else e.left, ring.face)
                self.assertEqual(tuple(e.points[-1 if r > 0 else 0]),
                                 tuple(graph.edge(nxt).points[0 if nxt > 0 else -1]))

        # Count faces independently by 4-connectivity, including the exterior.
        faces = 1
        self.assertEqual(areas[0], -labels.size)
        for label in np.unique(labels):
            mask = (labels == label).astype(np.uint8)
            self.assertEqual(areas[label], mask.sum())
            faces += cv2.connectedComponents(mask, connectivity=4)[0] - 1

        # Euler's formula also applies to disconnected contours. Count one
        # vertex on isolated loops, which have no degree-three junctions.
        adj = defaultdict(set)
        for edge in graph.edges:
            a, b = map(tuple, edge.points[[0, -1]])
            adj[a].add(b)
            adj[b].add(a)
        vertices = len(adj)
        components = 0
        while adj:
            components += 1
            stack = [next(iter(adj))]
            while stack:
                stack.extend(adj.pop(stack.pop(), ()))
        self.assertEqual(vertices - len(graph.edges) + faces, 1 + components)
        return graph

    def test_nested_holes_have_opposite_winding(self):
        labels = np.ones((9, 9), np.int32)
        labels[1:-1, 1:-1] = 2
        labels[3:-3, 3:-3] = 3
        graph = self.check_graph(labels)
        self.assertCountEqual([(r.face, r.area) for r in graph.rings],
                              [(0, -81), (1, 81), (1, -49), (2, 49), (2, -9), (3, 9)])

    def test_checkerboard_corner_does_not_merge_diagonal_faces(self):
        graph = self.check_graph(np.array([[1, 2], [2, 1]]))
        self.assertCountEqual([r.face for r in graph.rings if r.area == 1], [1, 1, 2, 2])
        self.assertEqual(len(graph.nodes[4]), 4)

    def test_seeded_small_partitions(self):
        rng = np.random.default_rng(20261230)
        for _ in range(80):
            shape = tuple(rng.integers(1, 10, size=2))
            labels = rng.integers(1, rng.integers(2, 7), size=shape)
            with self.subTest(labels=labels.tolist()):
                self.check_graph(labels)


class PrimitiveTest(unittest.TestCase):
    def test_rounded_frame_requires_all_four_tangent_arcs(self):
        circles = []
        for i, center in enumerate(((30, 30), (250, 30), (250, 150), (30, 150))):
            t = np.linspace(np.pi + i*np.pi/2, np.pi + (i+1)*np.pi/2, 48)
            circles.append(center + 20*np.column_stack([np.cos(t), np.sin(t)]))
        points = np.vstack(circles)
        for order in (points, points[::-1]):
            parts = fit_rounded_box(order, 1, 1)
            self.assertEqual(len(parts), 8)
            self.assertEqual(sum(bool(p.arc) for p in parts), 4)
            for first, second in zip(parts, parts[1:] + parts[:1]):
                np.testing.assert_allclose(first.end, second.start)
        for corner in (np.linspace(points[0], points[47], 48), [[10, 10]]):
            self.assertIsNone(fit_rounded_box(np.vstack([corner, points[48:]]), 1, 1))

    def test_s_curve_reverses_handles(self):
        t = np.linspace(0, 1, 400)
        pts = np.column_stack([256 + 600*t*(1-t)*(1-2*t), 48 + 416*t])
        curve, = fit_edge(pts)
        self.assertEqual(len(curve.controls), 2)
        rev = curve.reverse()
        np.testing.assert_array_equal(rev.controls, curve.controls[::-1])
        np.testing.assert_array_equal([rev.start, rev.end], pts[[-1, 0]])
        self.assertEqual(rev.reverse().command(), curve.command())

    def test_arc_reverses_only_sweep_and_endpoints(self):
        t = np.linspace(0, 2*np.pi, 400)
        a, b = fit_edge(np.column_stack([130*np.cos(t), 35*np.sin(t)]), closed=True)
        np.testing.assert_array_equal(a.end, b.start)
        np.testing.assert_array_equal(b.end, a.start)
        rev = a.reverse()
        self.assertEqual(rev.arc, (*a.arc[:-1], 1-a.arc[-1]))
        np.testing.assert_array_equal([rev.start, rev.end], [a.end, a.start])
        self.assertEqual(rev.reverse().command(), a.command())


def cubics(d):
    """Exact control polygons of the engine's absolute M/L/C/A/Z paths."""
    tokens = d.split()
    for i, token in enumerate(tokens):
        if token == "C":
            coords = tokens[i-2:i] + tokens[i+1:i+7]
            yield tuple(zip(coords[::2], coords[1::2]))


class ExportTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "pred.svg"

    def convert(self, name, mode="scaled"):
        case = next(c for c in curve_stress.CASES if c.name == name)
        source = self.out.with_suffix(".png")
        source.write_bytes(cairosvg.svg2png(bytestring=case.svg().encode()))
        svg, stats = vectorize_track_b(source, stroke_mode=mode)
        self.out.write_text(svg, encoding="utf-8")
        return ET.fromstring(svg), stats

    def test_spokes_do_not_collapse_small_painted_hub(self):
        angles = np.linspace(0, np.pi, 6, endpoint=False)
        offsets = 65*np.column_stack((np.cos(angles), np.sin(angles)))
        spokes = "".join(f"M{256-x} {256-y} L{256+x} {256+y}" for x, y in offsets)
        source = self.out.with_suffix(".png")
        drawing = f"""<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512">
          <rect width="512" height="512" fill="white"/>
          <g stroke="black" stroke-width="3">
            <circle cx="256" cy="256" r="72" fill="#ffeac2"/>
            <circle cx="256" cy="256" r="65" fill="white"/>
            <path d="{spokes}" stroke-width="2" fill="none"/>
            <circle cx="256" cy="256" r="9" fill="#feda78"/>
          </g>
        </svg>"""
        source.write_bytes(cairosvg.svg2png(bytestring=drawing.encode()))
        svg, _ = vectorize_track_b(source, stroke_mode="scaled")
        self.out.write_text(svg, encoding="utf-8")
        image = ev.render_svg_rgb(self.out)
        yy, xx = np.indices(image.shape[:2]) + .5
        core = np.hypot(xx - 256, yy - 256) < 6
        self.assertTrue((image[core] == [254, 218, 120]).all())
        self.assertEqual(ev.count_closed_loops(ev.extract_ink_mask(image, "B")), 14)

    def test_fixed_region_hit_area_excludes_nested_colors(self):
        root, _ = self.convert("tilted_rings", "fixed")
        fills = root.find("./*[@id='fills']")
        # Rendering the outer region in isolation approximates a hit test.
        # Neither the smaller ellipse nor the central dot belongs to it.
        outer, inner, dot = fills.findall("./*[@data-region-idx]")
        fills.remove(inner)
        fills.remove(dot)
        root.remove(root.find("./*[@id='ink']"))
        self.out.write_bytes(ET.tostring(root))
        img = ev.render_svg_rgb(self.out)
        np.testing.assert_array_equal(img[285, 274], [255, 197, 101])
        np.testing.assert_array_equal(img[240, 281], [255, 255, 255])
        np.testing.assert_array_equal(img[256, 256], [255, 255, 255])
        self.assertEqual(outer.get("d").count("Z"), 2)

    def test_shared_s_reversed_in_two_faces_stroked_once(self):
        for mode in ("fixed", "scaled"):
            with self.subTest(mode=mode):
                root, stats = self.convert("shared_s", mode)
                self.assertEqual(stats["planar"]["shared_edges"], 1)
                ink = root.find("./*[@id='ink']")
                fills = root.find("./*[@id='fills']")
                regions = fills.findall("./*[@data-region-idx]")
                self.assertEqual(len(regions), 2)
                sides = []
                for region in regions:
                    href = region.get("{http://www.w3.org/1999/xlink}href")
                    path = ink.find(f"./*[@id='{href[1:]}']") if href else region
                    self.assertTrue(path.get("d").endswith("Z"))
                    sides.append(list(cubics(path.get("d"))))
                self.assertTrue(sides[0])
                self.assertEqual(sides[1], [c[::-1] for c in reversed(sides[0])])
                strokes = [c for p in ink for c in cubics(p.get("d"))]
                self.assertIn(strokes, sides)

                rgb = ev.render_svg_rgb(self.out)
                self.assertFalse((rgb[64:448, 64:448].min(axis=2) > 220).any())
                thin, _ = curve_stress.centerlines(self.out)
                for region, color in zip(regions, ("#FF0000", "#0000FF")):
                    region.set("fill", color)
                self.out.write_bytes(ET.tostring(root))
                painted = ev.render_svg_rgb(self.out)
                self.assertCountEqual(list(map(tuple, painted[256, [96, 416]])),
                                      [(255, 0, 0), (0, 0, 255)])
                root.remove(fills)
                self.out.write_bytes(ET.tostring(root))
                wire = ev.render_svg_rgb(self.out)
                self.assertTrue((wire[256, [96, 416]] == 255).all())
                # The antialiased divider must cross every row between the two fills.
                center = ev.extract_ink_mask(wire, "B")[64:448, 128:384]
                self.assertTrue(center.any(axis=1).all())
                np.testing.assert_array_equal(thin, curve_stress.centerlines(self.out)[0])
                np.testing.assert_array_equal(rgb[wire.max(axis=2) == 0], 0)

    def test_open_wave_is_ink_without_an_extra_region(self):
        root, stats = self.convert("open_wave")
        self.assertEqual(stats["num_regions"], 1)
        self.assertEqual(stats["planar"]["free_strokes"], 1)
        ink = root.find("./*[@id='ink']")
        wave, = [p for p in ink if not p.get("d").endswith("Z")]
        self.assertIn("C", wave.get("d"))
        mask = ev.extract_ink_mask(ev.render_svg_rgb(self.out), "B")
        self.assertEqual(ev.count_closed_loops(mask), 1)

    def test_partial_ink_is_neither_erased_nor_extended_to_the_full_edge(self):
        for top, bottom in ((160, 320), (100, 390)):
            with self.subTest(interval=(top, bottom)):
                rgb = np.full((512, 512, 3), 255, np.uint8)
                rgb[64:448, 64:256] = [120, 205, 130]
                rgb[64:448, 256:448] = [225, 112, 120]
                rgb[top:bottom, 255:258] = 0
                svg, stats = vectorize(rgb)
                self.assertEqual(stats["num_regions"], 2)
                self.out.write_text(svg, encoding="utf-8")
                mask = ev.extract_ink_mask(ev.render_svg_rgb(self.out), "B")
                ys = np.flatnonzero(mask[:, 252:260].any(axis=1))
                self.assertLessEqual(abs(ys[0]-top), 3)
                self.assertLessEqual(abs(ys[-1]-bottom), 3)
                self.assertEqual(ys.size, ys[-1]-ys[0]+1)

    def test_enclosed_white_face_is_independently_paintable(self):
        rgb = np.full((512, 512, 3), 255, np.uint8)
        rgb[64:448, 256:448] = [225, 112, 120]
        cv2.rectangle(rgb, (64, 64), (448, 448), (0, 0, 0), 3)
        cv2.line(rgb, (256, 64), (256, 448), (0, 0, 0), 3)
        for mode in ("fixed", "scaled"):
            svg, stats = vectorize(rgb, stroke_mode=mode)
            self.assertEqual(stats["num_regions"], 2)
            root = ET.fromstring(svg)
            white, = [el for el in root.iter() if el.get("data-region-idx")
                      and el.get("fill") == "#FFFFFF"]
            white.set("fill", "#1369AF")
            self.out.write_bytes(ET.tostring(root))
            img = ev.render_svg_rgb(self.out)
            np.testing.assert_array_equal(img[256, 170], [19, 105, 175])
            np.testing.assert_array_equal(img[32, 170], [255, 255, 255])

    def test_tiny_square_does_not_grow_spikes(self):
        rgb = np.full((512, 512, 3), 255, np.uint8)
        rgb[220:226, 220:226] = [120, 205, 130]
        svg, _ = vectorize(rgb)
        self.out.write_text(svg, encoding="utf-8")
        mask = ev.render_svg_rgb(self.out)[:, :, 0] < 210
        self.assertEqual(int(mask.sum()), 36)
        self.assertTrue(mask[220:226, 220:226].all())


if __name__ == "__main__":
    unittest.main()

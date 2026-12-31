"""End-to-end regressions for compact geometry and visible paint cores."""
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import cairosvg
import cv2
import numpy as np

import paint_regions as paint
from planar_compact import _bridge, _covered, _sample, _underpaint, covered_fills
from planar_fit import Segment, curved_junction, fit_edge, join_pair, path_d, unit
from planar_graph import trace
from planar_pigment import recover_channels
from planar_svg import prepare, vectorize


def convert(fragment, **kwargs):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512">'
           '<rect width="512" height="512" fill="white"/>'
           '<g stroke="black" stroke-width="3" stroke-linejoin="round" '
           'stroke-linecap="round">'+fragment+'</g></svg>').encode()
    raw = cairosvg.svg2png(bytestring=svg)
    rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    out, stats = vectorize(rgb, **kwargs)
    return svg, out.encode(), stats


class GeometryTest(unittest.TestCase):
    def test_wave_fits_two_tangent_cubics_from_pixels(self):
        _, out, stats = convert(
            '<rect x="40" y="40" width="432" height="432" fill="#ffe9aa"/>'
            '<path d="M94 256 C94 78 240 78 256 256 C272 434 418 434 418 256" fill="none"/>')
        self.assertEqual(stats["planar"]["free_strokes"], 1)
        ink = ET.fromstring(out).find("./*[@id='ink']")
        wave, = [el.get("d") for el in ink if not el.get("d").endswith("Z")]
        self.assertEqual(wave.count("C"), 2)
        coords = np.fromstring(wave.replace("M", "").replace("C", ""), sep=" ").reshape(-1, 2)
        np.testing.assert_allclose(unit(coords[3]-coords[2]), unit(coords[4]-coords[3]), atol=.001)

    def test_circular_subdivision_and_reversal(self):
        angles = np.deg2rad([45., 120., 275., 405.])
        a, b, c, d = 16*np.column_stack([np.cos(angles), np.sin(angles)])
        arc = (16, 16, 0, 0, 1)
        x, y, z = Segment(a, b, arc=arc), Segment(b, c, arc=arc), Segment(c, d, arc=arc)
        joined = join_pair(x, y)
        self.assertEqual(joined.arc, (16, 16, 0, 1, 1))
        self.assertEqual(join_pair(y.reverse(), x.reverse()).arc, joined.reverse().arc)
        self.assertIsNone(join_pair(x, x.reverse()))
        self.assertIsNone(join_pair(joined, z))  # SVG cannot draw a full turn with one A.
        self.assertEqual(path_d([x, y, z], True).count(" A "), 2)
        pts = _sample(joined, 2.)
        self.assertLess(np.min(np.linalg.norm(pts-b, axis=1)), .3)
        np.testing.assert_allclose(np.linalg.norm(pts, axis=1), 16)

    def test_parallel_arms_cannot_locate_a_vertex(self):
        path = np.column_stack([np.arange(40.), np.zeros(40)])
        self.assertIsNone(curved_junction([path, path, path], 1.))
        self.assertIsNone(curved_junction([path[:10], path, path], 1.))

    def test_covered_lens_must_be_fully_occluded(self):
        sample = [np.int32([[10, 5], [18, 22], [27, 5]])]
        layers = np.full((32, 32), 2, np.float32)
        self.assertTrue(_covered(sample, layers, 1))
        layers[11, 17] = 1
        self.assertFalse(_covered(sample, layers, 1))
        self.assertFalse(_covered([sample[0][::-1]], layers, 1))

    def test_hidden_turn_needs_a_bow_and_cannot_cross_exposed_paint(self):
        run = [np.int32([[10, 20], [20, 14], [30, 20]])]
        layers = np.full((40, 40), 2, np.float32)
        a, b = run[0][[0, -1]].astype(float)
        self.assertFalse(_covered(run, layers, 1))
        bridge = _bridge(run, layers, 1, 1., a, b, 1.)
        self.assertTrue(bridge.controls)
        self.assertLess(_sample(bridge, 2.)[:, 1].min(), 14.1)
        layers[13:20, 17:21] = 1
        self.assertIsNone(_bridge(run, layers, 1, 1., a, b, 1.))

    def test_surrounded_color_can_extend_only_under_later_regions(self):
        rim = [np.int32([[18, 24], [24, 18], [30, 24], [24, 30], [18, 24]])]
        layers = np.full((48, 48), 2, np.float32)
        cv2.fillPoly(layers, rim, 1)
        pieces = _underpaint(rim, layers, 1, 1.)
        self.assertEqual(len(pieces), 2)
        np.testing.assert_equal(pieces[-1].end, pieces[0].start)
        layers[:, :] = 0
        self.assertIsNone(_underpaint(rim, layers, 1, 1.))

    def test_overpaint_never_changes_an_unstroked_color_edge(self):
        labels = np.ones((50, 80), np.int32)
        labels[5:45, 5:75] = 2
        labels[5:30, 25:42] = 3
        graph = trace(labels)
        for e in graph.edges:
            e.segments = fit_edge(e.points, e.closed, anchored=e.anchored)
        rings = sorted((r for r in graph.rings if r.face != 1 and r.area > 0),
                       key=lambda r: -r.area)
        shorter, _ = covered_fills(graph, rings, {}, {}, labels.shape, 1.)
        self.assertFalse(shorter)


class VisiblePaintTest(unittest.TestCase):
    def test_one_fit_matches_standalone_exports_in_either_order(self):
        raw, expected, stats = convert(
            '<path fill="#467dcd" d="M50 360L209 48L424 297L155 460Z"/>'
            '<circle cx="204" cy="240" r="56" fill="#ffc96f"/>'
            '<path d="M177 231Q208 211 236 231" fill="none"/>')
        data = cairosvg.svg2png(bytestring=raw)
        rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        game = dict(stroke_mode="fixed", stroke_width=1.6)
        independent = vectorize(rgb, **game)
        drawing = prepare(rgb)
        with patch("planar_svg._partition", side_effect=AssertionError):
            self.assertEqual(drawing.export(**game), independent)
            self.assertEqual(drawing.export(), (expected.decode(), stats))
            self.assertEqual(drawing.export(**game), independent)
        self.assertEqual(stats["fill_hexes"], independent[1]["fill_hexes"])
        self.assertNotIn("<use ", independent[0])
        self.assertIn('fill-rule="evenodd"', independent[0])

    def test_rejoin_needs_a_continuous_colored_channel(self):
        red = np.array([240, 100, 50])
        blue = np.array([30, 100, 200])
        for barrier in ("none", "ink", "other hue", "third core"):
            with self.subTest(barrier=barrier):
                seeds = np.zeros((32, 48), np.int32)
                seeds[3:7, 21:27] = 1
                seeds[12:21, 4:22] = 2
                seeds[12:21, 26:44] = 3
                labels = np.where(seeds == 0, 1, seeds)
                pixels = np.uint8([[0, 0, 0], blue, red, red])[seeds]
                pixels[16, 22:26] = .4 * red
                if barrier == "ink":
                    pixels[16, 24] = 0
                elif barrier == "other hue":
                    pixels[16, 24] = .4 * blue
                elif barrier == "third core":
                    seeds[16, 24] = 1
                result, colors = recover_channels(
                    pixels, labels, seeds, [None, blue, red, red], 1.)
                if barrier == "none":
                    self.assertEqual(len(colors), 3)
                    self.assertTrue(np.all(result[16, 20:28] == result[16, 20]))
                else:
                    self.assertEqual(len(colors), 4)
                    self.assertNotEqual(result[16, 20], result[16, 27])
                    self.assertEqual(result[16, 24], 1)

    @patch("planar_layers.scaled_export", lambda drawing, standard, bg: standard)
    def test_hidden_fill_shortcuts_preserve_every_visible_paint_id(self):
        # Isolate the shared serializer. The independent layer fit would
        # replace both versions after the shortcut we want to measure.
        drawing = ('<rect x="45" y="60" width="420" height="350" fill="#9ceaf0"/>'
                   '<ellipse cx="206" cy="250" rx="150" ry="105" fill="#ee6655"/>'
                   '<circle cx="341" cy="242" r="98" fill="#ffe987"/>'
                   '<path d="M90 380 Q250 209 420 374 Z" fill="#72bb76"/>'
                   '<ellipse cx="220" cy="170" rx="156" ry="30" fill="#6faaff"/>')
        _, compact, _ = convert(drawing, stroke_mode="scaled")
        with patch("planar_svg.covered_fills", lambda g, rings, *a: ({}, range(len(rings)))):
            _, original, _ = convert(drawing, stroke_mode="scaled")
        counts = [sum(svg.count(c) for c in (b" L ", b" A ", b" C "))
                  for svg in (compact, original)]
        self.assertLess(counts[0], counts[1])
        a, b = (paint.visible_ids(svg)[0] for svg in (compact, original))
        np.testing.assert_array_equal(a, b)

    def test_alias_tinted_fragment_with_a_real_path_rejoins_only_its_own_core(self):
        rgb = np.zeros((25, 32, 3), np.uint8)
        seeds = np.zeros((25, 32), np.int32)
        seeds[9:18, 4:15] = 1
        seeds[10:12, 21:23] = 2
        seeds[5:9, 27:30] = 3
        colors = [None, np.array([220, 104, 70]), np.array([124, 77, 78]),
                  np.array([150, 60, 20])]
        rgb[:] = np.uint8([[0, 0, 0], *colors[1:]])[seeds]
        labels = np.where(seeds > 0, seeds, 3)
        rgb[11, 15:21] = [64, 37, 29]
        saved, table = recover_channels(rgb, labels.copy(), seeds, colors, 1.)
        self.assertEqual(len(table), 3)
        self.assertEqual(saved[11, 20], saved[11, 10])
        self.assertEqual(saved[11, 22], saved[11, 10])
        rgb[11, 19] = 0
        separate, table = recover_channels(rgb, labels.copy(), seeds, colors, 1.)
        self.assertEqual(len(table), 4)
        self.assertNotEqual(separate[11, 22], separate[11, 10])

    def test_dark_pocket_matches_a_known_pigment_only_under_black_attenuation(self):
        from planar_pigment import seed_pockets

        tone = np.array([240, 212, 168])
        for measured, expected in ((tone*3//4, tone), (tone//2, tone//2),
                                   ([121, 55, 67], [121, 55, 67])):
            rgb = np.zeros((60, 40, 3), np.uint8)
            seeds = np.zeros((60, 40), np.int32)
            colors = [None, tone]
            rgb[10:28, 15:30] = tone
            seeds[10:28, 15:30] = 1
            rgb[41:43, 10:16] = measured
            rgb[35, 12] = measured  # isolated noise
            ink = seeds == 0
            seed_pockets(rgb, seeds, colors, ink, 1.)
            self.assertEqual(len(colors), 3)
            np.testing.assert_array_equal(colors[2], expected)
            self.assertEqual(seeds[35, 12], 0)
            self.assertTrue(np.all(seeds[41:43, 10:16] == 2))
            self.assertFalse(ink[42, 12])

    def test_nearly_flat_hidden_hull_is_reproducible(self):
        from planar_compact import _enclosures

        points = np.int32([[3, 7], [4, 9], [4, 10], [5, 10], [8, 17], [5, 13], [4, 10]])
        choices = list(_enclosures(points))
        for _ in range(5):
            sample = list(_enclosures(points))
            self.assertEqual(len(sample), len(choices))
            for (p, r, a), (q, s, b) in zip(choices, sample):
                np.testing.assert_array_equal(p, q)
                np.testing.assert_array_equal(r, s)
                self.assertEqual(a, b)
                axis = np.array([np.cos(a), np.sin(a)])
                matrix = np.column_stack([axis, axis[::-1]*[-1., 1.]])
                self.assertLessEqual(np.linalg.norm(((points-p)@matrix)/r, axis=1).max(), 1.0001)


    def test_solid_black_eye_is_an_editable_interior_and_has_a_visible_outline(self):
        fragment = ('<rect x="25" y="36" width="456" height="336" fill="#eea974"/>'
                    '<ellipse cx="200" cy="198" rx="4" ry="6" fill="#000000"/>'
                    '<circle cx="320" cy="195" r="3" fill="#000000"/>'
                    '<path d="M210 242 q34 34 94 4" fill="none"/>')
        for mode in ("scaled", "fixed"):
            gt, out, stats = convert(fragment, stroke_mode=mode)
            ids, pigments = paint.visible_ids(out)
            self.assertEqual(stats["num_regions"], 3)
            self.assertEqual(pigments[ids[396, 400]], "#000000")
            self.assertEqual(pigments[ids[390, 640]], "#000000")
            self.assertNotEqual(ids[396, 400], ids[390, 640])
            self.assertEqual(ids[396, 408], 0)  # surrounding line
            self.assertEqual(pigments[ids[396, 430]], "#EEA974")
            self.assertEqual(paint.compare(paint.reference_ids(gt), ids, pigments)["spill"], 0)

    def test_two_low_contrast_pigments_do_not_create_unpaintable_specks(self):
        gt, out, stats = convert(
            '<rect x="50" y="70" width="412" height="210" fill="#3d3d4c"/>'
            '<path d="M60 80 H450 V180 Q220 100 60 240 Z" fill="#494555" stroke="none"/>')
        ids, pigments = paint.visible_ids(out)
        self.assertEqual(stats["num_regions"], 2)
        self.assertEqual(pigments[ids[230, 450]], "#494555")
        self.assertEqual(pigments[ids[470, 450]], "#3D3D4C")
        checks = paint.compare(paint.reference_ids(gt), ids, pigments)
        self.assertEqual((checks["spill"], checks["buried"], checks["split"]), (0, 0, 0))

    def test_unstroked_highlight_has_no_enlarged_visible_halo(self):
        gt, out, _ = convert(
            '<ellipse cx="260" cy="250" rx="42" ry="35" fill="#363443"/>'
            '<ellipse cx="267" cy="240" rx="6" ry="3.5" fill="#FFFFFF" stroke="none"/>')
        ids, pigments = paint.visible_ids(out)
        light = ids[480, 534]
        self.assertEqual(pigments[light], "#FFFFFF")
        self.assertLess(abs((ids == light).sum()/paint.SCALE**2 - np.pi*6*3.5), 5.)
        self.assertEqual(paint.compare(paint.reference_ids(gt), ids, pigments)["spill"], 0)

    def test_long_narrow_band_with_no_flat_seed(self):
        for mode in ("scaled", "fixed"):
            gt, pred, stats = convert(
                '<rect x="60" y="129.5" width="390" height="5" fill="#d94837"/>',
                stroke_mode=mode)
            ids, pigments = paint.visible_ids(pred)
            idx = ids[264, 510]
            self.assertGreater(idx, 0)
            self.assertEqual(pigments[idx], "#D94837")
            self.assertEqual(stats["num_regions"], 1)
            self.assertEqual(paint.compare(paint.reference_ids(gt), ids, pigments)["missing"], 0)

    def test_dark_pupil_in_a_light_surround_is_a_separate_visible_target(self):
        _, pred, _ = convert(
            '<rect x="20" y="20" width="472" height="472" fill="#f8cb54"/>'
            '<circle cx="245" cy="292" r="8" fill="white"/>'
            '<circle cx="247" cy="292" r="3" fill="#263044"/>')
        ids, pigments = paint.visible_ids(pred)
        pupil = ids[584, 494]
        white = ids[584, 483]
        self.assertNotEqual(white, pupil)
        self.assertGreater(pupil, 0)
        self.assertEqual(pigments[white], "#FFFFFF")
        self.assertLess(int(pigments[pupil][1:3], 16), 64)


if __name__ == "__main__":
    unittest.main()

"""Check batched H3 samples against the per-edge implementation."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
    import fast_samples
    import planar_svg
    from planar_graph import Edge


class SampleTest(unittest.TestCase):
    def compare(self, gray, edges, scale, real=True):
        colors = [None, np.array([222, 224, 243]), np.array([158, 152, 196]),
                  np.array([10, 38, 12])]
        engine = SimpleNamespace(trace=lambda labels: SimpleNamespace(edges=copy.deepcopy(edges)),
                                 _sample_edge=planar_svg._sample_edge, unit=planar_svg.unit,
                                 smooth=planar_svg.smooth, _ink_runs=planar_svg._ink_runs)
        fast_samples.install(engine)
        actual = engine.trace(None).edges
        results = []
        for a, b in zip(edges, actual):
            expected = planar_svg._sample_edge(a, gray, colors, scale, real)
            got = engine._sample_edge(b, gray, colors, scale, real)
            self.assertEqual(vars(a).keys(), vars(b).keys())
            self.assertEqual(a.ink, b.ink)
            self.assertEqual(a.width, b.width)
            np.testing.assert_array_equal(a.points, b.points)
            np.testing.assert_array_equal(expected, got)
            results.append(got)
        return results

    def test_pen_lifts_and_dark_light_shortcut(self):
        gray = np.full((64, 128), 240, np.uint8)
        gray[30:33, 12:80] = 10
        x = np.arange(128, dtype=float)
        p = np.column_stack([x, np.full_like(x, 32.)])
        edges = [Edge(0, 1, p.copy(), True), Edge(1, 2, p.copy(), True),
                 Edge(3, 2, p.copy(), True), Edge(1, 2, p[:3].copy(), True)]
        results = self.compare(gray, edges, 1.)
        self.assertIsNotNone(results[1])
        self.assertTrue(edges[2].ink)
        np.testing.assert_array_equal(edges[2].points, p)

    def test_closed_seams_mixed_lengths_and_batch_boundaries(self):
        rng = np.random.default_rng(314)
        gray = rng.integers(0, 250, (96, 128), dtype=np.uint8)
        for scale in (.65, 1., 1.5):
            edges = []
            for n in (3, 4, 17, 42, 513, 4000, 4200, 8300):
                t = np.linspace(0., 2*np.pi, n)
                p = np.column_stack([54+46*np.cos(t), 42+35*np.sin(t)])
                p[-1] = p[0]
                edges.append(Edge(1, 2, p, False))
            self.compare(gray, edges, scale)

    def test_non_h3_uses_original_samples(self):
        gray = np.zeros((16, 16), np.uint8)
        p = np.linspace([0., 1.], [15., 15.], 40)
        self.compare(gray, [Edge(1, 2, p, True)], .8, real=False)


if __name__ == "__main__":
    unittest.main()

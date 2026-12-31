"""Analytic witnesses for the opt-in recursive crossing check."""
import unittest
from types import SimpleNamespace

import numpy as np

import planar_crossings as crossings
from test_planar_crossings import graph_of
from trial_clip import install


class SubdivisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chords = crossings.CrossingCheck
        cls.check = install(SimpleNamespace(CrossingCheck=cls.chords))

    def assert_hit(self, graph):
        rows = self.check(graph, 1., fine=True).pairs(with_parameters=True)
        self.assertEqual(len(rows), 1)
        i, j, k, h, point, t, u = rows[0]
        for edge, segment, v in ((i, j, t), (k, h, u)):
            self.assertTrue(0 <= v <= 1)
            p, _ = crossings._point_derivative(graph.edge(edge).segments[segment], v)
            np.testing.assert_allclose(p, point, atol=1e-9, rtol=0)
        return point, t, u

    def test_interior_tangency_between_sample_points(self):
        # x=3t and y=±(3t-1)^2. Neither chord mesh includes t=1/3.
        for other in ([[0, 0], [3, 0]], [[0, -1], [1, 1], [2, 0], [3, -4]]):
            graph = graph_of([[0, 1], [1, -1], [2, 0], [3, 4]], other)
            self.assertFalse(self.chords(graph, 1., fine=True).pairs())
            point, t, u = self.assert_hit(graph)
            np.testing.assert_allclose(point, [1, 0], atol=1e-5)
            np.testing.assert_allclose([t, u], [1/3, 1/3], atol=3e-6)

    def test_near_miss_and_motion_across_a_narrow_gap(self):
        graph = graph_of([[0, 1], [1, -1], [2, 0], [3, 4]],
                         [[0, -1e-7], [3, -1e-7]])
        check = self.check(graph, 1., fine=True)
        self.assertFalse(check.pairs())
        graph.edge(2).points[:, 1] = 1e-7
        self.assertEqual(len(check.pairs()), 1)
        point, _, _ = self.assert_hit(graph)
        self.assertAlmostEqual(abs(point[0]-1), np.sqrt(1e-7), delta=1e-7)

    def test_self_intersection_returns_distinct_parameters(self):
        graph = graph_of([[0, 0], [10, -18], [-6, -18], [5, 0]])
        _, t, u = self.assert_hit(graph)
        self.assertLess(t, u)

    def test_common_anchor_is_ignored_but_an_adjacent_fold_is_not(self):
        graph = graph_of([[0, 0], [2.5, 0], [.4, -16], [1.4, -28]],
                         [[0, 0], [37, 0]])
        self.assertFalse(self.check(graph, 1., fine=True).pairs())
        graph.edge(1).segments[0].controls[0][1] = .004
        point, _, _ = self.assert_hit(graph)
        self.assertAlmostEqual(point[0], .001874, delta=1e-5)

    def test_arc_fallback_does_not_disable_other_curve_checks(self):
        graph = graph_of([[325.470, 95.589], [327.945, 95.999]],
                         [[364.026, 107.729], [344.308, 124.358],
                          [326.286, 95.974], [327.945, 95.999]],
                         [[0, 1], [1, -1], [2, 0], [3, 4]],
                         [[0, 0], [3, 0]])
        graph.edge(1).segments[0].arc = (8., 8., 0, 0, 0)
        for fine in (False, True):
            old = self.chords(graph, 1., fine=fine).pairs(with_parameters=True)
            new = self.check(graph, 1., fine=fine).pairs(with_parameters=True)
            self.assertEqual(len(new), len(old) + int(fine))
            for a, b in zip(old, new):
                np.testing.assert_equal(a, b)


if __name__ == "__main__":
    unittest.main()

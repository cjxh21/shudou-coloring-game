"""Topology regressions on actual shared edges, without any ink mask."""
import unittest

import numpy as np

from planar_crossings import CrossingCheck, untangle
from planar_fit import Segment
from planar_graph import Edge, Graph


def graph_of(*lines):
    edges = []
    for points in lines:
        q = np.asarray(points, dtype=float)
        s = Segment(q[0], q[-1], tuple(q[1:-1]))
        edges.append(Edge(1, len(edges)+2, q, True, True, 3., [s]))
    return Graph(edges, [], {})


class BoundaryTests(unittest.TestCase):
    def test_t_junction_has_no_intersection_until_a_handle_moves_past_its_neighbor(self):
        graph = graph_of([[1, 1], [81, 1]],
                         [[1, 1], [8, 6], [20, 12], [35, 19]],
                         [[1, 1], [-14, 1]])
        check = CrossingCheck(graph, 1.)
        self.assertFalse(check.pairs())
        graph.edge(2).segments[0].controls[0][:] = [14., -6.]
        self.assertEqual(len(check.pairs()), 1)
        self.assertFalse(untangle(graph, 1.))
        self.assertFalse(CrossingCheck(graph, 1., fine=True).pairs())
        # Every path meeting here, even the one without a crossing, must
        # now end at precisely the same point in either traversal.
        for j in (1, 2, 3):
            np.testing.assert_equal(graph.edge(j).oriented(-j)[0].end,
                                    graph.edge(1).oriented(1)[0].start)

    def test_tiny_tangent_fold_is_refined_before_moving_the_vertex(self):
        # The first branch turns through the horizontal line before t=.0003.
        # A chord between the common origin and the next sample misses it.
        graph = graph_of([[0, 0], [2.5, .004], [.4, -16], [1.4, -28]],
                         [[0, 0], [37, 0]], [[0, 0], [-13, 8]])
        hits = CrossingCheck(graph, 1., fine=True).pairs(with_parameters=True)
        self.assertEqual(len(hits), 1)
        _, _, _, _, p, t, u = hits[0]
        self.assertAlmostEqual(p[1], 0., delta=1.e-10)
        self.assertAlmostEqual(p[0], .001874, delta=1.e-5)
        self.assertGreater(min(t, u), 0.)
        self.assertFalse(untangle(graph, 1.))
        for e in graph.edges:
            np.testing.assert_allclose(e.segments[0].start, p, atol=1.e-7)

    def test_short_arc_and_cubic_do_not_form_a_hidden_loop_at_their_contact(self):
        graph = graph_of([[325.470, 95.589], [327.945, 95.999]],
                         [[364.026, 107.729], [344.308, 124.358],
                          [326.286, 95.974], [327.945, 95.999]])
        graph.edge(1).segments[0].arc = (8., 8., 0, 0, 0)
        hits = CrossingCheck(graph, 1., fine=True).pairs()
        self.assertEqual(len(hits), 1)
        np.testing.assert_allclose(hits[0][4], [327.942618, 95.998984], atol=2.e-6, rtol=0.)
        self.assertFalse(untangle(graph, 1.))
        for e in graph.edges:
            s = e.segments[0]
            s.end[:] = np.round(s.end, 3)
            for p in s.controls:
                p[:] = np.round(p, 3)
        self.assertFalse(CrossingCheck(graph, 1., fine=True).pairs())

    def test_lens_between_two_curves_cannot_survive_under_a_thick_line(self):
        graph = graph_of([[0, 0], [-4, -9], [-3, -17], [-10, -26]],
                         [[0, 0], [-10, -5], [4, -22], [20, -24]],
                         [[0, 0], [0, 15]])
        self.assertTrue(CrossingCheck(graph, 1.).pairs())
        self.assertFalse(untangle(graph, 1.))
        self.assertEqual(sum(len(e.segments) for e in graph.edges), 3)

    def test_self_intersecting_cubic_is_corrected_without_an_extra_knot(self):
        graph = graph_of([[0, 0], [10, -18], [-6, -18], [5, 0]])
        self.assertTrue(CrossingCheck(graph, 1.).pairs())
        self.assertFalse(untangle(graph, 1.))
        self.assertEqual(len(graph.edge(1).segments), 1)

    def test_unrelated_edges_crossing_inside_a_pixel_are_reported(self):
        graph = graph_of([[4, 23.01], [76, 23.01]], [[25.07, 2], [25.07, 72]])
        k, j, other, h, pt = CrossingCheck(graph, 1.).pairs()[0]
        self.assertEqual({k, other}, {1, 2})
        np.testing.assert_allclose(pt, [25.07, 23.01])
        self.assertTrue(untangle(graph, 1.))  # no evidence to invent a junction

    def test_ordinary_split_arc_and_collinear_neighbors_are_safe(self):
        graph = graph_of([[0, 0], [10, 0]], [[10, 0], [18, 0]],
                         [[10, 0], [12, 2], [11, 8], [14, 12]])
        for fine in (False, True):
            self.assertFalse(CrossingCheck(graph, 1., fine=fine).pairs())


if __name__ == "__main__":
    unittest.main()

"""Regression checks for true shared subintervals and pen allocation."""
import unittest

import numpy as np

from planar_calibrate import InkPlan
from planar_compact import _complete_disk, _sample, stroke_runs
from planar_fit import Segment, join_pair, path_d
from planar_graph import Graph, Edge, Ring
from planar_pack import _allocate, _allow, _regroup
from planar_runs import _split, guarded, reunite, straighten


def crossing(pieces):
    edges = [Edge(1, 2, np.array([s.start, s.end]), True, True, 3., [s]) for s in pieces]
    return Graph(edges, [], {0: [-1, 2, 3]})


def tee(span=10.):
    a, b = np.array([0., 5.]), np.array([2*span, 5.])
    m = np.array([span, 5.16])
    return crossing([Segment(a, m.copy()), Segment(m.copy(), b), Segment(m, m+[0., 9.])])


def arch(t=.42):
    a, x, y, b = np.array([[0., 4.], [8., 12.], [18., 13.], [30., 2.]])
    p = (1-t)**3*a+3*t*(1-t)**2*x+3*t*t*(1-t)*y+t**3*b
    return _split(a, b, (x, y), t, p), (x, y)


class SubdivisionTest(unittest.TestCase):
    def test_exact_parent_recovery_even_in_reverse(self):
        for t in (.05, .42, .81):
            (a, b), handles = arch(t)
            combined = join_pair(a, b)
            np.testing.assert_allclose(combined.controls, handles)
            np.testing.assert_allclose(join_pair(b.reverse(), a.reverse()).controls, handles[::-1])
            self.assertEqual(path_d([a, b], False).count(" C "), 1)

    def test_common_tangent_is_insufficient(self):
        (a, b), _ = arch()
        b.controls[1][:] += [.001, 0.]
        self.assertIsNone(join_pair(a, b))

    def test_all_three_vertex_copies_move_together(self):
        graph = tee()
        self.assertEqual(straighten(graph, 1.), 1)
        for ref in graph.nodes[0]:
            np.testing.assert_allclose(graph.edge(ref).oriented(ref)[0].start, [10., 5.])
        self.assertEqual(path_d(graph.segments(Ring(2, [1, 2], 0)), False).count(" L "), 1)
        self.assertEqual(len(graph.edge(1).segments), 1)
        self.assertEqual(len(graph.edge(-2).segments), 1)

    def test_long_chord_and_unstroked_arm_cannot_move(self):
        self.assertEqual(straighten(tee(50.), 1.), 0)
        graph = tee()
        graph.edge(3).ink = False
        self.assertEqual(straighten(graph, 1.), 0)

    def test_refit_retains_vertex_for_turning_faces(self):
        (a, b), _ = arch()
        b.controls[1][:] += [.08, -.03]
        graph = crossing([a, b, Segment(a.end.copy(), a.end+[0., 10.])])
        self.assertEqual(reunite(graph, [], {}, 1.), 1)
        u, v, w = [e.segments[0] for e in graph.edges]
        self.assertIsNotNone(join_pair(u, v))
        np.testing.assert_allclose(u.end, v.start)
        np.testing.assert_allclose(v.start, w.start)
        self.assertEqual(path_d([u, w], False).count(" L "), 1)

    def test_failure_restores_references_and_coordinates(self):
        graph = tee()
        before = graph.edge(1).segments[0]
        self.assertFalse(guarded(graph, 1., lambda: straighten(graph, 1.), lambda: False))
        self.assertIs(before, graph.edge(1).segments[0])
        for ref in graph.nodes[0]:
            np.testing.assert_allclose(graph.edge(ref).oriented(ref)[0].start, [10., 5.16])

    def test_crossing_rolls_back_even_if_hidden_under_ink(self):
        graph = tee()
        before = graph.edge(1).segments[0]

        def bad():
            graph.edge(1).segments = [Segment(np.array([9., 7.]), np.array([11., 7.]))]
            return True

        self.assertFalse(guarded(graph, 1., bad, lambda: True))
        self.assertIs(before, graph.edge(1).segments[0])


class AllocationTest(unittest.TestCase):
    def test_all_options_in_future_occupancy(self):
        # The first option can itself omit a side when width varies.
        opts = [(0, [(frozenset([1, 2]), 4, None)]),
                (1, [(frozenset([3]), 1, -2), (frozenset([2]), 2, -3)])]
        self.assertEqual(_allocate(None, opts), {0: None, 1: -2})

    def test_measured_pen_bound_even_when_raw_widths_match(self):
        graph = tee()
        straighten(graph, 1.)
        pens = {1: 2., 2: 2.7, 3: 2.}
        self.assertEqual(len(list(stroke_runs(graph, set(), 1., pens))), 3)
        original = InkPlan({}, [], pens, [])
        self.assertIsNone(_regroup(graph, [Ring(1, [1, 2], 0)], {0: None}, 1., original))

    def test_large_global_saving_cannot_hide_local_deformation(self):
        tile = np.ones((48, 48), np.float32)
        accept = _allow(tile, tile, 1.)
        self.assertTrue(accept(tile, 1))
        damaged = tile.copy()
        damaged[14:16, 22:26] = 0.
        self.assertFalse(accept(damaged, 40))

    def test_disk_requires_entire_gap_to_be_covered(self):
        a, b, c = np.array([[28., 16.], [4., 16.], [16., 14.]])
        parts = [Segment(a, b, arc=(12., 12., 0, 0, 1)), Segment(b, c), Segment(c, a)]
        samples = [np.rint(_sample(s, 1.5)).astype(np.int32) for s in parts]
        layers = np.full((34, 34), 2, np.float32)

        def attempt():
            return _complete_disk(parts, samples, [False, True, True], layers, 1, 1., 1.)

        self.assertEqual(len(attempt()), 2)
        layers[10, 16] = 1
        self.assertIsNone(attempt())


if __name__ == "__main__":
    unittest.main()

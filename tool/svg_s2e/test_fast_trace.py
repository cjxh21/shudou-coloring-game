"""The native walk must be indistinguishable to downstream junction fitting."""
from types import SimpleNamespace
import unittest

import numpy as np

if __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from . import fast_trace
else:
    import fast_trace
import planar_graph


class TraceTest(unittest.TestCase):
    def test_cycles_boundaries_and_random_junctions(self):
        module = SimpleNamespace()
        if not fast_trace.install(module, planar_graph):
            self.skipTest("Native graph unavailable")
        rng = np.random.default_rng(13)
        for k in (1, 2, 3, 9):
            for w in (1, 2, 3, 5, 30):
                for h in (1, 3, 13):
                    with self.subTest(k=k, w=w, h=h):
                        a = rng.integers(1, k+1, (h, w), dtype=np.int32)
                        ref, traced = planar_graph.trace(a), module.trace(a)
                        self.assertEqual(list(ref.nodes.items()), list(traced.nodes.items()))
                        self.assertEqual(ref.rings, traced.rings)
                        self.assertEqual(len(ref.edges), len(traced.edges))
                        for x, y in zip(ref.edges, traced.edges):
                            self.assertEqual((x.left, x.right, x.anchored),
                                             (y.left, y.right, y.anchored))
                            np.testing.assert_array_equal(x.points, y.points)

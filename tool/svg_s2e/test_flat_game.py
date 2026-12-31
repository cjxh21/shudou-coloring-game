"""Topology and point coverage of the direct color pipeline."""
from functools import wraps
from pathlib import Path
import subprocess
import sys
import unittest

from tool.svg_s2e import flat_game, flat_native
from tool.color_event.vectorizer import validate_level
import numpy as np


def frozen_worker(test):
    """Discovery imports checkout modules. Isolate the pinned engine like the web pool."""
    @wraps(test)
    def run(self):
        if "centerline_svg" not in sys.modules:
            return test(self)
        name = f"tool.svg_s2e.test_flat_game.FlatGameTest.{test.__name__}"
        subprocess.run([sys.executable, "-B", "-m", "unittest", name],
                       cwd=Path(__file__).resolve().parents[2], check=True)
    return run


class FlatGameTest(unittest.TestCase):
    @frozen_worker
    def test_subpixel_seam_is_never_a_playable_backing_rectangle(self):
        labels = np.ones((512, 512), np.int32)
        y, x = np.indices(labels.shape)
        labels[(x-246)**2 + (y-228)**2 < 170**2] = 2
        labels[(x-246)**2 + (y-230)**2 < 44**2] = 3
        colors = np.array([[0,0,0], [190,110,20], [22,122,220], [0,0,0]], np.uint8)
        level = validate_level(flat_game.trace(labels, colors))
        self.assertEqual(len(level["regions"]), 3)
        self.assertNotIn(0, [r["id"] for r in level["regions"]])
        self.assertEqual(level["meta"]["crossings"], 0)
        self.assertIn("#000000", [c["hex"] for c in level["palette"]])

    def test_specks_keep_original_art_and_palette_positions(self):
        level = dict(width=390, autoRegions=[], meta={}, palette=[
            dict(id=1, count=2, indices=[0,2]), dict(id=2, count=1, indices=[1])],
            regions=[dict(colorId=1, id=7, r=.2, area=.5), dict(colorId=2, id=9, r=.25, area=1),
                     dict(colorId=1, id=11, r=30., area=4000.)])
        flat_game._assist_specks(level)
        self.assertEqual(level["autoRegions"], [7])
        self.assertEqual([p["indices"] for p in level["palette"]], [[1], [0]])
        self.assertEqual(level["meta"]["regionCount"], 2)

    @frozen_worker
    def test_sweep_matches_reference_contacts_and_refined_points(self):
        lib = flat_native.kernel()
        if not lib:
            self.skipTest("C++ compiler unavailable")
        planar, _, _ = flat_native.engine()
        import planar_crossings as check
        from types import SimpleNamespace
        sweep = flat_native._sweep(check, lib)
        rng = np.random.default_rng(8)
        for _ in range(8):
            points = rng.uniform(0., 60., (12, 4, 2))
            segments = [planar.Segment(a, b, (c, d) if i%3 else ())
                        for i, (a,b,c,d) in enumerate(points)]
            graph = SimpleNamespace(edges=[SimpleNamespace(left=1, right=2, segments=segments)])
            expected = check.CrossingCheck(graph, 1.45, fine=True).pairs()
            actual = sweep(graph, 1.45, fine=True).pairs()
            self.assertEqual([r[:4] for r in actual], [r[:4] for r in expected])
            np.testing.assert_allclose([r[4] for r in actual], [r[4] for r in expected],
                                       rtol=0., atol=1.e-10)

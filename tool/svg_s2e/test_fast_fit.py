"""Compare the optional native fit with a separate reference module."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import fast_fit
else:
    import fast_fit


def isolated_fit(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("planar_fit.py"))
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: module}):
        spec.loader.exec_module(module)
    return module


class InstallTest(unittest.TestCase):
    def test_unavailable_binary_leaves_reference_engine_intact(self):
        fit = isolated_fit("_fit_fallback")
        original = fit.smooth, fit._corners, fit._span, fit._bezier
        with patch.object(fast_fit, "_library", side_effect=OSError("no compiler")):
            with self.assertWarnsRegex(RuntimeWarning, "no compiler"):
                self.assertFalse(fast_fit.install(fit))
        self.assertEqual((fit.smooth, fit._corners, fit._span, fit._bezier), original)


class FastFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = isolated_fit("_fit_reference")
        cls.native = isolated_fit("_fit_native")
        try:
            fast_fit._library()
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        if not fast_fit.install(cls.native):
            raise AssertionError("Could not load native fit")

    def test_existing_imports_and_calibrated_mode(self):
        engine = isolated_fit("_fit_calibrated")
        fit_edge, original = engine.fit_edge, engine._bezier
        self.assertTrue(fast_fit.install(engine))
        self.assertIs(engine.fit_edge, fit_edge)
        self.assertIsNot(engine._bezier, original)
        self.assertTrue(fast_fit.install(engine, calibrated=True))
        self.assertIs(engine._bezier, original)
        x = np.linspace(0., 8., 180)
        p = np.column_stack([30*x, 40*np.sin(x)])
        before, after = self.reference.fit_edge(p), fit_edge(p)
        self.assertEqual(len(before), len(after))
        for a, b in zip(before, after):
            np.testing.assert_array_equal(a.controls, b.controls)
        self.assertTrue(fast_fit.install(engine))
        self.assertIsNot(engine._bezier, original)

    def test_padding_corner_peaks_and_ties(self):
        square = np.array([[0, 0], [8, 0], [8, 8], [0, 8], [0, 0]], float)
        sides = [np.linspace(a, b, 24, endpoint=False) for a, b in zip(square, square[1:])]
        p = np.vstack(sides)
        for closed in (True, False):
            for samples in (p, p[::-2], p[:4]):
                a = self.reference.smooth(samples, 2., closed)
                b = self.native.smooth(samples, 2., closed)
                np.testing.assert_array_equal(a, b)
                self.assertEqual(self.reference._corners(a, closed, 1., 30.),
                                 self.native._corners(b, closed, 1., 30.))

    def test_rank_deficiency_and_tangent_constraints(self):
        t = np.linspace(0., 1., 40)
        p = np.column_stack((100*t, 60*t*(1-t)))
        for samples in (p, p[::-1], np.ones((8, 2))):
            for left in (None, np.array([1., .6]), np.zeros(2)):
                for right in (None, np.array([-1., .6])):
                    a, dx = self.reference._bezier(samples, 1., left, right)
                    b, dy = self.native._bezier(samples, 1., left, right)
                    self.assertEqual(a is None, b is None)
                    if a:
                        np.testing.assert_allclose(dx, dy, atol=1.e-7)
                        self.assertEqual(a.command(), b.command())

    def test_symmetric_splits_staircases_and_closed_contours(self):
        k = np.arange(17)
        stairs = np.column_stack(((k+1)//2, k//2))
        notch = np.array([(0, 0), (1, 0), (1, -1), (1, -2), (2, -2),
                          (3, -2), (3, -1), (3, 0), (4, 0)])
        x = np.linspace(0., 1., 100)
        wave = np.column_stack((80*x, 30*np.sin(4*np.pi*x)))
        for p in (stairs, notch, wave):
            for points in (p, p[::-1] + 512.):
                for closed in (False, True):
                    kwargs = dict(scale=.46, straight=.45, tol=.61, closed=closed, anchored=True)
                    a = self.reference.fit_edge(points, **kwargs)
                    b = self.native.fit_edge(points, **kwargs)
                    self.assertEqual(self.reference.path_d(a, closed), self.native.path_d(b, closed))


if __name__ == "__main__":
    unittest.main()

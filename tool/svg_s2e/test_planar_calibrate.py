"""Focused regression checks for the local geometry and visibility guards."""
from types import SimpleNamespace
import unittest

import numpy as np

import planar_calibrate as pc


def one_curve(points):
    p = np.asarray(points, dtype=float)
    seg = SimpleNamespace(start=p[0], controls=[p[1], p[2]], end=p[3], arc=None)
    edge = SimpleNamespace(ink=True, segments=[seg])
    return p, pc._shape_guard(SimpleNamespace(edges=[edge]), 1.)


class ShapeGuardTests(unittest.TestCase):
    def test_eye_corner(self):
        p, inspect = one_curve([[87.612, 253.089], [86.807, 257.021],
                                [79.409, 261.057], [75.989, 263.673]])
        self.assertFalse(inspect())
        p[:] = [[85.04, 256.126], [92.889, 251.687], [79.781, 259.758], [78.374, 264.095]]
        self.assertTrue(inspect())
        inspect(repair=True)
        self.assertFalse(inspect())
        t = np.linspace(0., 1., 501)
        q = np.column_stack([(1.-t)**3, 3.*t*(1.-t)**2, 3.*t*t*(1.-t), t**3]) @ p
        self.assertTrue(np.all(np.diff(q[:, 0]) <= 0.))
        self.assertTrue(np.all(np.diff(q[:, 1]) >= 0.))

    def test_interior_derivative_not_just_endpoints(self):
        p, inspect = one_curve([[0, 0], [3, 0], [7, 0], [10, 0]])
        p[1:3, 0] = 14., -4.
        self.assertTrue(inspect())

    def test_existing_nonmonotone_arc_is_allowed(self):
        _, inspect = one_curve([[0, 0], [-3, 4], [5, 8], [10, 9]])
        self.assertFalse(inspect())

    def test_small_disappearance_and_bridge(self):
        ink = np.ones((20, 24), np.float32)
        ink[6:12, 3:10] = 0.
        ink[6:12, 13:20] = 0.
        lost = pc._witnesses(ink, ink.copy())
        self.assertFalse(len(lost(ink)))
        test = ink.copy()
        test[6:12, 3:10] = 1.
        self.assertTrue(len(lost(test)))
        test = ink.copy()
        test[9, 10:13] = 0.
        self.assertTrue(len(lost(test)))
        test[9, 11] = 1.
        self.assertFalse(len(lost(test)))

    def test_spurious_split_inside_one_pigment(self):
        target = np.zeros((24, 24), np.float32)
        ink = target.copy()
        ink[:, 11:13] = 1.
        lost = pc._witnesses(target, ink)
        self.assertFalse(len(lost(target)))


if __name__ == "__main__":
    unittest.main(verbosity=2)

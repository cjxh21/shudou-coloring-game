"""Regression tests for the opt-in, corner-delimited G1 experiment."""
import unittest

import numpy as np

if __package__:
    from . import fast_fit, trial_g1
    from .test_fast_fit import isolated_fit
else:
    import fast_fit
    import trial_g1
    from test_fast_fit import isolated_fit


def wave(periods, amplitude):
    x = np.linspace(0., periods*2*np.pi, 180)
    return np.column_stack([x*14, amplitude*np.sin(x)])


def render(parts):
    t = np.linspace(0., 1., 601)[:, None]
    u = 1-t
    return np.vstack([u**3*s.start + 3*u*u*t*s.controls[0]
                      + 3*u*t*t*s.controls[1] + t**3*s.end for s in parts])


class TrialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = isolated_fit("_trial_test")
        cls.reference = isolated_fit("_trial_baseline")
        trial_g1.install(cls.fit)

    def assert_g1(self, parts):
        self.assertGreaterEqual(len(parts), 2)
        for a, b in zip(parts, parts[1:]):
            np.testing.assert_array_equal(a.end, b.start)
            u, v = a.end-a.controls[1], b.controls[0]-b.start
            self.assertGreater(u @ v, 0.)
            self.assertAlmostEqual(u[0]*v[1], u[1]*v[0], places=9)

    def test_joint_solve_moves_knot_and_changes_tangent(self):
        p = wave(1.2, 20)
        old = self.reference.fit_edge(p)
        new = self.fit.fit_edge(p)
        self.assertEqual(len(new), len(old))
        self.assert_g1(new)
        self.assertGreater(np.linalg.norm(old[0].end-new[0].end), 1e-5)
        a = self.fit.unit(old[0].end-old[0].controls[1])
        b = self.fit.unit(new[0].end-new[0].controls[1])
        self.assertGreater(np.linalg.norm(a-b), 1e-5)

    def test_merge_preserves_error_budget_and_fixed_ends(self):
        p = wave(3, 10)
        before = self.reference.fit_edge(p)
        after = self.fit.fit_edge(p)
        self.assertLess(len(after), len(before))
        self.assert_g1(after)
        np.testing.assert_array_equal(p[[0, -1]], [after[0].start, after[-1].end])
        # Compare with the exact smoothed observations passed to the solver,
        # independently of its correspondences and its parameter updates.
        q = np.vstack([p[0], self.fit.smooth(p, 1.15)[4:-4], p[-1]])
        distances = self.fit.norm(q[:, None, :]-render(after)[None, :, :])
        self.assertLessEqual(distances.min(axis=1).max(), 1.)

    def test_corner_and_anchor_isolation(self):
        rect = np.array([[0, 0], [64, 0], [64, 50], [0, 50], [0, 0]], float)
        square = np.vstack([np.linspace(a, b, 50, endpoint=False)
                            for a, b in zip(rect, rect[1:])])
        for p, closed in [(square, True), (square[:150], False)]:
            old = self.reference.fit_edge(p, closed=closed, anchored=True)
            new = self.fit.fit_edge(p, closed=closed, anchored=True)
            self.assertEqual(self.fit.path_d(new, closed), self.fit.path_d(old, closed))
            np.testing.assert_array_equal(new[0].start, p[0])
            np.testing.assert_array_equal(new[-1].end, p[0 if closed else -1])

    def test_degenerate_fit_and_arc_stay_on_reference(self):
        t = np.linspace(0, 2*np.pi, 120, endpoint=False)
        ellipse = np.column_stack([50*np.cos(t), 20*np.sin(t)])
        for p in (ellipse, np.zeros((8, 2)), wave(1, 10)[:3]):
            old = self.reference.fit_edge(p, closed=True)
            new = self.fit.fit_edge(p, closed=True)
            self.assertEqual(self.fit.path_d(new, True), self.fit.path_d(old, True))

    def test_calibrated_install_is_local_and_idempotent(self):
        fit = isolated_fit("_trial_native")
        fast_fit.install(fit, calibrated=True)
        original, span = fit.fit_edge, fit._span
        self.assertTrue(trial_g1.install(fit))
        installed = fit.fit_edge
        self.assertTrue(trial_g1.install(fit))
        self.assertIs(installed, fit.fit_edge)
        self.assertIs(span, fit._span)
        p = wave(3, 10)
        self.assertLess(len(fit.fit_edge(p)), len(original(p)))


if __name__ == "__main__":
    unittest.main()

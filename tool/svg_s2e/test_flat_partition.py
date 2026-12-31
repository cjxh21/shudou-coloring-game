"""Checks for the flat-color partitioner, independent of any redraw model."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tool.svg_s2e import flat_partition as flat


class PartitionTest(unittest.TestCase):
    def test_solid_images_have_a_single_numbered_region(self):
        for h, w in [(1, 1), (1, 3), (1, 48), (31, 32)]:
            with self.subTest(size=(h, w)):
                rgb = np.full((h, w, 3), [243, 73, 15], np.uint8)
                labels, colors = flat.partition(rgb)
                self.assertEqual(labels.dtype, np.int32)
                self.assertEqual(colors.dtype, np.uint8)
                self.assertEqual(labels.shape, (h, w))
                np.testing.assert_array_equal(labels, 1)
                np.testing.assert_array_equal(colors[labels], rgb)

    def test_thin_glint_and_recess_keep_independent_targets(self):
        rgb = np.zeros((64, 64, 3), np.uint8)
        rgb[:, 32:] = 255
        rgb[20:22, 15:17] = 255
        rgb[30:32, 47:51] = 0
        rgb = rgb[::-1, ::-1]
        labels, colors = flat.partition(rgb, 2)
        np.testing.assert_array_equal(np.unique(labels), [1, 2, 3, 4])
        np.testing.assert_array_equal(colors[labels], rgb)
        one, _ = flat.partition(rgb, 1)
        np.testing.assert_array_equal(one, 1)

    def test_corner_contact_is_not_a_shared_edge(self):
        labels = np.array([[1, 2], [3, 4]], np.int32)
        colors = np.array([[0]*3, [0]*3, [255]*3, [255]*3, [0]*3], np.uint8)
        self.assertEqual(flat.coedges(labels), [(1, 2, 1), (1, 3, 1), (2, 4, 1), (3, 4, 1)])
        result, _ = flat.simplify(labels, colors)
        np.testing.assert_array_equal(result, labels)

    def test_histogram_matches_core_medians_and_ignores_uncertain_rims(self):
        rgb = np.array([[[3, 254, 0], [6, 253, 3], [255, 0, 99], [11, 12, 13]]], np.uint8)
        seeds = np.array([[1, 1, 0, 2]], np.int32)
        colors = flat.pigments(rgb, np.array([[1, 1, 2, 2]], np.int32), seeds)
        np.testing.assert_array_equal(colors, [[0, 0, 0], [4, 254, 2], [11, 12, 13]])

    def test_unusable_inputs_fail_before_native_work(self):
        with patch.object(flat.flat_native, "kernel") as load:
            for rgb in (None, np.empty((0, 2, 3), np.uint8), np.empty((2, 2)),
                        np.empty((3, 4, 4), np.uint8), np.empty((2, 2, 3), np.float32),
                        np.empty((8193, 1, 3), np.uint8),
                        np.broadcast_to(np.uint8(0), (2500, 2500, 3))):
                with self.assertRaises(ValueError):
                    flat.partition(rgb)
            for budget in (0, 65, True, 3.2):
                with self.assertRaises(ValueError):
                    flat.partition(np.zeros((20, 20, 3), np.uint8), budget)
            checker = (np.indices((32, 32)).sum(axis=0) % 2) * 82 + 90
            with self.assertRaisesRegex(ValueError, "No stable"):
                flat.partition(np.repeat(checker[:, :, None], 3, axis=2).astype(np.uint8))
            load.assert_not_called()

    def test_complexity_limit(self):
        rgb = np.zeros((48, 48, 3), np.uint8)
        rgb[24:] = 255
        with patch.object(flat, "MAX_CORES", 1):
            with self.assertRaisesRegex(ValueError, "Too many"):
                flat.partition(rgb)


class PropagationTest(unittest.TestCase):
    def setUp(self):
        self.seeds = np.array([[1, 0, 0, 0, 2]], np.int32)
        self.lab = np.zeros((1, 5, 3), np.float32)

    def test_numpy_tie_order_and_costly_boundary(self):
        with patch.object(flat.flat_native, "kernel", return_value=None):
            np.testing.assert_array_equal(flat._grow(self.lab, self.seeds), [[1, 1, 1, 2, 2]])
            self.lab[0, 1:, 0] = 90
            np.testing.assert_array_equal(flat._grow(self.lab, self.seeds), [[1, 2, 2, 2, 2]])

    def test_failed_native_call_restarts_from_original_seeds(self):
        def fail(codes, *args):
            codes[:] = 99
            return -1

        with patch.object(flat.flat_native, "kernel") as load:
            load.return_value.grow.side_effect = fail
            np.testing.assert_array_equal(flat._grow(self.lab, self.seeds), [[1, 1, 1, 2, 2]])

    def test_work_limit_is_final_in_both_modes(self):
        with patch.object(flat.flat_native, "kernel") as load:
            load.return_value.grow.return_value = -2
            with self.assertRaisesRegex(ValueError, "propagation limit"):
                flat._grow(self.lab, self.seeds)
            load.return_value = None
            with patch.object(flat, "MAX_VISITS", 2):
                with self.assertRaisesRegex(ValueError, "propagation limit"):
                    flat._grow(self.lab, self.seeds)

    def test_native_and_numpy_match_with_ties_and_irregular_costs(self):
        if flat.flat_native.kernel() is None:
            self.skipTest("C++ kernel unavailable")
        rng = np.random.default_rng(333)
        lab = rng.integers(0, 8, size=(91, 103, 3)).astype(np.float32)
        seeds = np.zeros(lab.shape[:2], np.int32)
        seeds[::10, ::8] = np.arange(1, 131).reshape(10, 13)
        for values, cores in [(self.lab, self.seeds), (lab, seeds)]:
            accelerated = flat._grow(values, cores)
            with patch.object(flat.flat_native, "kernel", return_value=None):
                expected = flat._grow(values, cores)
            np.testing.assert_array_equal(accelerated, expected)


if __name__ == "__main__":
    unittest.main()

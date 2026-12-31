"""Offline regressions for heat-guided merging and QA palette alignment."""
import unittest

import numpy as np

from . import fidelity_trace, flat_game, heat_merge
from .compare_heat_merge import align_palette


def dots(height=3, width=2):
    labels = np.ones((128, 374), np.int32)
    for y in range(40, 80, 6):
        for x in range(100, 140, 6):
            labels[y:y+height, x:x+width] = labels.max() + 1
    ink = np.full((labels.max()+1, 3), 28, np.uint8)
    ink[1] = 245
    cold = np.zeros((*labels.shape, 3), np.uint8)
    cold[:, :, 2] = 240
    return labels, ink, cold


class HeatTest(unittest.TestCase):
    def test_same_grid_cold_thins_hot_keeps(self):
        labels, ink, cold = dots()
        hot = cold[:, :, ::-1].copy()
        after, palette, audit = heat_merge.merge(labels, ink, cold)
        self.assertGreater(audit["repetition"], 10)
        self.assertGreater(len(palette), 3)
        self.assertLess(len(palette), len(ink))
        self.assertEqual(set(map(bytes, palette[1:])), set(map(bytes, ink[1:])))
        self.assertEqual(np.count_nonzero((palette[after] != ink[labels]).any(axis=2)),
                         audit["changedPixels"])
        kept, colors, _ = heat_merge.merge(labels, ink, hot)
        np.testing.assert_array_equal(kept, labels)
        np.testing.assert_array_equal(colors, ink)

    def test_sparse_sides_and_corner_contacts(self):
        labels, ink, cold = dots()
        labels[:] = 1
        labels[30:33, 30:32] = 2
        labels[33:36, 32:34] = 3
        result, _, _ = heat_merge.merge(labels, ink[:4], cold)
        np.testing.assert_array_equal(result, labels)

    def test_hot_host_cannot_absorb_cold_perforations(self):
        labels, ink, heat = dots()
        _, _, audit = heat_merge.merge(labels, ink, heat, protect_hot=True)
        self.assertGreater(audit["repetition"], 0)
        heat[10, 10] = (255, 0, 0)
        mask, colors, _ = heat_merge.merge(labels, ink, heat, protect_hot=True)
        np.testing.assert_array_equal(mask, labels)
        np.testing.assert_array_equal(colors, ink)

    def test_cold_ring_cannot_bridge_hot_island_to_equal_background(self):
        labels, ink, heat = dots()
        # A second copy of the ring pigment makes it eligible for removal.
        ink[2] = 216
        labels[55:65, 89:99] = len(ink)
        labels[56:64, 90:98] = len(ink) + 1
        ink = np.vstack((ink, ink[2], ink[1]))
        cold, _, _ = heat_merge.merge(labels, ink, heat, protect_hot=True)
        self.assertEqual(cold[60, 94], cold[0, 0])
        heat[60, 94] = (255, 0, 0)
        mask, colors, audit = heat_merge.merge(labels, ink, heat, protect_hot=True)
        self.assertGreater(audit["repetition"], 0)
        island = mask[60, 94]
        np.testing.assert_array_equal(mask == island, labels == labels[60, 94])
        np.testing.assert_array_equal(colors[island], ink[labels[60, 94]])
        before = fidelity_trace.trace(labels, ink)
        after = fidelity_trace.trace(mask, colors)
        self.assertEqual({p["id"]: p["hex"] for p in before["palette"]},
                         {p["id"]: p["hex"] for p in after["palette"]})

    def test_hot_protection_requires_heat_and_disallows_recovery(self):
        labels, ink, heat = dots()
        with self.assertRaisesRegex(ValueError, "heat map"):
            heat_merge.merge(labels, ink, None, protect_hot=True)
        with self.assertRaisesRegex(ValueError, "RGB"):
            heat_merge.merge(labels, ink, heat, protect_hot=True, rgb=ink[labels])

    def test_dense_texture_requires_cold_repeated_marks(self):
        labels = np.ones((100, 374), np.int32)
        for i in range(144):
            x, y = 80 + 3 * (i % 12), 30 + 3 * (i // 12)
            labels[y:y+2, x:x+2] = i + 2
        ink = np.full((146, 3), 110, np.uint8)
        ink[1] = 220
        # Two rare accents are eligible by area and share a swatch, but
        # have too few similar marks to be considered repeating texture.
        ink[2:4] = (210, 160, 155)
        cold = np.zeros((*labels.shape, 3), np.uint8)
        cold[:, :, 2] = 255
        mask, colors, audit = heat_merge.merge(labels, ink, cold, protect_hot=True, texture_only=True)
        self.assertGreater(audit["texture"], 50)
        self.assertEqual(set(map(bytes, colors[1:])), set(map(bytes, ink[1:])))
        np.testing.assert_array_equal(colors[mask[30, [80, 83]]], ink[2:4])
        kept, _, _ = heat_merge.merge(labels, ink, cold[:, :, ::-1], protect_hot=True, texture_only=True)
        np.testing.assert_array_equal(kept, labels)
        sparse, colors, cold = dots()
        same, _, _ = heat_merge.merge(sparse, colors, cold, protect_hot=True, texture_only=True)
        np.testing.assert_array_equal(same, sparse)

    def test_palette_last_instance_not_removed_in_crowded_area(self):
        labels, ink, cold = dots()
        ink[2:, :] = 234
        ink[3] = 230
        result, colors, audit = heat_merge.merge(labels, ink, cold)
        self.assertIn(bytes(ink[3]), set(map(bytes, colors)))
        self.assertEqual(bytes(colors[result[40, 106]]), bytes(ink[3]))
        self.assertGreater(audit["changedPixels"], 0)

    def test_weak_colors_merge_on_shared_sides_only(self):
        # Larger than the perforation cutoff, so only the weak-edge rule applies.
        labels, ink, cold = dots(4, 4)
        ink[2::2] = 235
        mask, colors, counts = heat_merge.merge(labels, ink, cold)
        self.assertGreater(counts["nearColor"], 0)
        self.assertFalse(any(np.array_equal(colors[i], colors[j])
                             for i, j, _ in heat_merge.flat_partition.coedges(mask)))
        self.assertTrue(np.all(mask > 0))

    def test_recover_only_observed_highlight_without_palette_growth(self):
        labels = np.ones((100, 374), np.int32)
        labels[:, 240:] = 2
        ink = np.array([[0]*3, [32]*3, [245]*3], np.uint8)
        img = ink[labels]
        img[30:34, 40:44] = 246
        heat = np.zeros_like(img)
        heat[:, :, 0] = 255
        result, colors, info = heat_merge.merge(labels, ink, heat, rgb=img)
        self.assertEqual(info["recovered"], 1)
        self.assertNotEqual(result[31, 41], result[31, 300])
        np.testing.assert_array_equal(colors[result[31, 41]], ink[2])
        cold, _, _ = heat_merge.merge(labels, ink, heat[:, :, ::-1], rgb=img)
        np.testing.assert_array_equal(cold, labels)

    def test_misaligned_map_rejected(self):
        labels, ink, cold = dots()
        with self.assertRaisesRegex(ValueError, "aligned"):
            heat_merge.merge(labels, ink, cold[:, :130])

    def test_qa_color_numbers_are_stable_when_dominant_area_flips(self):
        labels = np.ones((160, 160), np.int32)
        labels[:, 120:] = 2
        inks = np.array([[0]*3, [210, 50, 50], [60, 40, 150]], np.uint8)
        base = flat_game.trace(labels, inks)
        labels[:, 35:] = 2
        result = flat_game.trace(labels, inks)
        self.assertNotEqual(result["palette"][0]["hex"], base["palette"][0]["hex"])
        align_palette(result, base)
        self.assertEqual([p["hex"] for p in base["palette"]], [p["hex"] for p in result["palette"]])
        self.assertNotEqual(result["id"], base["id"])


if __name__ == "__main__":
    unittest.main()

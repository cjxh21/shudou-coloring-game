"""Synthetic regressions for local contrast and actual side removal."""
import unittest
from xml.etree import ElementTree as ET

import numpy as np

from . import fidelity_trace, flat_partition, relative_partition as rel


class RelativePartitionTest(unittest.TestCase):
    def test_game_numbering_orders_by_area_without_recoloring(self):
        labels = np.ones((36, 60), np.int32)
        labels[:, 5:42] = 2
        labels[:, 42:] = 3
        colors = np.uint8([[255, 255, 255], [12, 18, 25], [138, 69, 34], [12, 18, 25]])
        trial = fidelity_trace.trace(labels, colors)
        game = fidelity_trace.trace(labels, colors, game_budget=2)
        self.assertEqual([c["hex"] for c in game["palette"]], ["#8A4522", "#0C1219"])
        self.assertEqual(len(game["regions"]), 3)
        self.assertEqual(game["palette"][1]["count"], 2)
        def geometry(level):
            return [(el.get("d"), el.get("fill")) for el in
                    ET.fromstring(level["svg"]).findall(".//*[@data-region-idx]")]
        self.assertEqual(geometry(trial), geometry(game))
        with self.assertRaisesRegex(ValueError, "Apply the game palette"):
            fidelity_trace.trace(labels, colors, game_budget=1)

    def test_local_contrast_changes_the_decision(self):
        labels = np.ones((24, 24), np.int32)
        labels[:, 12:] = 2
        labels[10:13, 10:12] = 3
        # Same small strip of gray against the same left neighbor. A strong
        # contrast on its other side makes that internal step insignificant.
        for right, count in ((139, 3), (245, 2)):
            ramp = np.uint8([0, 60, right, 98])
            rgb = np.repeat(ramp[labels, None], 3, axis=2)
            result, _ = rel.local(rgb, labels)
            self.assertEqual(result.max(), count)
            self.assertEqual(result[10, 11] == result[10, 9], count == 2)

    def test_low_chroma_sclera_can_be_darker_than_skin(self):
        labels = np.ones((32, 48), np.int32)
        labels[10:18, 12:25] = 2
        labels[14:17, 20:23] = 3
        labels[12:15, 25:27] = 4
        labels[13:16, 10:12] = 5
        rgb = np.uint8([[0, 0, 0], [253, 207, 173], [42, 29, 24],
                        [65, 45, 40], [206, 199, 194], [207, 200, 194]])[labels]
        local, colors = rel.local(rgb, labels)
        final, palette = rel.palette(local, colors, 3)
        for mask in (local, final):
            self.assertEqual(mask[11, 13], mask[15, 21])
            for k in (4, 5):
                np.testing.assert_array_equal(mask == mask[labels == k][0], labels == k)
        level = fidelity_trace.trace(final, palette)
        self.assertEqual(len(level["regions"]), 4)
        self.assertEqual(len(level["palette"]), 3)
        self.assertEqual(level["meta"]["crossings"], 0)
        self.assertEqual(level["meta"]["excludedRegionIds"], [])
        self.assertEqual(level["autoRegions"], [])

    def test_quantization_removes_shared_edges_not_diagonals(self):
        labels = np.int32([[1, 2, 3], [4, 4, 5]])
        colors = np.uint8([[255, 255, 255], [10, 24, 20], [19, 20, 27],
                           [245, 230, 201], [237, 229, 202], [9, 26, 22]])
        mask, palette = rel.palette(labels, colors, 2)
        self.assertEqual(mask[0, 0], mask[0, 1])
        self.assertNotEqual(mask[0, 1], mask[1, 2])
        self.assertEqual(mask.max(), 4)
        for a, b, _ in flat_partition.coedges(mask):
            self.assertFalse(np.array_equal(palette[a], palette[b]))
        again, _ = rel.palette(labels, colors, 1)
        np.testing.assert_array_equal(again, 1)
        for budget in (0, True, 65):
            with self.assertRaises(ValueError):
                rel.palette(labels, colors, budget)

    def test_one_color_and_high_contrast_stroke(self):
        labels = np.ones((40, 50), np.int32)
        rgb = np.full((40, 50, 3), 240, np.uint8)
        simple = rel.palette(*rel.local(rgb, labels))
        np.testing.assert_array_equal(simple[1][simple[0]], rgb)
        labels[:, 16] = 2
        labels[:, 17:] = 3
        rgb[:, 16] = 24
        final, _ = rel.palette(*rel.local(rgb, labels))
        np.testing.assert_array_equal(final, labels)


if __name__ == "__main__":
    unittest.main()

"""Keep missing reference whites separate from losses during SVG conversion."""

import unittest

import numpy as np

from .compare_limited import _eyes
from .relative_eyes import _eye_score


class EyeReferenceTest(unittest.TestCase):
    def setUp(self):
        self.source = np.full((10, 20, 3), (211, 146, 83), dtype=np.uint8)
        self.source[4:7, 8:13] = 30

    def score(self, rendered, left=None, right=None):
        return _eye_score(self.source, rendered, (2, 2, 18, 9),
                          ((10, 5), left, right), report_white=True)

    def test_shaded_glasses_have_no_white_reference(self):
        score = self.score(self.source)
        self.assertEqual((score["darkKept"], score["whiteMissingSource"]), (1, 2))
        self.assertEqual((score["whiteTotal"], score["whiteLost"]), (0, 0))
        self.assertIsNone(score["sourceWhiteConnected"])
        self.assertIsNone(score["points"][1]["kept"])

    def test_only_measurable_losses_get_a_marker(self):
        target = self.source.copy()
        self.source[5, 6] = 240
        score = self.score(target, (6, 5))
        self.assertEqual((score["whiteTotal"], score["whiteLost"]), (1, 1))
        self.assertEqual(score["whiteMissingSource"], 1)
        entry = {}
        _eyes(entry, {**score, "eyes": [score]})
        self.assertEqual(entry["eyeMisses"], [(6, 5)])

    def test_sclera_bridge_keeps_both_points_but_joins_regions(self):
        self.source[5, [6, 14]] = 255
        target = self.source.copy()
        target[3:6, [6, 14]] = 255
        target[3, 6:15] = 255
        score = self.score(target, (6, 5), (14, 5))
        self.assertEqual(score["whiteKept"], 2)
        self.assertFalse(score["sourceWhiteConnected"])
        self.assertTrue(score["renderedWhiteConnected"])

    def test_incorrect_reference_is_not_silently_skipped(self):
        with self.assertRaisesRegex(ValueError, "Invalid white reference"):
            self.score(self.source, (5, 4))

"""Regression checks for the independent redraw-to-game comparison."""

import unittest

import numpy as np

if __package__:
    from .measure_fidelity import measure, measure_regions
else:
    from measure_fidelity import measure, measure_regions


def svg(body=""):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 768 80">{body}</svg>'


def split(x):
    return svg(f'<rect width="{x}" height="80"/>')


class FidelityTest(unittest.TestCase):
    def setUp(self):
        self.blank = np.full((80, 768, 3), 255, np.uint8)
        self.source = self.blank.copy()
        self.source[:, :320] = 0

    def test_rgb_order_and_white_background(self):
        red = self.blank.copy()
        red[:] = (255, 0, 0)
        filled = svg('<rect width="768" height="80" fill="red"/>')
        self.assertEqual(measure(red, filled), {
            "edgeRecall": 100.0, "edgePrecision": 100.0, "rgbMae": 0.0,
        })
        self.assertEqual(measure(red, svg())["rgbMae"], 170.0)

    def test_missing_and_spurious_edges_are_different(self):
        missing = measure(self.source, svg())
        extra = measure(self.blank, split(320))
        self.assertEqual((missing["edgeRecall"], missing["edgePrecision"]), (0, 100))
        self.assertEqual((extra["edgeRecall"], extra["edgePrecision"]), (100, 0))

    def test_two_pixels_inclusive_at_standard_width(self):
        for scale in (1, 2):
            image = self.source.repeat(scale, axis=0).repeat(scale, axis=1)
            for shift, score in [(0, 100), (2, 100), (3, 0)]:
                with self.subTest(scale=scale, shift=shift):
                    result = measure(image, split(320 + shift))
                    self.assertEqual(result["edgeRecall"], score)
                    self.assertEqual(result["edgePrecision"], score)
                    self.assertAlmostEqual(result["rgbMae"], 255 * shift / 768)
                    self.assertTrue(all(type(v) is float for v in result.values()))

    def test_extra_stripe_affects_only_precision(self):
        stripe = svg('<rect width="320" height="80"/>'
                     '<rect x="380" width="20" height="80"/>')
        result = measure(self.source, stripe)
        self.assertEqual(result["edgeRecall"], 100)
        self.assertAlmostEqual(result["edgePrecision"], 100 / 3)

    def test_local_scores_match_across_box_boundaries(self):
        boxes = {"full": (0, 0, 768, 80), "left": (0, 0, 320, 80)}
        scores = measure_regions(self.source, split(322), boxes)
        self.assertEqual(scores["full"], measure(self.source, split(322)))
        self.assertEqual(scores["left"]["edgeRecall"], 100)
        self.assertEqual(scores["left"]["rgbMae"], 0)
        lost = measure_regions(self.source, split(323), boxes)
        self.assertEqual(lost["left"]["edgeRecall"], 0)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            measure(self.source.astype(float), svg())
        with self.assertRaises(ValueError):
            measure_regions(self.source, svg(), {"bad": (0, 0, 769, 80)})


if __name__ == "__main__":
    unittest.main()

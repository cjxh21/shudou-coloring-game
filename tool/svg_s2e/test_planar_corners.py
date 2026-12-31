"""Corner support checks on the pen path, independent of the final colour."""
from pathlib import Path
import unittest

import cairosvg
import cv2
import numpy as np

from planar_svg import prepare


BENCH = Path(__file__).with_name("roundtrip_bench")/"track_b"


class CornerEvidenceTests(unittest.TestCase):
    def test_round_tips_have_ink_support_in_both_directions(self):
        for number, x, y in ((16, 268, 201), (26, 425, 328)):
            with self.subTest(case=number):
                path = next((BENCH/"png_512").glob(f"b{number:02}_*.png"))
                rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                drawing = prepare(rgb)
                expected = cv2.resize(np.uint8(rgb.max(2) <= 90), (2048, 2048),
                                      interpolation=cv2.INTER_NEAREST)
                roi = np.s_[4*(y-8):4*(y+9), 4*(x-9):4*(x+9)]
                for mode in ("fixed", "scaled"):
                    options = dict(stroke_width=1.6) if mode == "fixed" else {}
                    svg, _ = drawing.export(stroke_mode=mode, **options)
                    raster = cairosvg.svg2png(bytestring=svg.encode(), output_width=2048)
                    actual = cv2.imdecode(np.frombuffer(raster, np.uint8), cv2.IMREAD_COLOR)
                    actual = np.uint8(actual.max(2) < 30)
                    for a, b in ((expected, actual), (actual, expected)):
                        gap = cv2.distanceTransform(1-a, cv2.DIST_L2, 5)
                        distances = gap[roi][b[roi] > 0]/4
                        self.assertGreater(len(distances), 50)
                        self.assertLess(distances.max(), 2.0, (number, mode))


if __name__ == "__main__":
    unittest.main()

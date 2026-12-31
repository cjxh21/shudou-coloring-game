"""Synthetic structure regressions for the offline fidelity pipeline."""
import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from . import fidelity_partition as fp, fidelity_trace, measure_fidelity


class TestFidelity(unittest.TestCase):
    def assert_connected(self, labels):
        self.assertEqual(labels.dtype, np.int32)
        np.testing.assert_array_equal(np.unique(labels), np.arange(1, labels.max()+1))
        for i in range(1, labels.max()+1):
            self.assertEqual(cv2.connectedComponents((labels == i).astype(np.uint8),
                                                     connectivity=4)[0], 2)

    def test_glint_and_thin_streak(self):
        rgb = np.full((72, 100, 3), 32, np.uint8)
        rgb[22, 35] = 196
        rgb[52, 23:61] = 166
        labels, colors = fp.partition(rgb)
        self.assert_connected(labels)
        self.assertNotEqual(labels[22, 35], labels[22, 34])
        self.assertGreater(colors[labels[22, 35], 0], 180)
        self.assertNotEqual(labels[52, 24], labels[51, 24])
        level = fidelity_trace.trace(labels, colors)
        self.assertEqual(level["meta"]["excludedRegionIds"], [])
        self.assertEqual(len(level["regions"]), labels.max())
        self.assertEqual(level["meta"]["crossings"], 0)
        paths = ET.fromstring(level["svg"]).findall(".//*[@data-region-idx]")
        self.assertTrue(all(p.get("d").endswith("Z") for p in paths))
        self.assertNotIn("<image", level["svg"])

    def test_cold_join_does_not_reach_warm_neighbors(self):
        # The close tones are small enough to merge with either neighbor.
        labels = (np.arange(100)[None, :] // 5 + 1).repeat(32, 0).astype(np.int32)
        rgb = np.repeat((100 + 5*(labels % 2))[:, :, None], 3, 2).astype(np.uint8)
        heat = np.full_like(rgb, [0, 0, 255])
        heat[:, :50] = [255, 0, 0]
        ids, colors, audit = fp.simplify(rgb, labels, heat)
        self.assert_connected(ids)
        self.assertGreater(audit["absorbedCold"], 0)
        self.assertGreaterEqual(audit["hot"], 10)
        self.assertEqual(len(colors), 1+ids.max())
        for k in range(1, 11):
            np.testing.assert_array_equal(ids == ids[labels == k][0], labels == k)
        again, _, _ = fp.simplify(rgb, labels, np.full_like(rgb, [255, 0, 0]))
        np.testing.assert_array_equal(again, labels)

    def test_constant_and_diagonal(self):
        rgb = np.full((48, 64, 3), [39, 141, 193], np.uint8)
        labels, colors = fp.partition(rgb)
        np.testing.assert_array_equal(labels, 1)
        np.testing.assert_array_equal(colors[labels], rgb)
        rgb[:24, :32] = 12
        rgb[24:, 32:] = 12
        labels, colors = fp.partition(rgb)
        self.assert_connected(labels)
        self.assertNotEqual(labels[2, 2], labels[-2, -2])
        self.assertEqual(labels.max(), 4)

    def test_svg_roundtrip_with_narrow_lens(self):
        # A new independent test shape. Only its raster is sent to partition().
        import cairosvg
        source = """<svg width="384" height="264" xmlns="http://www.w3.org/2000/svg">
            <rect width="384" height="264" fill="#eed4ab"/>
            <path d="M30 120 Q186 10 354 120 Q186 230 30 120Z" fill="#fff"/>
            <circle cx="190" cy="121" r="54" fill="#268dca"/>
            <circle cx="190" cy="121" r="32" fill="#272840"/>
            <circle cx="170" cy="107" r="8" fill="#fafaff"/>
            <path d="M75 62 Q185 0 280 46 Q185 8 75 62 Z" fill="#261f11"/>
        </svg>"""
        data = np.frombuffer(cairosvg.svg2png(bytestring=source.encode()), np.uint8)
        rgb = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        labels, colors = fp.partition(rgb)
        self.assert_connected(labels)
        level = fidelity_trace.trace(labels, colors)
        result = measure_fidelity.measure(rgb, level["svg"])
        self.assertEqual(level["meta"]["excludedRegionIds"], [])
        self.assertGreater(result["edgeRecall"], 90.)
        self.assertGreater(result["edgePrecision"], 90.)

    def test_wrong_scale_map_and_bad_labels(self):
        rgb = np.zeros((24, 48, 3), np.uint8)
        labels, _ = fp.partition(rgb)
        with self.assertRaises(ValueError):
            fp.simplify(rgb, labels, rgb[:, :12])
        with self.assertRaises(ValueError):
            fp.simplify(rgb, 2 * labels, rgb)
        with self.assertRaises(ValueError):
            fp.partition(rgb.astype(np.float32))


if __name__ == "__main__":
    unittest.main()

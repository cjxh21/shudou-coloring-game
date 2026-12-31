"""Exercise the eye checks with visually wrong but geometrically plausible exports."""

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import eye_quality as quality
from roundtrip_svg_engine import vectorize_track_b


class EyeQualityTest(unittest.TestCase):
    def check_altered(self, root, metric):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "eye.svg"
            root.write(out, encoding="utf-8")
            values = quality.measure(out)
        self.assertGreater(values[metric], quality.LIMITS[metric])

    def test_identity(self):
        values = quality.measure(quality.GT)
        self.assertEqual(values, {key: 0 for key in quality.LIMITS})

    def test_reconstruct_from_pixels_preserves_brow_crease_and_glints(self):
        source = quality.GT.parent.parent / "png_512" / quality.GT.with_suffix(".png").name
        svg, _ = vectorize_track_b(source, stroke_mode="scaled")
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "eye.svg"
            out.write_text(svg, encoding="utf-8")
            values = quality.measure(out)
        for key, limit in quality.LIMITS.items():
            with self.subTest(metric=key):
                self.assertLessEqual(values[key], limit)

    def test_unwanted_stroke_inside_iris(self):
        tree = ET.parse(quality.GT)
        ET.SubElement(tree.getroot(), "{http://www.w3.org/2000/svg}path", {
            "d": "M248 222 L279 236", "fill": "none",
            "stroke": "#000000", "stroke-width": "3",
        })
        self.check_altered(tree, "extra_ink_max_px")

    def test_crease_with_nearly_zero_width(self):
        tree = ET.parse(quality.GT)
        crease = tree.find("./{*}path[@fill='none']")
        crease.set("stroke-width", "0.01")
        self.check_altered(tree, "missing_ink_max_px")

    def test_short_dent_where_lid_meets_iris(self):
        tree = ET.parse(quality.GT)
        ET.SubElement(tree.getroot(), "{http://www.w3.org/2000/svg}path", {
            "d": "M227 199.3 Q231 198.6 232 201", "fill": "none",
            "stroke": "#000000", "stroke-width": "3",
        })
        self.check_altered(tree, "lid_iris_max")

    def test_local_cap_intrusion_into_glint(self):
        tree = ET.parse(quality.GT)
        ET.SubElement(tree.getroot(), "{http://www.w3.org/2000/svg}path", {
            "d": "M232 250 L232 247.4", "fill": "none",
            "stroke": "#000000", "stroke-width": "1.5", "stroke-linecap": "round",
        })
        self.check_altered(tree, "glint_intrusion")


if __name__ == "__main__":
    unittest.main()

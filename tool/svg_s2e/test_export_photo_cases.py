"""Regression tests for the staged photo export and fixed-pen area probe."""
import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

import export_photo_cases as photos
from roundtrip_diagnostics import geometry_cost


class PhotoMetricsTest(unittest.TestCase):
    def test_visible_area_after_fixed_pen_and_occlusion(self):
        # At half size, id 9 is exactly 10 px², id 5 is 9 px². The pen
        # shrinks id 90000 below 10 and completely hides the 1 px stripe.
        svg = """<svg xmlns="http://www.w3.org/2000/svg" width="780" height="1560"
                      viewBox="0 0 780 1560">
            <rect width="780" height="1560" fill="white"/>
            <g id="fills">
              <rect data-region-idx="0" x="9" y="1000" width="2" height="50" fill="#aabbcc"/>
              <rect data-region-idx="90000" x="100" y="1000" width="6" height="8" fill="#ddffee"/>
              <rect data-region-idx="0005" x="200" y="1000" width="4.5" height="8" fill="#AABBCC"/>
              <rect data-region-idx="11" x="300" y="1000" width="10" height="4" fill="#112233"/>
              <rect data-region-idx="9" x="300" y="1000" width="10" height="4" fill="#aabbcc"/>
            </g>
            <g id="ink" fill="none" stroke="#111113">
              <path d="M10 980 V1100 M100 980 V1100" stroke-width="1.6"
                    vector-effect="non-scaling-stroke"/>
            </g>
        </svg>"""
        self.assertEqual(photos.metrics(svg), dict(
            regions=5, segments=22, colors=3, tiny=4, width=780, height=1560,
            tinyIds=[0, 5, 11, 90000], invisibleIds=[0, 11],
        ))

    def test_no_paintable_region_is_still_reported(self):
        svg = '<svg width="390" height="120"><g id="fills"/><g id="ink"/></svg>'
        self.assertEqual(photos.metrics(svg), dict(
            regions=0, segments=0, colors=0, tiny=0, width=390, height=120,
            tinyIds=[], invisibleIds=[],
        ))

    def test_matches_existing_h3_arguments(self):
        import deploy_roundtrip_h3
        png = Path("redraw.png")
        with patch.object(deploy_roundtrip_h3.rte, "vectorize_track_b") as call:
            deploy_roundtrip_h3.vectorize_h3_two_layer(png)
            call.assert_called_once_with(png, **photos.H3)


class PhotoExportTest(unittest.TestCase):
    def setUp(self):
        lab = photos.ROOT / "outputs/photo_export_lab"
        lab.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=lab)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.out = self.folder / "stage"
        self.samples = []
        for stem, ext in (("p01", "jpg"), ("p02", "png")):
            original = f"{stem}_original.{ext}"
            Image.new("RGB", (60, 40), "#445566").save(self.folder / original)
            self.samples.append(dict(
                id=stem, title="测试", category="test", credit="fixture",
                source="https://example.org/image", original=original,
                redraw=f"{stem}_redraw.png", localNotes="never export",
            ))
        self._manifest()
        self._draw("p01", "#b64231")

    def _manifest(self):
        (self.folder / "photos.json").write_text(
            json.dumps(dict(samples=self.samples)), encoding="utf-8")

    def _draw(self, stem, color):
        image = Image.new("RGB", (240, 160), "white")
        draw = ImageDraw.Draw(image)
        draw.ellipse((30, 20, 150, 140), fill=color, outline="#111113", width=4)
        draw.rectangle((170, 15, 225, 90), fill="#74ae77", outline="#111113", width=4)
        image.save(self.folder / f"{stem}_redraw.png")

    def _run(self, *flags, success=True):
        result = subprocess.run(
            [sys.executable, "-B", photos.__file__, "--input", self.folder, "--out", self.out, *flags],
            capture_output=True, text=True, encoding="utf-8", timeout=90,
        )
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result.stdout if success else result.stderr

    def test_cli_partial_then_complete_batch_and_cache(self):
        self.assertIn("p02_redraw.png", self._run(success=False))
        self.assertFalse(self.out.exists())
        self.assertIn("p02: waiting", self._run("--available"))
        manifest = self.out / "photos.json"
        self.assertEqual(len(json.loads(manifest.read_bytes())["samples"]), 1)
        first_svg = (self.out / "p01.svg").read_bytes()

        self._draw("p02", "#4055c3")
        self.samples[0]["title"] = "改名"
        self._manifest()
        Image.new("RGB", (90, 70), "black").save(self.folder / "p01_original.jpg")
        log = self._run()
        self.assertIn("p01: cached", log)
        self.assertIn("p02: 74958cb profile=h3", log)
        data = json.loads(manifest.read_bytes())
        self.assertEqual(data["engine"], "74958cb")
        self.assertEqual([row["id"] for row in data["samples"]], ["p01", "p02"])
        self.assertEqual(data["samples"][0]["title"], "改名")
        self.assertEqual((self.out / "p01.svg").read_bytes(), first_svg)
        self.assertNotIn("localNotes", manifest.read_text(encoding="utf-8"))
        expected = {"photos.json"}
        for row, src in zip(data["samples"], self.samples):
            for field in ("original", "redraw"):
                name = src[field]
                self.assertEqual(row[field], f"/qa/{name}")
                self.assertEqual((self.out / name).read_bytes(), (self.folder / name).read_bytes())
                expected.add(name)
            name = row["id"] + ".svg"
            expected.add(name)
            self.assertEqual(row["svg"], f"/qa/{name}")
            svg = (self.out / name).read_bytes()
            self.assertEqual((row["width"], row["height"]), (240, 160))
            self.assertEqual(row["segments"], geometry_cost(svg)[0])
            self.assertEqual(row["tiny"], len(row["tinyIds"]))
            self.assertTrue(set(row["invisibleIds"]) <= set(row["tinyIds"]))
            self.assertGreaterEqual(row["regions"], 2)
            ink = ET.fromstring(svg).find("./*[@id='ink']")
            self.assertGreater(len(ink), 0)
            for path in ink:
                self.assertEqual(path.get("vector-effect"), "non-scaling-stroke")
                self.assertEqual(path.get("stroke-width"), "1.6")
                self.assertEqual(path.get("stroke"), "#111113")
        self.assertEqual({path.name for path in self.out.iterdir()}, expected)

        self._draw("p01", "#f0aa11")
        second_svg = (self.out / "p02.svg").read_bytes()
        (self.out / "p02.svg").write_text("corrupt")
        self.assertEqual(self._run().count(": 74958cb profile=h3"), 2)
        self.assertNotEqual((self.out / "p01.svg").read_bytes(), first_svg)
        self.assertEqual((self.out / "p02.svg").read_bytes(), second_svg)

    def test_available_cannot_hide_invalid_data(self):
        for field, bad in (("redraw", "../other.png"), ("source", "http://example.org"),
                           ("original", "C:\\private.jpg"), ("id", "p01")):
            with self.subTest(field=field), patch.dict(self.samples[1], {field: bad}):
                self._manifest()
                with self.assertRaises(ValueError):
                    list(photos._inputs(self.folder, available=True))

    def test_modified_snapshot_rejected_before_import(self):
        photos.snapshot_from_git(self.folder)
        checklist = self.folder / "engine.sha256"
        self.assertEqual(photos._sha(checklist.read_bytes()), photos.MANIFEST_SHA256)
        (self.folder / "engine/centerline_svg.py").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "centerline_svg.py"):
            photos.load_engine(self.folder)
        checklist.write_text("74958cb\n")
        with self.assertRaisesRegex(ValueError, "engine.sha256"):
            photos.load_engine(self.folder)


if __name__ == "__main__":
    unittest.main()

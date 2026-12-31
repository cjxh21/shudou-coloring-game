"""Offline density metric and complete cached-game export regressions."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

if __package__:
    from . import export_density_cases as density
else:
    import export_density_cases as density


class PeakTest(unittest.TestCase):
    def test_closed_edges_duplicate_anchors_and_scale(self):
        points = [
            dict(x=10, y=10, r=1, colorId=9),
            dict(x=10, y=10, r=1, colorId=10),
            dict(x=106, y=106, r=1, colorId=10),
            dict(x=106.001, y=106, r=1, colorId=10),
        ]
        self.assertEqual(density.peak_window(points, 748, 1122),
                         dict(n=3, left=5, top=5, side=48, width=374, height=561, missing12=0))

    def test_label_threshold_depends_on_digits_and_canvas_edge(self):
        points = [dict(x=373, y=499, r=5 / 12, colorId=c) for c in (1, 11)]
        self.assertEqual(density.peak_window(points, 374, 500),
                         dict(n=2, left=326, top=452, side=48, width=374, height=500, missing12=1))
        self.assertEqual(density.peak_window([], 374, 500)["n"], 0)


class ExportTest(unittest.TestCase):
    def setUp(self):
        build = Path(__file__).resolve().parents[2] / "build"
        build.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=build)
        self.addCleanup(temp.cleanup)
        self.old = Path(temp.name)
        self.new = self.old / "seedream5"
        self.new.mkdir()
        self.out = self.old / "stage"
        level = dict(
            width=374, height=500, svg='<svg width="374" height="500"><g id="fills"/></svg>',
            regions=[dict(id=i, x=20, y=30, r=1, colorId=1, extra="private") for i in (5, 17)],
            autoRegions=[17], palette=[dict(id=1)],
            meta=dict(sharedSegments=8, request="private"), sourceSvg="private",
        )
        for name, _, _ in density.CASES:
            (self.new / f"{name}.json").write_text(json.dumps(level))
            (self.old / f"{name}.json").write_text(json.dumps(level))
            Image.new("RGB", (374, 500)).save(self.new / f"{name}_flat.png")
        for name in ("guochao_alt", "guochao_gpt"):
            (self.old / f"{name}.json").write_text(json.dumps(level))
        for filename in ("dog.request", "dog.meta", "dog_original.jpg", "other.svg"):
            (self.new / filename).write_bytes(b"private")

    def test_cli_exports_only_results_and_defaults_to_flower_portrait(self):
        subprocess.run([sys.executable, "-B", density.__file__, "--new", self.new,
                        "--old", self.old, "--out", self.out], capture_output=True, check=True)
        manifest = json.loads((self.out / "density.json").read_bytes())
        self.assertEqual(len(manifest["samples"]), 5)
        portrait = manifest["samples"][0]
        self.assertEqual(portrait["original"], "/qa/density_guochao_gpt_old.svg")
        self.assertEqual([b["label"] for b in portrait["baselines"]], ["花影", "折扇", "简约"])
        files = {"density.json"}
        for item in manifest["samples"]:
            self.assertEqual(item["regions"], 1)
            self.assertEqual(item["peak"]["n"], 1)
            self.assertEqual(item["autoIds"], [17])
            self.assertEqual(item["points"], [dict(id=5, x=20, y=30, r=1, colorId=1)])
            self.assertEqual(item["original"], item["baselines"][0]["svg"])
            for path in [item["svg"], item["redraw"], *(b["svg"] for b in item["baselines"])]:
                self.assertTrue(path.startswith("/qa/density_"))
                files.add(path.removeprefix("/qa/"))
        self.assertEqual(len(files), 18)
        self.assertEqual({p.name for p in self.out.iterdir()}, files)
        for path in self.out.iterdir():
            self.assertNotIn(b"private", path.read_bytes())
        with self.assertRaises(FileExistsError):
            density.export_cases(self.new, self.old, self.out)

    def test_unsafe_svg_prevents_partial_export(self):
        path = self.new / "cat_old.json"
        data = json.loads(path.read_bytes())
        data["svg"] = '<svg><image href="private"/></svg>'
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "SVG"):
            density.export_cases(self.new, self.old, self.out)
        self.assertFalse(self.out.exists())

    def test_maps_use_normalized_anchor_and_export_only_authorized_results(self):
        maps = self.old / "maps"
        for mode in ("mask", "heat", "gray"):
            (maps / mode).mkdir(parents=True)
        (maps / "mask/prompt.txt").write_bytes(b"private")
        for name, _, _ in density.CASES + density.EXTRAS:
            if name in ("jumping_cat", "two_cats"):
                (self.old / f"{name}.json").write_bytes((self.new / "dog.json").read_bytes())
                (self.old / f"{name}_flat.png").write_bytes((self.new / "dog_flat.png").read_bytes())
                (self.old / f"{name}_original.png").write_bytes(b"private")
            for mode in ("mask", "heat"):
                img = Image.new("RGB", (384, 512))
                img.putpixel((20, 30), (240, 35, 35))
                img.save(maps / mode / f"{name}.png")
        Image.new("RGB", (384, 512)).save(maps / "gray/dog.png")
        result = density.export_cases(self.new, self.old, self.out, maps)
        self.assertEqual(len(result["samples"]), 7)
        self.assertEqual(len(result["samples"][3]["importance"]), 3)
        cat = result["samples"][-1]
        self.assertEqual(cat["baselines"], [])
        self.assertEqual(cat["original"], "/qa/density_two_cats_heat.png")
        self.assertIn("1 / 1", cat["importance"][0]["legend"])
        for path in self.out.iterdir():
            self.assertNotIn(b"private", path.read_bytes())
        Image.new("RGB", (32, 32)).save(maps / "mask/dog.png")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            density.export_cases(self.new, self.old, self.old / "bad", maps)


if __name__ == "__main__":
    unittest.main()

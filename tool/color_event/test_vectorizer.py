"""Unit & contract tests for the pluggable Level v2 vectorizer."""
import json
import os
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import vectorizer
else:
    import vectorizer


def _picture(paths, ink=None):
    ink_tag = "" if ink is None else f'<g id="ink" fill="none" stroke="#111111">{ink}</g>'
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="320" '
        'viewBox="0 0 320 320"><g id="fills">'
        '<rect width="320" height="320" fill="#ffffff" />'
        f"{paths}</g>{ink_tag}</svg>"
    )


def _box(idx, x, y, w, h, color="#aa3333", extra=""):
    return (
        f'<path data-region-idx="{idx}" fill="{color}" {extra} '
        f'd="M{x},{y} h{w} v{h} h-{w} Z" />'
    )


def _plugin_svg(_image):
    return _picture(
        _box(9, 40, 40, 120, 120, "#2266aa", 'data-members="9 10"')
        + _box(12, 180, 40, 80, 80, "#2266aa")
        + _box(15, 40, 190, 60, 60, "#ee8822")
    )


def _plugin_post(svg, _image):
    return svg.replace("#ee8822", "#118844")


def _plugin_level(image):
    level = vectorizer.pack_level(_plugin_svg(image))
    level["id"] = "custom"
    return level


class LevelV2ContractTest(unittest.TestCase):
    def test_source_svg_is_optional_and_must_be_safe_and_aligned(self):
        level = vectorizer.pack_level(_plugin_svg(None))
        level["sourceSvg"] = _plugin_svg(None)
        self.assertIs(vectorizer.validate_level(level), level)
        single = dict(level, sourceSvg=_picture(""))
        self.assertIs(vectorizer.validate_level(single), single)
        with self.assertRaises(ValueError):
            vectorizer.validate_level(dict(single, svg=single["sourceSvg"]))
        for bad in (None, _plugin_svg(None).replace("</svg>", "<script/></svg>"),
                    _plugin_svg(None).replace("0 0 320", "1 0 320"),
                    _plugin_svg(None).replace('height="320"', 'height="310"')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                vectorizer.validate_level(dict(level, sourceSvg=bad))

    def test_palette_is_one_to_one_and_sorted_by_area(self):
        # Two regions share #2266aa (larger total area -> #1), one has #ee8822 (-> #2)
        level = vectorizer.pack_level(_plugin_svg(None))
        self.assertEqual(level["version"], 2)
        self.assertFalse(level["hasInk"])
        self.assertEqual(level["palette"], [
            {"id": 1, "hex": "#2266aa", "count": 2},
            {"id": 2, "hex": "#ee8822", "count": 1},
        ])
        by_id = {r["id"]: r for r in level["regions"]}
        self.assertEqual(by_id[9]["colorId"], 1)
        self.assertEqual(by_id[12]["colorId"], 1)
        self.assertEqual(by_id[15]["colorId"], 2)
        # Rectangle centers should land right in the middle of each box.
        self.assertAlmostEqual(by_id[9]["x"], 100.0, delta=2.0)
        self.assertAlmostEqual(by_id[9]["y"], 100.0, delta=2.0)
        self.assertAlmostEqual(by_id[9]["r"], 60.0, delta=3.0)

    def test_occluded_region_moves_to_auto_regions_without_softlock(self):
        # Region 4 is completely covered by Region 8 drawn after it.
        svg = _picture(
            _box(4, 30, 30, 40, 40, "#112233")
            + _box(8, 0, 0, 160, 160, "#cc4422")
        )
        level = vectorizer.pack_level(svg)
        self.assertEqual([r["id"] for r in level["regions"]], [8])
        self.assertEqual(level["autoRegions"], [4])
        self.assertEqual(level["palette"], [{"id": 1, "hex": "#cc4422", "count": 1}])
        level["autoRegions"] = [4.0]
        with self.assertRaisesRegex(ValueError, "integer IDs"):
            vectorizer.validate_level(level)

    def test_hole_anchor_lands_inside_ring_not_in_hole(self):
        # Frame around a big central hole: (160, 160) is inside the hole and must NOT be chosen.
        svg = _picture(
            '<path data-region-idx="7" fill="#119922" fill-rule="evenodd" '
            'd="M0 0H320V320H0Z M70 70H250V250H70Z"/>'
            + _box(19, 70, 70, 180, 180, "#440000"),
            ink="",
        )
        level = vectorizer.pack_level(svg)
        by_id = {r["id"]: r for r in level["regions"]}
        ring = by_id[7]
        inside_hole = 70 < ring["x"] < 250 and 70 < ring["y"] < 250
        self.assertFalse(inside_hole, f"Ring label landed inside hole: {ring}")
        self.assertTrue(70 < by_id[19]["x"] < 250 and 70 < by_id[19]["y"] < 250)

    def test_explicit_data_color_id_is_honored_and_conflicts_rejected(self):
        good = _picture(
            _box(1, 10, 10, 50, 50, "#aa1111", 'data-color-id="1"')
            + _box(2, 80, 10, 120, 120, "#11aa11", 'data-color-id="2"')
        )
        level = vectorizer.pack_level(good)
        # Explicit color id order preserved even though #2 has larger area.
        self.assertEqual(level["palette"][0]["hex"], "#aa1111")
        self.assertEqual(level["palette"][1]["hex"], "#11aa11")

        bad = _picture(
            _box(1, 10, 10, 50, 50, "#aa1111", 'data-color-id="1"')
            + _box(2, 80, 10, 50, 50, "#11aa11", 'data-color-id="1"')
        )
        with self.assertRaises(ValueError):
            vectorizer.pack_level(bad)

        duplicate = good.replace("#11aa11", "#AA1111")
        with self.assertRaisesRegex(ValueError, "multiple data-color-id"):
            vectorizer.pack_level(duplicate)

    def test_sparse_color_ids_stay_in_sync_after_occlusion(self):
        svg = _picture(
            _box(2, 10, 10, 30, 30, "#dd2233", 'data-color-id="1"')
            + _box(4, 0, 0, 50, 50, "#1133aa", 'data-color-id="3"')
            + _box(7, 80, 10, 50, 50, "#11aa11", 'data-color-id="9"')
        )
        level = vectorizer.pack_level(svg)
        self.assertEqual(level["autoRegions"], [2])
        paths = ET.fromstring(level["svg"]).findall(".//*[@data-region-idx]")
        by_id = {int(p.get("data-region-idx")): int(p.get("data-color-id")) for p in paths}
        self.assertEqual([by_id[4], by_id[7]], [1, 2])
        level["svg"] = svg
        with self.assertRaisesRegex(ValueError, "mismatches colorId"):
            vectorizer.validate_level(level)

    def test_prebuilt_level_checks_palette_ownership_by_array_position(self):
        level = vectorizer.pack_level(_plugin_svg(None))
        first, second = level["palette"]
        first["indices"], second["indices"] = [0, 1], [2]
        self.assertIs(vectorizer.validate_level(level), level)
        for indices in ([9, 12], [0, 0], [0, 2], [0, True], None):
            first["indices"] = indices
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "indices"):
                vectorizer.validate_level(level)
        first["indices"] = [0, 1]
        second["hex"] = first["hex"].upper()
        with self.assertRaisesRegex(ValueError, "Duplicate palette"):
            vectorizer.validate_level(level)

    def test_reject_unsafe_or_unplayable_svgs(self):
        for paths in (
            "",
            _box(11, 400, 400, 100, 100),
            _box(7, 0, 0, 10, 10) * 2,
            _box(1, 0, 0, 20, 20) + '<image href="invalid" />',
            '<path data-region-idx="1" fill="url(#bad)" d="M0 0 H20 V20 H0 Z"/>',
        ):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                vectorizer.pack_level(_picture(paths))

    def test_external_vectorizer_skips_default_postprocess_unless_configured(self):
        with patch.dict(os.environ, {"COLOR_EVENT_VECTORIZER": __name__ + ":_plugin_svg"}, clear=False):
            os.environ.pop("COLOR_EVENT_POSTPROCESS", None)
            level = vectorizer.vectorize(Path("input.png"))
        self.assertEqual(level["svg"], _plugin_svg(None))
        self.assertEqual(level["meta"]["postprocess"], "none")
        self.assertEqual(len(level["palette"]), 2)

        with patch.dict(os.environ, {
            "COLOR_EVENT_VECTORIZER": __name__ + ":_plugin_svg",
            "COLOR_EVENT_POSTPROCESS": __name__ + ":_plugin_post",
        }):
            level2 = vectorizer.vectorize(Path("input.png"))
        self.assertEqual(level2["palette"][1]["hex"], "#118844")

    def test_prebuilt_level_plugin_bypasses_svg_postprocessing_and_repacking(self):
        with patch.dict(os.environ, {
            "COLOR_EVENT_VECTORIZER": __name__ + ":_plugin_level",
            "COLOR_EVENT_POSTPROCESS": __name__ + ":_plugin_post",
        }):
            level = vectorizer.vectorize(Path("input.png"))
        self.assertEqual(level["id"], "custom")
        self.assertEqual(level["svg"], _plugin_svg(None))

    def test_server_script_defaults_to_automatic_level_on_real_png(self):
        # Start in the script directory without a package path, just like
        # running server.py. No listener or remote redraw is involved.
        env = os.environ.copy()
        for key in ("COLOR_EVENT_VECTORIZER", "COLOR_EVENT_POSTPROCESS"):
            env.pop(key, None)
        env["PYTHONPATH"] = os.pathsep.join(
            path for path in env.get("PYTHONPATH", "").split(os.pathsep)
            if path and Path(path).resolve() != vectorizer._BENCH.parents[1]
        )
        image = vectorizer._BENCH / "photo_bench/codex_10/p06_redraw.png"
        script = (
            "import json, sys; from pathlib import Path; from server import adapter; "
            "convert = adapter('vectorizer:vectorize'); "
            "print(json.dumps(convert(Path(sys.argv[1])), allow_nan=False))"
        )
        output = subprocess.check_output(
            [sys.executable, "-B", "-c", script, str(image)], cwd=Path(__file__).parent, env=env,
        )
        level = vectorizer.validate_level(json.loads(output))
        self.assertEqual(level["meta"]["engine"], "svg_s2e.paint_level")
        self.assertEqual(level["meta"]["maxColors"], 64)
        self.assertLessEqual(len(level["palette"]), 64)
        self.assertNotEqual(level["sourceSvg"], level["svg"])
        self.assertIn('id="ink"', level["sourceSvg"])
        self.assertNotIn('id="ink"', level["svg"])
        self.assertGreater(level["meta"]["sourceColorCount"], len(level["palette"]))
        self.assertFalse(level["hasInk"])
        self.assertTrue(level["id"].startswith("paint_"))
        self.assertIn(0, [r["id"] for r in level["regions"]])
        self.assertTrue(all("members" in r for r in level["regions"]))
        owned = [i for color in level["palette"] for i in color["indices"]]
        self.assertEqual(sorted(owned), list(range(len(level["regions"]))))

    def test_legacy_frozen_plus_paint_merge_pipeline_on_sample(self):
        image = vectorizer._BENCH / "photo_bench/codex_10/p06_redraw.png"
        with patch.dict(os.environ, {"COLOR_EVENT_VECTORIZER": "74958cb"}, clear=False):
            os.environ.pop("COLOR_EVENT_POSTPROCESS", None)
            level = vectorizer.vectorize(image)
        self.assertEqual(level["version"], 2)
        self.assertEqual(level["meta"]["engine"], "74958cb")
        self.assertEqual(level["meta"]["postprocess"], "paint_merge:balanced")
        self.assertFalse(level["hasInk"])
        self.assertGreater(len(level["regions"]), 80)
        self.assertLessEqual(len(level["palette"]), 60)
        root = ET.fromstring(level["svg"])
        paths = root.findall(".//{*}path[@data-region-idx]")
        self.assertEqual(len(level["regions"]) + len(level["autoRegions"]), len(paths))


if __name__ == "__main__":
    unittest.main()

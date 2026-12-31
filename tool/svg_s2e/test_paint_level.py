"""Regression cases for choose-color contracts. No photo fixtures needed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

if __package__:
    from .paint_level import _game_input, _verify_spots, build_level, level_from_svg, prepare_svg
else:
    from paint_level import _game_input, _verify_spots, build_level, level_from_svg, prepare_svg


def svg(*faces):
    paths = "".join(f'<path data-region-idx="{i}" fill="#{color}" d="{d}"/>'
                    for i, color, d in faces)
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="390" height="100" viewBox="0 0 390 100">'
            '<g id="fills"><rect width="390" height="100" fill="#ffffff"/>'
            f'{paths}</g><g id="ink"/></svg>')


def box(x, w=10):
    return f"M {x} 5 L {x+w} 5 L {x+w} 40 L {x} 40 Z"


class LevelTest(unittest.TestCase):
    def test_game_caps_the_palette_without_hiding_regions_or_changing_source(self):
        # 125 disjoint chips. Every chip still needs its own tap, even when
        # more than one of them is assigned to the same swatch.
        raw = svg(*[(i+1, bytes((i//25*55, i//5%5*55, i%5*55)).hex(), box(i*3, 2))
                    for i in range(125)])
        with tempfile.TemporaryDirectory() as tmp, patch(
                build_level.__module__ + "._vectorize", return_value=raw):
            path = Path(tmp) / "chips.png"
            Image.new("RGB", (390, 100), "white").save(path)
            offline = build_level(path)
            game = build_level(path, game=True)
        self.assertNotIn("sourceSvg", offline)
        self.assertGreater(len(offline["palette"]), 64)
        self.assertEqual(game["sourceSvg"], raw)
        self.assertEqual(len(game["palette"]), 64)
        self.assertEqual(len(game["regions"]), 126)
        self.assertEqual(sum(c["count"] for c in game["palette"]), 126)

    def test_game_uses_pen_width_without_modifying_source(self):
        rgb = np.full((600, 1200, 3), 240, dtype=np.uint8)
        rgb[::40] = 0
        small, fine = _game_input(rgb)
        self.assertEqual(small.shape, (512, 1024, 3))
        for y in range(10, 600, 25):
            rgb[y:y+5] = 0
        native, bold = _game_input(rgb)
        self.assertIs(native, rgb)
        self.assertGreater(bold["solid_radius_px"], fine["solid_radius_px"])
        self.assertEqual(_game_input(np.zeros((60, 60, 3), np.uint8)+255)[0].shape[0], 60)

    def test_v2_sparse_region_ids_and_visible_base(self):
        data = level_from_svg(svg((3, "EAA033", box(15)), (15, "EBA133", box(60))))
        data = json.loads(json.dumps(data, allow_nan=False))
        self.assertEqual(data["version"], 2)
        self.assertFalse(data["hasInk"])
        self.assertEqual([r["id"] for r in data["regions"]], [0, 3, 15])
        self.assertEqual(data["meta"]["sourceColorCount"], 3)
        self.assertEqual(len(data["palette"]), 2)
        self.assertEqual(data["palette"][1]["indices"], [1, 2])
        self.assertEqual(data["palette"][1]["count"], 2)
        self.assertAlmostEqual(sum(r["area"] for r in data["regions"]), 390*100)
        fills = ET.fromstring(data["svg"]).find("./*[@id='fills']")
        for node, r in zip(fills, data["regions"]):
            self.assertTrue(node.tag.endswith("path"))
            self.assertEqual(int(node.get("data-region-idx")), r["id"])
            self.assertEqual(int(node.get("data-color-id")), r["colorId"])
            self.assertEqual(node.get("fill"), data["palette"][r["colorId"]-1]["hex"])

    def test_geometry_and_palette_have_separate_controls(self):
        src = svg((5, "B23F31", box(20)), (7, "B23F32", box(30)), (9, "0000EE", box(40)))
        prepared = prepare_svg(src)
        original = prepared.level()
        merged = prepared.level(max_colors=1)
        self.assertEqual(len(original["regions"]), 3)
        self.assertEqual(len(merged["regions"]), 3)
        self.assertEqual(len(merged["palette"]), 1)
        self.assertEqual(merged["regions"][1]["members"], [5, 7])
        self.assertGreater(merged["meta"]["colorError"]["overBudgetArea"], 0)
        self.assertNotEqual(original["id"], merged["id"])
        self.assertEqual(original["id"], prepared.level(name="renamed")["id"])
        self.assertEqual(original["id"], prepared.level(max_colors=999)["id"])
        merged["regions"][1]["members"].clear()
        self.assertEqual(original, prepared.level())
        unmerged = prepare_svg(src, mode="palette")
        self.assertEqual(len(unmerged.level()["palette"]), 3)
        exact = unmerged.level(merge_distance=0)
        self.assertEqual(len(exact["palette"]), 4)
        self.assertEqual(exact["meta"]["colorError"]["worst"], 0)

    def test_auto_preserves_accents_without_chain_merging(self):
        # A connected chain of similar grays must not collapse into one tone.
        src = svg(*[(i+1, f"{v:02x}"*3, box(12*i)) for i, v in enumerate(range(12, 240, 9))],
                  (99, "ff0033", box(330, 1)))
        level = level_from_svg(src)
        self.assertGreater(len(level["palette"]), 5)
        self.assertLess(len(level["palette"]), 28)
        self.assertIn("#FF0033", [c["hex"] for c in level["palette"]])
        self.assertLessEqual(level["meta"]["colorError"]["worst"], 7)
        self.assertEqual(level["meta"]["colorError"]["overBudgetArea"], 0)

    def test_hidden_face_and_base_do_not_block_completion(self):
        src = svg((1, "000000", box(100)), (11, "22aabb", "M 0 0 L 390 0 L 390 100 L 0 100 Z"))
        level = level_from_svg(src)
        self.assertEqual([r["id"] for r in level["regions"]], [11])
        self.assertEqual(level["meta"]["excludedRegionIds"], [1])
        self.assertEqual(len(ET.fromstring(level["svg"]).findall(".//*[@data-region-idx]")), 1)

    def test_subpixel_gap_and_tiny_box(self):
        # A narrow cut is absent from the ID raster. A local refinement must
        # neither cross the cut nor accept points outside its own bounding box.
        nodes = [ET.fromstring('<path data-region-idx="0" d="M 0 0 L 12 0 L 12 8 L 0 8 Z '
                               'M 5.45 1 L 5.55 1 L 5.55 7 L 5.45 7 Z"/>'),
                 ET.fromstring('<path data-region-idx="1" d="M 9 3 L 10 3 L 10 4 L 9 4 Z"/>')]
        raster = np.zeros((8, 12), np.int32)
        raster[3, 9] = 1
        spots = np.array([[5.5, 3.5, 3.], [8.1, 3.6, .35]])
        _verify_spots(nodes, raster, 12, 8, spots, [95, 1])
        self.assertGreater(abs(spots[0, 0]-5.5), .05)
        self.assertTrue(9 < spots[1, 0] < 10 and 3 < spots[1, 1] < 4)

    def test_invalid_budget(self):
        p = prepare_svg(svg())
        self.assertEqual(len(p.level()["regions"]), 1)
        for k in [0, -1, True, 1.25]:
            with self.assertRaises(ValueError):
                p.level(max_colors=k)
        for d in [-1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                p.level(merge_distance=d)


if __name__ == "__main__":
    unittest.main()

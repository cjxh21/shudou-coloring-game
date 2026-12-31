"""Post-palette geometry, including regression cases for occlusion and holes."""
from pathlib import Path
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tool.color_event.vectorizer import validate_level
from tool.svg_s2e.fast_game import from_trace


def rect(x, y, w, h):
    return f"M {x} {y} L {x+w} {y} L {x+w} {y+h} L {x} {y+h} Z"


def source(faces, ink=""):
    paths = "".join(f'<path data-region-idx="{i}" d="{d}" fill="#{color}" fill-rule="evenodd"/>'
                    for i, (d, color) in enumerate(faces, 1))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="390" height="100" viewBox="0 0 390 100">'
            '<g id="fills"><rect width="390" height="100" fill="#ffffff"/>'
            f'{paths}</g><g id="ink">{ink}</g></svg>')


def build(faces, ink="", protect=True):
    raw = source(faces, ink)
    level = validate_level(from_trace(raw, None, protect=protect))
    assert level["sourceSvg"] == raw
    return level


class AfterPaletteTest(unittest.TestCase):
    def test_short_divider_goes_away_only_after_quantization(self):
        a, b = rect(10, 5, 20, 10), rect(30, 5, 20, 10)
        level = build([(a, "bb5533"), (b, "bc5633")], '<path d="M 30 5 L 30 15"/>')
        self.assertEqual(level["meta"]["beforeSameColorMerge"], 3)
        self.assertEqual(level["meta"]["sameColorMerged"], 1)
        self.assertEqual(level["regions"][1]["members"], [1, 2])
        self.assertEqual(len(level["palette"]), 2)
        self.assertEqual(level["palette"][1]["indices"], [1])
        self.assertEqual(level["regions"][1]["area"], 400)
        self.assertNotIn("L 30 15 L 30 5", level["svg"])

    def test_real_ink_split_and_protected_transitive_contact(self):
        # Two main panels and a thin joining strip. Without an explicit
        # inter-group barrier they could bypass the long central outline.
        faces = [(rect(18, 0, 12, 40), "111111"), (rect(30, 0, 12, 40), "111111"),
                 ("M 18 40 L 30 40 L 42 40 L 42 45 L 18 45 Z", "111111")]
        ink = '<path d="M 30 0 L 30 40 M 18 40 L 30 40 L 42 40"/>'
        level = build(faces, ink)
        self.assertFalse(any({1, 2} <= set(r["members"]) for r in level["regions"]))
        compact = build(faces, ink, protect=False)
        self.assertEqual(compact["regions"][1]["members"], [1, 2, 3])
        self.assertEqual(len(compact["regions"]), 2)

    def test_keep_non_neighbors_and_do_not_cross_another_color(self):
        faces = [(rect(10, 0, 10, 10), "222222"), (rect(20, 10, 10, 10), "222222"),
                 (rect(30, 10, 10, 10), "cc1122"), (rect(40, 10, 10, 10), "222222")]
        self.assertEqual(len(build(faces)["regions"]), 5)

    def test_anchor_is_recomputed_after_curved_union_with_hole(self):
        left = "M 0 0 L 30 0 C 35 2 25 8 30 10 L 0 10 Z M 12 2 L 12 8 L 24 8 L 24 2 Z"
        right = "M 30 0 L 60 0 L 60 10 L 30 10 C 25 8 35 2 30 0 Z"
        level = build([(left, "aa3311"), (right, "aa3311"), (rect(12, 2, 12, 6), "ffff00")],
                      '<path d="M 30 0 C 35 2 25 8 30 10"/>')
        self.assertEqual(len(level["regions"]), 3)
        node = ET.fromstring(level["svg"]).find(".//*[@data-members='1 2']")
        self.assertEqual(node.get("d").count("Z"), 2)
        self.assertNotIn("C", node.get("d"))
        r = level["regions"][1]
        self.assertFalse(12 <= r["x"] <= 24 and 2 <= r["y"] <= 8)

    def test_moving_a_face_across_an_occluder_is_rejected(self):
        level = build([(rect(0, 0, 50, 10), "ffcc88"), (rect(48, 2, 10, 6), "331100"),
                       (rect(50, 0, 20, 10), "ffcc87")], '<path d="M 50 0 L 50 10"/>')
        self.assertEqual(len(level["regions"]), 4)

    def test_background_only_and_invisible_faces(self):
        self.assertEqual(len(build([])["regions"]), 1)
        l = build([(rect(0, 0, 4, 4), "aa3311"), (rect(0, 0, 390, 100), "111111")])
        self.assertEqual(l["meta"]["excludedRegionIds"], [1])
        self.assertEqual(len(l["regions"]), 1)

    def test_adapter_in_fresh_process_leaves_baseline_unchanged(self):
        # This process may have already imported the working tree's planar
        # modules; the game insists on the checked snapshot in a fresh worker.
        src = """
from pathlib import Path
from tool.color_event import vectorizer as v
from PIL import Image, ImageDraw
from tempfile import TemporaryDirectory
import os
with TemporaryDirectory() as tmp:
    p = Path(tmp) / "demo.png"
    im = Image.new("RGB", (256, 160), "white")
    ImageDraw.Draw(im).ellipse((30, 20, 226, 140), fill="#F03544", outline="black", width=4)
    im.save(p)
    os.environ["COLOR_EVENT_VECTORIZER"] = v._DEFAULT_ENGINE
    before = v.vectorize(p)
    os.environ["COLOR_EVENT_VECTORIZER"] = "tool.svg_s2e.fast_game:build_level"
    fast = v.vectorize(p)
    assert fast["sourceSvg"] == before["sourceSvg"]
    assert fast["meta"]["maxColors"] == 64
    os.environ["COLOR_EVENT_VECTORIZER"] = v._DEFAULT_ENGINE
    assert before == v.vectorize(p)
"""
        subprocess.run([sys.executable, "-B", "-c", src], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()

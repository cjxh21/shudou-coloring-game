"""Geometric and perceptual regressions for the post-export paint pass."""
import unittest
import xml.etree.ElementTree as ET

import numpy as np

if __package__:
    from .paint_merge import Drawing, MODES, group_faces, lab_colors, simplify
else:
    from paint_merge import Drawing, MODES, group_faces, lab_colors, simplify


def drawing(faces, ink=""):
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="390" height="100" viewBox="0 0 390 100">'
    svg += '<g id="fills"><rect width="390" height="100" fill="#ffffff"/>'
    for i, (d, color) in enumerate(faces, 1):
        svg += f'<path data-region-idx="{i}" d="{d}" fill="#{color}" fill-rule="evenodd"/>'
    return Drawing(svg + f'</g><g id="ink">{ink}</g></svg>')


def box(x, y, w, h):
    return f"M {x} {y} L {x+w} {y} L {x+w} {y+h} L {x} {y+h} Z"


def paths(svg):
    return ET.fromstring(svg).findall(".//*[@data-members]")


class PaintMergeTest(unittest.TestCase):
    def test_game_preserves_long_strokes_and_prevents_bridging_large_fields(self):
        bars = drawing([(box(0, 0, 30, 18), "888888"), (box(30, 0, 1, 18), "a4a4a4")])
        self.assertEqual(len(paths(simplify(bars, "game"))), 2)
        bridge = drawing([(box(0, 0, 30, 10), "888888"), (box(30, 0, 1, 10), "999999"),
                          (box(31, 0, 30, 10), "ababab")])
        self.assertEqual(len(paths(simplify(bridge, "game"))), 2)

    def test_game_flecks_need_a_substantial_uninked_edge_and_near_color(self):
        large = (box(0, 0, 30, 10), "888888")
        fleck = (box(30, 0, 1, 10), "ababab")
        src = drawing([large, fleck])
        self.assertEqual(len(paths(simplify(src, "balanced"))), 2)
        merged = paths(simplify(src, "game"))
        self.assertEqual([el.get("data-members") for el in merged], ["1 2"])
        for other, ink in [(fleck, '<path d="M 30 0 L 30 10"/>'),
                           ((fleck[0], "ffffff"), ""),
                           ((box(30, 0, 10, 10), "ababab"), ""),
                           ((box(30, 10, 1, 10), "ababab"), "")]:
            with self.subTest(other=other, ink=ink):
                self.assertEqual(len(paths(simplify(drawing([large, other], ink), "game"))), 2)
        rgb = np.full((100, 390, 3), 136, np.uint8)
        rgb[:10, 30] = 0
        self.assertEqual(len(paths(simplify(src, "game", rgb))), 2)

    def test_true_union_and_independent_highlight(self):
        a = "M 0 0 L 30 0 C 40 15 20 45 30 60 L 0 60 Z"
        b = "M 30 0 L 60 0 L 60 60 L 30 60 C 20 45 40 15 30 0 Z"
        hole = "M 12 12 L 12 15 L 15 15 L 15 12 Z"
        src = drawing([(a+" "+hole, "845311"), (b, "845210"), (box(12,12,3,3), "ffffff")])
        merged = paths(simplify(src))
        self.assertEqual([p.get("data-members") for p in merged], ["1 2", "3"])
        self.assertNotIn("C", merged[0].get("d"))
        self.assertEqual(merged[0].get("d").count("Z"), 2)
        self.assertEqual(len(paths(simplify(src, "palette"))), 3)

    def test_point_contact_and_separate_islands_use_one_color(self):
        src = drawing([(box(i, i, 10, 10), "f0a050") for i in (0,10,40)])
        cells = paths(simplify(src))
        self.assertEqual(len(cells), 3)
        self.assertEqual(len({p.get("fill") for p in cells}), 1)

    def test_ink_and_weak_source_divider(self):
        faces = [(box(x,0,30,70), "ffcc66") for x in (0,30)]
        src = drawing(faces, '<path d="M 30 0 L 30 70"/>')
        self.assertEqual(len(paths(simplify(src))), 2)
        rgb = np.full((100,390,3), [255,204,102], np.uint8)
        rgb[:70,29:31] = [90,50,0]
        self.assertEqual(len(paths(simplify(drawing(faces), rgb=rgb))), 2)
        self.assertEqual(len(paths(simplify(drawing(faces)))), 1)

    def test_small_steps_cannot_bridge_a_gradient(self):
        src = drawing([(box(i*20,0,20,50), f"{v:02x}"*3) for i,v in enumerate(range(90,151,10))])
        lab = lab_colors(src)
        groups = group_faces(src, lab, MODES["balanced"], None)
        self.assertGreater(len(groups), 1)
        self.assertLess(len(groups), 7)
        for group in groups.values():
            for a in group:
                for b in group:
                    self.assertLessEqual(np.linalg.norm(lab[a]-lab[b]), MODES["balanced"].diameter)

    def test_fitted_overlap_does_not_change_paint_order(self):
        # A third shape straddles the shared edge. Combining 1 and 3 below
        # shape 2 would expose a strip the original layer order had hidden.
        src = drawing([(box(0,0,50,60), "ffcc88"), (box(48,20,10,8), "331100"),
                       (box(50,0,20,60), "ffcc87")])
        self.assertEqual(len(paths(simplify(src))), 3)
        self.assertEqual(len(paths(simplify(src, "game"))), 3)

    def test_plain_background_has_no_targets(self):
        self.assertFalse(paths(simplify(drawing([]))))

    def test_no_open_boundaries(self):
        with self.assertRaises(ValueError):
            drawing([("M 0 0 L 2 0 L 1 2", "111111")])


if __name__ == "__main__":
    unittest.main()

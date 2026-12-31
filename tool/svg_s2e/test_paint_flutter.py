"""Contract regressions for SVG paint levels exported to picture_codec.dart."""
import json
import unittest

if __package__:
    from .paint_flutter import to_flutter_picture
else:
    from paint_flutter import to_flutter_picture


def _level(*faces):
    paths = ['<path d="M 0 0 L 100 0 L 100 90 L 0 90 Z" data-region-idx="0" data-color-id="1"/>']
    regions = [dict(id=0, colorId=1, x=4, y=4)]
    for idx, path, spot in faces:
        paths.append(f'<path data-region-idx="{idx}" data-color-id="2" '
                     f'fill-rule="evenodd" d="{path}"/>')
        regions.append(dict(id=idx, colorId=2, x=spot[0], y=spot[1]))
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="100" height="90">'
           '<g id="fills">' + ''.join(paths) + '</g></svg>')
    return dict(id="level", name="Test", width=100, height=90, svg=svg, regions=regions,
                palette=[dict(id=1, hex="#010203", count=1, indices=[0]),
                         dict(id=2, hex="#Ad20cc", count=len(faces),
                              indices=list(range(1, len(regions))))])


OUTER = "M 10 10 L 90 10 L 90 80 L 10 80 Z"
HOLE = "M 30 30 L 30 70 L 70 70 L 70 30 Z"
CHILD = "M 30 30 L 70 30 L 70 70 L 30 70 Z"


class FlutterExportTest(unittest.TestCase):
    def test_preserves_background_order_palette_and_child_coverage(self):
        level = _level((42, OUTER+" "+HOLE, [20, 20]), (9, CHILD, [50, 50]))
        picture = json.loads(json.dumps(to_flutter_picture(level)))
        self.assertEqual((picture["id"], picture["name"]), ("level", "Test"))
        self.assertEqual((picture["canvasLogicalWidth"], picture["canvasLogicalHeight"]), (100, 90))
        self.assertEqual(picture["palette"], {"1": 0xff010203, "2": 0xffad20cc})
        blocks = picture["blocks"]
        self.assertEqual([(b["regionId"], b["label"]) for b in blocks], [(0, 1), (42, 2), (9, 2)])
        self.assertEqual(blocks[0]["polygon"], [[0, 0], [100, 0], [100, 90], [0, 90]])
        self.assertEqual(len(blocks[1]["polygon"]), 4)

    def test_child_tiles_can_split_a_shared_straight_seam(self):
        left = "M 30 30 L 50 30 L 50 70 L 30 70 Z"
        right = "M 50 30 L 70 30 L 70 70 L 50 70 L 50 51 Z"
        level = _level((8, OUTER+" "+HOLE, [20, 20]),
                       (9, left, [40, 50]), (10, right, [60, 50]))
        self.assertEqual(len(to_flutter_picture(level)["blocks"]), 4)

    def test_spliced_inner_ring_can_precede_the_outer_ring(self):
        level = _level((13, HOLE+" "+OUTER, [15, 15]), (20, CHILD, [40, 40]))
        block = to_flutter_picture(level)["blocks"][1]
        self.assertEqual(block["polygon"][0], (10, 10))

    def test_split_line_rounding_is_allowed_but_real_gaps_are_rejected(self):
        hole = "M 30 30 L 30 70 L 70 70 L 70 43 Z"
        child = "M 30 30 L 43.333 34.333 L 70 43 L 70 70 L 30 70 Z"
        level = _level((8, OUTER+" "+hole, [20, 20]), (9, child, [50, 50]))
        self.assertEqual(len(to_flutter_picture(level)["blocks"]), 3)
        level["svg"] = level["svg"].replace("34.333", "34.35")
        with self.assertRaisesRegex(ValueError, "Region 8: extra ring"):
            to_flutter_picture(level)

    def test_cubic_controls_are_preserved_and_hit_polygon_is_sampled(self):
        path = "M 50 49 C 51.123 49 51 51 50 51 C 49 51 49 49 50 49 Z"
        block = to_flutter_picture(_level((5, path, [50, 50])))["blocks"][1]
        self.assertEqual(len(block["curves"]), 2)
        self.assertEqual(block["curves"][0][1][0], 51.123)
        self.assertGreater(len(block["polygon"]), 3)
        self.assertEqual(block["polygon"][0], block["curves"][-1][-1])

    def test_elliptical_arcs_become_cubics(self):
        path = "M 30 50 A 20 10 0 0 1 70 50 A 20 10 0 0 1 30 50 Z"
        block = to_flutter_picture(_level((5, path, [50, 50])))["blocks"][1]
        self.assertTrue(all(c[0] == "cubic" for c in block["curves"]))
        self.assertEqual(block["polygon"][0], block["curves"][-1][-1])
        for x, y in block["polygon"]:
            self.assertAlmostEqual(((x-50)/20)**2 + ((y-50)/10)**2, 1., delta=.0001)

    def test_missing_child_cannot_silently_paint_over_a_hole(self):
        with self.assertRaisesRegex(ValueError, "Region 7: extra ring"):
            to_flutter_picture(_level((7, OUTER+" "+HOLE, [20, 20])))

    def test_rejects_spot_hidden_by_smaller_block(self):
        level = _level((42, OUTER+" "+HOLE, [50, 50]), (9, CHILD, [60, 60]))
        with self.assertRaisesRegex(ValueError, "miss regions .*42"):
            to_flutter_picture(level)

    def test_rejects_inconsistent_palette_indices(self):
        level = _level((7, OUTER, [20, 20]))
        level["palette"][1]["indices"] = [0]
        with self.assertRaisesRegex(ValueError, "Palette mismatch"):
            to_flutter_picture(level)

    def test_unnumbered_path_is_excluded_and_numbered_mismatch_rejected(self):
        level = _level((7, OUTER, [20, 20]))
        level["svg"] = level["svg"].replace("</g>", '<path d="M 0 0 L 2 1 Z"/></g>')
        self.assertEqual(len(to_flutter_picture(level)["blocks"]), 2)
        level["svg"] = level["svg"].replace('data-color-id="2"', 'data-color-id="3"')
        with self.assertRaisesRegex(ValueError, "Label mismatch"):
            to_flutter_picture(level)


if __name__ == "__main__":
    unittest.main()

"""Painting probes exercise actual SVG inheritance, occlusion and render order."""
import unittest
import xml.etree.ElementTree as ET

import numpy as np

import paint_regions as paint


def svg(body):
    return ('<svg xmlns="http://www.w3.org/2000/svg" '
            'xmlns:xlink="http://www.w3.org/1999/xlink" width="512" height="512">'
            '<rect width="512" height="512" fill="white"/>' + body + '</svg>').encode()


def region(idx, x, width, color="#D1FEFC"):
    return (f'<rect x="{x}" y="50" width="{width}" height="200" '
            f'fill="{color}" data-region-idx="{idx}"/>')


def measure(gt, pred):
    return paint.compare(paint.reference_ids(svg(gt)), *paint.visible_ids(svg(pred)))


class PaintTest(unittest.TestCase):
    def test_recolor_a_use_instance_without_recoloring_child_or_ink(self):
        pred = svg('<g id="fills"><use xlink:href="#outline" fill="#AB1234" '
                   'data-region-idx="1" stroke="none"/>'
                   + region(2, 200, 40) + '</g><g id="ink" fill="none" stroke="black">'
                   '<path d="M50 20 H290 V300 H50 Z" id="outline" stroke-width="4"/></g>')
        ids, colors = paint.visible_ids(pred)
        self.assertEqual(colors[1], "#AB1234")
        self.assertEqual(ids[200, 100], 0)
        self.assertEqual(ids[200, 120], 1)
        self.assertEqual(ids[200, 410], 2)
        root = ET.fromstring(pred)
        root.find(".//*[@data-region-idx='2']").set("fill", "#FFFFFF")
        np.testing.assert_array_equal(paint.visible_ids(ET.tostring(root))[0], ids)

    def test_single_id_lighting_two_islands_is_a_spill(self):
        line = '<path d="M175 50 V250" stroke="black" stroke-width="4"/>'
        out = measure(region(1, 50, 250)+line, region(1, 50, 250)+line)
        self.assertEqual(out["expected"], 2)
        self.assertEqual((out["islands"], out["spill"], out["split"]), (1, 1, 0))
        self.assertEqual(out["issues"][0]["id"], 1)

    def test_equal_colors_are_one_until_separated_by_ink(self):
        boxes = region(1, 50, 80) + region(2, 130, 80)
        self.assertEqual(measure(boxes, boxes)["split"], 1)
        distinct = boxes.replace("#D1FEFC", "#BA8FFC", 1)
        self.assertEqual(measure(distinct, distinct)["expected"], 2)
        self.assertEqual(measure(distinct, distinct)["split"], 0)

    def test_subpixel_channel_gets_an_independent_whole_page_recheck(self):
        # The opening around y=100 is invisible at 2x and spans two rows
        # at 8x. Removing it should change only the fine-scale conclusion.
        line = '<path d="M270 50 V99.88 M270 100.12 V250" stroke="black" stroke-width="3"/>'
        for opening in (True, False):
            divider = line if opening else line.replace("V99.88 M270 100.12 ", "")
            page = svg(region(1, 50, 250)+divider)
            out = paint.audit(page, page)
            self.assertEqual((out["spill"], out["islands"]), (1, 1))
            small = out["issues"][0]["focus"]
            self.assertGreater(small["x"], 270)
            self.assertLess(small["area"], 6000)
            fine = out["review"]
            self.assertEqual(fine["scale"], 8)
            self.assertEqual((fine["spill"], fine["islands"]),
                             (0, 0) if opening else (1, 1))

    def test_run_bounds_include_both_edges_and_disconnected_components(self):
        mask = np.array([[1, 1, 1, 1], [5, 0, 5, 0], [0, 3, 0, 5]], np.int32)
        tiles = list(paint._tiles(mask))
        self.assertEqual([key for key, _, _ in tiles], [1, 3, 5])
        for key, roi, tile in tiles:
            self.assertEqual(tile.sum(), np.count_nonzero(mask == key))
            np.testing.assert_array_equal(mask[roi] == key, tile)

    def test_buried_and_missing_regions_are_distinct(self):
        gt = region(1, 50, 80)+region(2, 130, 20, "#000000")
        pred = region(2, 130, 20)+region(1, 50, 100)
        out = measure(gt, pred)
        self.assertEqual((out["buried"], out["spill"]), (1, 1))
        out = measure(gt, region(1, 50, 80))
        self.assertEqual((out["missing"], out["buried"]), (1, 0))
        self.assertGreater(out["lost"][0]["x"], 130)

    def test_original_thin_detail_is_not_an_extra_patch(self):
        gt = region(1, 50, 1)
        out = measure(gt, gt + region(2, 150, 10))
        self.assertEqual((out["thin"], out["extra"], out["missing"]), (1, 1, 0))
        self.assertEqual(out["issues"][0]["flags"], ["thin"])
        ids, _ = paint.visible_ids(svg(gt))
        tap = out["issues"][0]
        self.assertEqual(ids[int(tap["y"]*paint.SCALE), int(tap["x"]*paint.SCALE)], 1)


if __name__ == "__main__":
    unittest.main()

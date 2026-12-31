"""Compare the optimized ID maps with the original CairoSVG pipeline."""
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from .fast_raster import FastDrawing
    from .paint_topology import Drawing
else:
    from fast_raster import FastDrawing
    from paint_topology import Drawing


def scene(*paths):
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="97" height="43" viewBox="0 0 97 43">'
        '<rect width="97" height="43" fill="#ffffff"/>'
        '<g id="fills"><rect width="97" height="43" fill="#fdfdfd"/>'
        + "".join(f'<path data-region-idx="{i}" d="{d}" fill="#ff5522" fill-rule="{rule}"/>'
                  for i, d, rule in paths)
        + '</g><g id="ink" stroke="#333333"><path d="M 0 0 L 97 43"/></g></svg>'
    )


OVERLAP = scene(
    (1, "M 0 0 L 20 0 L 20 20 L 0 20 Z", "evenodd"),
    (2, "M 25 5 L 35 5 L 35 15 L 25 15 Z", "evenodd"),
    (3, "M 20 0 L 40 0 L 40 20 L 20 20 Z", "evenodd"),
)


class FastRasterTest(unittest.TestCase):
    def test_curves_arcs_holes_winding_and_24_bit_ids(self):
        holes = "M 43 4 L 80 4 L 80 39 L 43 39 Z M 53 14 L 70 14 L 70 29 L 53 29 Z"
        for rule in ("evenodd", "nonzero"):
            raw = scene(
                (257, "M 3 24 A 16 9 35 1 0 27 7 C 31 10 12.99 34.35 3 24 Z", "evenodd"),
                (0xab02ed, holes, rule),
                (0xffffff, "M 70.5 5 L 92.75 7 C 85 10 72 32 75 40 Z", "evenodd"),
            ).encode()
            slow, fast = Drawing(raw), FastDrawing(raw)
            for width in (97, 233, 1560):
                with self.subTest(rule=rule, width=width):
                    expected = slow.raster_ids(raw, width)
                    with patch.object(Drawing, "raster_ids", side_effect=AssertionError):
                        actual = fast.raster_ids(raw, width)
                    np.testing.assert_array_equal(actual, expected, strict=True)

    def test_conflict_retries_keep_paint_order_and_representative(self):
        slow, fast = Drawing(OVERLAP), FastDrawing(OVERLAP)
        for rep, conflicts in ((1, {1}), (3, set())):
            groups = {rep: {1, 3}, 2: {2}}
            colors = {rep: "#001234", 2: "#ff0000"}
            svg = fast.export(groups, colors)
            self.assertEqual(svg, slow.export(groups, colors))
            self.assertEqual(slow.conflicts(groups, svg), conflicts)
            self.assertEqual(fast.conflicts(groups, svg), conflicts)
            for width in (97, 1560):
                np.testing.assert_array_equal(fast.raster_ids(svg, width), slow.raster_ids(svg, width))
                np.testing.assert_array_equal(fast.buffers[width], slow.buffers[width])

    def test_recolor_reuses_verified_geometry_but_resplicing_redraws(self):
        fast = FastDrawing(OVERLAP)
        groups = {1: {1}, 2: {2}, 3: {3}}
        colors = {i: "#ffffff" for i in groups}
        svg = fast.export(groups, colors)
        reference = Drawing(OVERLAP).raster_ids(svg, 1560)
        # Returned maps must not expose a writable reference to the cache.
        fast.raster_ids(svg, 1560)[:] = 0
        colors[3] = "#00aaff"
        recolored = fast.export(groups, colors)
        with patch(FastDrawing.__module__ + "._draw", side_effect=AssertionError):
            np.testing.assert_array_equal(fast.raster_ids(recolored, 1560), reference)
        merged = fast.export({1: {1, 3}, 2: {2}}, colors)
        expected = Drawing(OVERLAP).raster_ids(merged, 1560)
        self.assertFalse(np.array_equal(reference, expected))
        np.testing.assert_array_equal(fast.raster_ids(merged, 1560), expected)

    def test_group_transforms_use_general_renderer(self):
        svg = OVERLAP.replace('id="fills"', 'id="fills" transform="translate(7 4)"')
        expected = Drawing(svg).raster_ids(svg, 97)
        with patch(FastDrawing.__module__ + "._draw", side_effect=AssertionError):
            np.testing.assert_array_equal(FastDrawing(svg).raster_ids(svg, 97), expected)

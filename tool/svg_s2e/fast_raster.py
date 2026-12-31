"""Cairo ownership maps for the fixed-plane exporter used by the game."""
from copy import deepcopy
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import cairocffi as cairo
import numpy as np

if __package__:
    from .paint_topology import Drawing, NS, join, rings
else:
    from paint_topology import Drawing, NS, join, rings


_PATH_ATTRS = {"id", "d", "fill", "fill-rule", "stroke", "data-region-idx",
               "data-members", "data-color-id", "shape-rendering"}
_RECT_ATTRS = {"id", "x", "y", "width", "height", "fill"}


def _fixed_paths(root):
    """Only bypass the general SVG renderer for plain, opaque fills."""
    if (root.tag != f"{{{NS}}}svg"
            or root.attrib.keys() - {"width", "height", "viewBox"}):
        return None
    w, h = root.get("width"), root.get("height")
    if root.get("viewBox") not in (None, f"0 0 {w} {h}"):
        return None
    # Drawing.raster_ids paints every background rect black, removes the
    # ink layer and overwrites each numbered path's fill and shape-rendering.
    children = [node for node in root if node.get("id") != "ink"]
    if len(children) == 2:
        background = children.pop(0)
        if (background.tag != f"{{{NS}}}rect" or len(background)
                or background.attrib.keys() - _RECT_ATTRS):
            return None
    if len(children) != 1:
        return None
    fills = children[0]
    if fills.tag != f"{{{NS}}}g" or fills.attrib != {"id": "fills"}:
        return None
    paths = []
    for pos, node in enumerate(fills):
        if pos == 0 and node.tag == f"{{{NS}}}rect":
            if len(node) or node.attrib.keys() - _RECT_ATTRS:
                return None
            continue
        if (node.tag != f"{{{NS}}}path" or len(node)
                or node.attrib.keys() - _PATH_ATTRS
                or node.get("stroke", "none") != "none"
                or "data-region-idx" not in node.attrib):
            return None
        idx = int(node.get("data-region-idx"))
        if not 0 <= idx <= 0xffffff:
            return None
        paths.append((idx, node.get("d", ""), node.get("fill-rule") == "evenodd"))
    return paths


class _Path(dict):
    """CairoSVG attaches marker vertices to its path node."""


def _draw(ctx, paths, loops):
    ctx.set_antialias(cairo.ANTIALIAS_NONE)
    for idx, d, evenodd in paths:
        ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD if evenodd else cairo.FILL_RULE_WINDING)
        ctx.set_source_rgb((idx >> 16) / 255, ((idx >> 8) & 255) / 255, (idx & 255) / 255)
        if "A" in d:
            # Preserve CairoSVG's radius correction, rotation, sweep and
            # arc-specific flattening tolerance, including mixed A/C paths.
            from cairosvg.path import path

            ctx.save()
            path(SimpleNamespace(context=ctx), _Path(d=d))
            ctx.fill()
            ctx.restore()
            continue
        if d not in loops:
            loops[d] = list(rings(d))
        for loop in loops[d]:
            if not loop:
                continue
            ctx.move_to(*loop[0].a)
            for side in loop:
                if side.params:
                    ctx.curve_to(*side.params, *side.b)
                else:
                    ctx.line_to(*side.b)
            ctx.close_path()
        ctx.fill()


class FastDrawing(Drawing):
    """Use the original conflict checks and topology, replacing only rendering."""

    def __init__(self, svg):
        super().__init__(svg)
        # Key by path data, not region ID. Unioning adjacent faces keeps
        # the representative's ID but changes its outline and may add holes.
        self._loops_by_d = {node.get("d"): self.loops[i] for i, node in self.nodes.items()}
        self._source = svg
        self._source_paths = _fixed_paths(self.root)
        self._joined = {}
        self._last_export = None
        self._last_frame = None

    def export(self, groups, colors):
        """Reuse unchanged splices across conflict retries and recoloring."""
        if self._source_paths is None:
            return super().export(groups, colors)
        root = deepcopy(self.root)
        ink = root.find("./*[@id='ink']")
        if ink is not None:
            root.remove(ink)
        fills = root.find("./*[@id='fills']")
        del fills[1:]
        paths = []
        for i in sorted(groups, key=self.order.get):
            members = tuple(sorted(groups[i]))
            if len(members) == 1:
                d = self.nodes[i].get("d")
            else:
                if members not in self._joined:
                    self._joined[members] = join(self, members)
                d = self._joined[members]
            ET.SubElement(fills, f"{{{NS}}}path", {
                "id": "r"+str(i), "data-region-idx": str(i), "fill": colors[i],
                "data-members": " ".join(map(str, members)), "fill-rule": "evenodd",
                "stroke": "none", "d": d})
            paths.append((i, d, True))
        svg = ET.tostring(root, encoding="unicode")
        self._last_export = svg, paths
        return svg

    def conflicts(self, groups, svg, *, touched=None):
        # Populate the original buffers without serializing the entire source
        # (including ink) twice. Keep Drawing's two-scale ownership checks.
        for width in {int(self.root.get("width")), 390 * 4}:
            if width not in self.buffers:
                self.buffers[width] = self.raster_ids(self._source, width)
        return super().conflicts(groups, svg, touched=touched)

    def raster_ids(self, svg, width):
        root = self.root
        if svg is self._source:
            paths = self._source_paths
        elif self._last_export is not None and svg is self._last_export[0]:
            paths = self._last_export[1]
        else:
            root = ET.fromstring(svg)
            paths = _fixed_paths(root)
        if paths is None:
            return super().raster_ids(svg, width)
        w, h = float(root.get("width")), float(root.get("height"))
        # The final color pass needs the same phone-scale ownership as the
        # last accepted geometry. Paint order, IDs, fill rules and outlines
        # all participate in equality. Keep only one such map per drawing.
        cache = width == 390 * 4 and svg is not self._source
        key = w, h, paths
        if cache and self._last_frame is not None and key == self._last_frame[0]:
            return self._last_frame[1].copy()
        height = round(width * h / w)
        # Match the default xMidYMid meet transform *after* height rounding.
        # Scaling axes independently shifts subpixel boundaries in portraits.
        scale = min(width / w, height / h)
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        ctx = cairo.Context(surface)
        ctx.scale(scale, scale)
        ctx.translate((width / scale - w) / 2, (height / scale - h) / 2)
        _draw(ctx, paths, self._loops_by_d)
        surface.flush()
        # Cairo stores native-endian ARGB words. With crisp, opaque fills,
        # the low 24 bits are the region ID, including zero for background.
        words = np.frombuffer(surface.get_data(), np.int32).reshape(height, width)
        result = words & 0xffffff
        if cache:
            self._last_frame = key, result.copy()
        return result

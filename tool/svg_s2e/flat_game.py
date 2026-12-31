"""Outline-free PNG -> shared color boundaries -> playable Level v2."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import flat_native, paint_level as paint
from .fast_outlines import outlines
from .fast_raster import FastDrawing
from .flat_partition import MAX_PIXELS, partition


def _assist_specks(level):
    """Keep highlight pixels in the art. Do not require a sub-8px tap at 12x."""
    scale = 390 / level["width"]
    palette = level["palette"]
    keep = []
    for r in level["regions"]:
        entry = palette[r["colorId"]-1]
        if (24 * scale * r["r"] < 8 and r["area"] * scale**2 < 4
                and entry["count"] > 1):
            entry["count"] -= 1
            level["autoRegions"].append(r["id"])
        else:
            keep.append(r)
    if level["autoRegions"]:
        for c in palette:
            c["indices"] = []
        for index, r in enumerate(keep):
            palette[r["colorId"]-1]["indices"].append(index)
        level["regions"] = keep
        level["meta"].update(regionCount=len(keep), autoRegionCount=len(level["autoRegions"]))


def _fit(planar, labels, scale, tighten):
    graph = planar.trace(labels)
    for i, edge in enumerate(graph.edges, 1):
        if edge.left and edge.right:
            # Refit only the boundaries that still intersect after analytic
            # repair. Start from the original graph so incident nodes agree.
            factor = tighten.get(i, 1.)
            edge.segments = planar.fit_edge(edge.points, edge.closed, scale*factor,
                                            tol=1.12*factor, straight=.93*factor, angle=35,
                                            anchored=edge.anchored)
        else:
            # The canvas is a clip boundary. Keep its corners exact.
            delta = np.diff(edge.points, axis=0)
            bends = np.flatnonzero((delta[1:] != delta[:-1]).any(axis=1)) + 1
            points = edge.points[np.r_[0, bends, len(edge.points) - 1]]
            edge.segments = [planar.Segment(a, b) for a, b in zip(points, points[1:])]
    return graph


def trace(labels, colors, budget=48):
    planar, untangle, native = flat_native.engine()
    scale = 1.45
    tighten = {}
    for factor in (.65, .4, .35, .3, None):
        graph = _fit(planar, labels, scale, tighten)
        issues = untangle(graph, scale)
        if not issues:
            break
        if factor is None:
            raise ValueError("Unresolved intersections in color boundaries")
        for a, _, b, _, _ in issues:
            tighten[a] = tighten[b] = factor
    colors = colors.copy()
    colors[0] = colors[np.bincount(labels.ravel()).argmax()]
    raw, _, _, _ = planar._serialize(graph, colors, 0, labels.shape, "#111111",
                                     1., True, [], scale, {}, "#ffffff", True)
    drawing = FastDrawing(raw)
    groups = {i: {i} for i in drawing.nodes}
    result = drawing.export(groups, {i: el.get("fill") for i, el in drawing.nodes.items()})
    raster = drawing.raster_ids(result, paint.SAMPLE_WIDTH)
    area = np.bincount(raster.ravel(), minlength=max(groups, default=0)+1)
    # All in-canvas labels are positive, including the actual background.
    # ID 0 is only the backing rectangle. Rasterizing opposite cubics can
    # leave isolated samples there due to subpixel rounding. Never turn the
    # backing rectangle into a click target. Reject substantive coverage loss.
    if area[0] and cv2.erode(np.uint8(raster == 0), None).any():
        raise ValueError("Uncovered area in the flat subdivision")
    area[0] = 0
    prepared = paint.prepare_regions(groups, result, raster, area,
                                     outline_builder=lambda fills: outlines(fills, drawing))
    prepared.source_svg = raw
    level = prepared.level(max_colors=budget, merge_distance=0)
    level["meta"].update(engine="svg_s2e.flat_game", nativeFit=native,
                         sharedSegments=sum(len(e.segments) for e in graph.edges),
                         crossings=0, fitScale=scale, refittedEdges=len(tighten))
    _assist_specks(level)
    return level


def read_redraw(redraw: Path):
    with Image.open(redraw, formats=["PNG"]) as image:
        w, h = image.size
        if max(w, h) > 4 * min(w, h) or w*h > MAX_PIXELS:
            raise ValueError("Unsupported flat illustration dimensions")
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"),
                                          image.convert("RGBA"))
        return np.asarray(image.convert("RGB"))


def build_level(redraw: Path, *, budget=48):
    return trace(*partition(read_redraw(redraw), budget), budget)

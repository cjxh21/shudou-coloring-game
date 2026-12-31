"""Offline entry point for a choose-color, paint-one-region game.

build_level(redraw) uses the pinned photo engine. level_from_svg() accepts
the same trusted fixed-plane SVG directly. No photo name affects inference.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import tempfile
import threading
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

if __package__:
    from .paint_merge import Drawing, MODES, merged_faces
    from .paint_contours import cubics, flatten
    from .paint_topology import rings
else:
    from paint_merge import Drawing, MODES, merged_faces
    from paint_contours import cubics, flatten
    from paint_topology import rings

SCHEMA = "paint-level-v2"
SAMPLE_WIDTH = 1560
DEFAULT_DISTANCE = 7
GAME_MAX_COLORS = 64
_ENGINE_LOCK = threading.Lock()
_engine = None


def _frozen_engine():
    global _engine
    with _ENGINE_LOCK:
        if _engine is None:
            if __package__:
                from . import export_photo_cases as backend
            else:
                import export_photo_cases as backend
            temp = None
            folder = backend.FREEZE
            if not folder.is_dir():
                temp = tempfile.TemporaryDirectory(prefix="paint_engine_")
                folder = backend.snapshot_from_git(Path(temp.name))
            _engine = backend.load_engine(folder), backend.H3, temp
    return _engine


def _vectorize(path, **overrides):
    convert, settings, _ = _frozen_engine()
    return convert(path, **{**settings, **overrides})[0]


def _rgb(hex_value):
    return list(bytes.fromhex(hex_value[1:]))


def _lab(colors):
    rgb = np.float32([_rgb(c) for c in colors])[:, None, :] / 255
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[:, 0]


def _quantize(values, areas, max_colors, separation):
    """Choose well separated, actual paint colors, weighted by visible area.

    Seed the most prevalent tone first. Diminishing area weights let a small
    accent compete with a large patch. Then refine the centers on the observed
    colors. Never spend the spare budget on near duplicates.
    """
    if max_colors is not None and (type(max_colors) is not int or max_colors < 1):
        raise ValueError("max_colors must be a positive integer or None")
    if not math.isfinite(separation) or separation < 0:
        raise ValueError("merge_distance must be nonnegative and finite")
    n = len(values)
    weights = np.sqrt(areas)
    seeds = []
    nearest = np.full(n, np.inf)
    k = int(areas.argmax())
    while True:
        seeds.append(k)
        nearest = np.minimum(nearest, np.linalg.norm(values-values[k], axis=1))
        if len(seeds) == max_colors or not nearest.max() or nearest.max() < separation:
            break
        priority = np.where(nearest >= separation, nearest**2 * weights**.5, -1)
        k = int(priority.argmax())

    def assign():
        return np.argmin(np.linalg.norm(values[:, None] - values[seeds], axis=2), axis=1)

    # Keep the original coverage guarantee during refinement unless the caller
    # imposed a tighter color budget than the picture requires.
    bound = max(float(nearest.max()), separation)
    for _ in range(10):
        labels = assign()
        past = seeds.copy()
        for j in range(len(seeds)):
            candidates = np.flatnonzero(labels == j)
            center = np.average(values[candidates], axis=0, weights=weights[candidates])
            choices = np.argsort(np.linalg.norm(values[candidates]-center, axis=1), kind="stable")
            others = seeds[:j] + seeds[j+1:]
            for index in candidates[choices]:
                if np.max(np.linalg.norm(values[candidates]-values[index], axis=1)) > bound:
                    continue
                if not others or np.min(np.linalg.norm(values[others]-values[index], axis=1)) >= separation:
                    seeds[j] = int(index)
                    break
        if past == seeds:
            break
    # Put widely used colors first. Stable sorting fixes numbering on ties.
    labels = assign()
    order = np.argsort(-np.bincount(labels, weights=areas), kind="stable")
    return np.array(seeds)[order], np.argsort(order)[labels] + 1


def _interiors(ids, width, height, size):
    """Find an interior label/hint position even on a crescent or a ring."""
    h, w = ids.shape
    codes = ids.astype(np.float32)
    inside = cv2.erode(codes, None, borderType=cv2.BORDER_CONSTANT, borderValue=-1) == cv2.dilate(codes, None)
    depth = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
    peak = np.zeros(size, np.float32)
    np.maximum.at(peak, ids, depth)
    # Prefer the middle of a plateau over its first pixel in scan order.
    positions = np.flatnonzero(depth == peak[ids])
    labels = ids.ravel()[positions]
    counts = np.bincount(labels, minlength=size)
    ordered = positions[np.argsort(labels, kind="stable")]
    best = np.maximum(0, counts.cumsum() - 1 - counts//2)
    rows, cols = np.divmod(ordered[best], w)
    return np.column_stack(((cols+.5)*width/w, (rows+.5)*height/h, (peak+.5)*min(width/w,height/h)))


def _outlines(node):
    outlines = []
    for loop in rings(node.get("d")):
        points = []
        for side in loop:
            for segment in cubics(side):
                if segment.params:
                    p, q = segment.params[:2], segment.params[2:]
                    points.extend(flatten(complex(*segment.a), complex(*p),
                                          complex(*q), complex(*segment.b), .01))
                else:
                    points.append(segment.b)
        if points:
            outlines.append(np.float32(points))
    return outlines


def _verify_spots(fills, raster, width, height, spots, area, *, outlines=None):
    """Refine raster peaks against even-odd curves and all later occluders.

    A tapered slit narrower than a raster pixel can pass straight through
    a distance-transform maximum. Test the vector paint order independently.
    """
    if outlines is None:
        outlines = [_outlines(node) for node in fills]
    bounds = np.array([cv2.boundingRect(np.vstack(loops)) if loops else (0, 0, 0, 0)
                       for loops in outlines])
    left, top, right, bottom = bounds.T
    right += left
    bottom += top
    sx, sy = width / raster.shape[1], height / raster.shape[0]
    for i, node in enumerate(fills):
        region = int(node.get("data-region-idx"))
        if not area[region]:
            continue
        if not outlines[i]:
            raise ValueError(f"Missing outline for region {region}")
        x, y, radius = map(float, spots[region])

        def clearance(x, y):
            margin = min(x, y, width-x, height-y)
            if margin <= 0:
                return -1.
            near = ((left <= x+radius) & (right >= x-radius)
                    & (top <= y+radius) & (bottom >= y-radius))
            if not near[i]:
                return -1.
            for j in np.flatnonzero(near[i:])+i:
                distances = [cv2.pointPolygonTest(p, (x, y), True) for p in outlines[j]]
                inside = sum(d > 0 for d in distances) % 2
                if inside != (j == i):
                    return -1.
                margin = min(margin, *(abs(d) for d in distances))
            return margin

        r = clearance(x, y)
        if r < min(.5, .8*radius):
            # Search other lobes first. Then improve the best visible point
            # locally, including subpixel moves on tiny islands.
            rows, cols = np.where(raster == region)
            for k in np.linspace(0, len(rows)-1, min(len(rows), 64), dtype=int):
                u, v = (cols[k]+.5)*sx, (rows[k]+.5)*sy
                candidate = clearance(u, v)
                if candidate > r:
                    x, y, r = u, v, candidate
            for step in (max(sx, sy), max(sx, sy)/2, max(sx, sy)/4, max(sx, sy)/8):
                cx, cy = x, y
                for dx in (-step, 0, step):
                    for dy in (-step, 0, step):
                        u, v = cx+dx, cy+dy
                        candidate = clearance(u, v)
                        if candidate > r:
                            x, y, r = u, v, candidate
        if r <= .01:
            raise ValueError(f"No verified interior point in region {region}")
        spots[region] = x, y, min(radius, r)


def color_plan(colors, areas, max_colors, merge_distance):
    """Quantize once. Geometry can then be joined without moving any color."""
    values = _lab(colors)
    seeds, labels = _quantize(values, areas, max_colors, merge_distance)
    errors = np.linalg.norm(values-values[seeds[labels-1]], axis=1)
    info = dict(maxColors=max_colors, sourceColorCount=len(set(colors)), mergeDistance=merge_distance,
                colorError=dict(mean=round(float(np.average(errors, weights=areas)), 4),
                                worst=round(float(errors.max()), 4),
                                overBudgetArea=round(float(np.average(errors > merge_distance, weights=areas)), 6)))
    return [colors[i] for i in seeds], labels, info


@dataclass
class Prepared:
    """Geometry shared by previews with different color budgets."""
    svg: str
    regions: list[dict]
    colors: list[str]
    areas: np.ndarray
    excluded: list[int]
    source_svg: str | None = None

    def level(self, *, max_colors=None, merge_distance=DEFAULT_DISTANCE, name="选色填涂"):
        return self.pack(*color_plan(self.colors, self.areas, max_colors, merge_distance), name)

    def pack(self, swatches, labels, info, name):
        palette = []
        for k, color in enumerate(swatches, 1):
            indices = np.flatnonzero(labels == k).tolist()
            palette.append(dict(id=k, hex=color, count=len(indices), indices=indices))
        root = ET.fromstring(self.svg)
        nodes = {int(el.get("data-region-idx")): el for el in root.findall(".//*[@data-region-idx]")}
        regions = []
        for region, label in zip(self.regions, labels):
            el = nodes[region["id"]]
            el.set("data-color-id", str(label))
            el.set("fill", palette[label-1]["hex"])
            regions.append(dict(region, members=region["members"].copy(), colorId=int(label)))
        svg = ET.tostring(root, encoding="unicode")
        # Storage is indexed by block position. Changing order, geometry or
        # labels must not replay a save belonging to another board.
        key = hashlib.sha256((SCHEMA+"\n"+svg).encode()).hexdigest()[:24]
        meta = dict(engine="svg_s2e.paint_level", regionCount=len(regions), autoRegionCount=0,
                    colorCount=len(palette), excludedRegionIds=self.excluded.copy(), **info)
        level = dict(version=2, id="paint_"+key, name=name, meta=meta, hasInk=False,
                     width=int(root.get("width")), height=int(root.get("height")),
                     svg=svg, palette=palette, regions=regions, autoRegions=[])
        if self.source_svg is not None:
            level["sourceSvg"] = self.source_svg
        return level


def prepare_svg(svg, *, rgb=None, mode="balanced"):
    """Merge adjacent regions before reducing the number of color choices."""
    drawing = Drawing(svg)
    groups, _, result, raster, area = merged_svg(drawing, svg, mode, rgb)
    return prepare_regions(groups, result, raster, area)


def merged_svg(drawing, svg, mode, rgb):
    lab, groups = merged_faces(drawing, mode, rgb)
    # 0 is reserved for the base behind all explicit faces.
    raw = drawing.buffers.get(SAMPLE_WIDTH)
    if raw is None:
        raw = drawing.raster_ids(svg, SAMPLE_WIDTH)
    old_area = np.bincount(raw.ravel(), minlength=max(drawing.nodes, default=0)+1)
    colors = {}
    for i, members in groups.items():
        ids = sorted(members)
        samples = np.array([lab[j] for j in ids])
        mean = np.average(samples, axis=0, weights=np.maximum(old_area[ids], 1))
        j = ids[int(np.argmin(np.linalg.norm(samples-mean, axis=1)))]
        colors[i] = drawing.nodes[j].get("fill")
    result = drawing.export(groups, colors)
    raster = drawing.raster_ids(result, SAMPLE_WIDTH)
    area = np.bincount(raster.ravel(), minlength=len(old_area))
    return groups, colors, result, raster, area


def prepare_regions(groups, result, raster, area, *, outline_builder=None):
    root = ET.fromstring(result)
    width, height = (int(root.get(s)) for s in ("width", "height"))
    spots = _interiors(raster, width, height, len(area))
    fills = root.find("./*[@id='fills']")
    # Level v2 reserves rects for decoration. A visible ground color must
    # instead participate in hit testing and progress like every other path.
    base = fills[0]
    base.tag = base.tag.removesuffix("rect")+"path"
    base.attrib = {"id": "r0", "data-region-idx": "0", "fill": base.attrib["fill"],
                   "d": f"M 0 0 L {width} 0 L {width} {height} L 0 {height} Z", "stroke": "none"}
    outlines = outline_builder(fills) if outline_builder else None
    _verify_spots(fills, raster, width, height, spots, area, outlines=outlines)
    regions, pigments, excluded = [], [], []
    pixel_area = width*height/raster.size
    for el in fills:
        i = int(el.attrib["data-region-idx"])
        if not area[i]:
            # Keep original drawing order but never require a zero-area click.
            del el.attrib["data-region-idx"]
            if i:
                excluded.extend(sorted(groups[i]))
            continue
        x, y, radius = spots[i]
        regions.append(dict(id=i, members=sorted(groups[i]) if i else [],
                            x=round(float(x), 5), y=round(float(y), 5), r=round(float(radius), 4),
                            area=float(area[i]*pixel_area)))
        pigments.append(el.attrib["fill"].upper())
    return Prepared(ET.tostring(root, encoding="unicode"), regions, pigments,
                    area[[b["id"] for b in regions]], excluded)


def level_from_svg(svg, *, max_colors=None, merge_distance=DEFAULT_DISTANCE,
                   mode="balanced", rgb=None, name="选色填涂"):
    return prepare_svg(svg, rgb=rgb, mode=mode).level(
        max_colors=max_colors, merge_distance=merge_distance, name=name)


def _game_input(rgb):
    """Choose stroke and seed scales from the redraw, without image-specific rules.

    Thick monoline ink often seeds long, near-black fill targets using the
    thin-pen settings. Use local maxima of the dark interior distance to
    estimate the pen radius. Keep broad strokes at native resolution. For
    fine, textured art, average down before finding flat color plateaus.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    depth = cv2.distanceTransform((gray < 60).astype(np.uint8), cv2.DIST_L2, 5)
    peaks = depth[(depth > 0) & (depth == cv2.dilate(depth, None))]
    if len(peaks) >= 64 and np.median(peaks) >= 2:
        return rgb, dict(solid_radius_px=7.2, min_region_area=36)
    scale = 1024 / max(gray.shape)
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return rgb, dict(solid_radius_px=4.6, min_region_area=44)


def prepare_redraw(redraw, *, mode=None, game=False):
    path = Path(redraw)
    with Image.open(path, formats=["PNG"]) as image:
        rgb = np.array(image.convert("RGB"))
    sampled, options = _game_input(rgb) if game else (rgb, {})
    if sampled is rgb:
        svg = _vectorize(path, **options)
    else:
        with tempfile.TemporaryDirectory(prefix="paint_sample_") as tmp:
            small = Path(tmp) / "input.png"
            Image.fromarray(sampled).save(small)
            svg = _vectorize(small, **options)
    prepared = prepare_svg(svg, rgb=sampled, mode=mode or ("game" if game else "balanced"))
    if game:
        # Preserve the actual pre-merge output, including its original ink.
        prepared.source_svg = svg
    return prepared


def build_level(redraw, *, max_colors=None, merge_distance=DEFAULT_DISTANCE,
                mode=None, name="选色填涂", game=False):
    if game and max_colors is None:
        max_colors = GAME_MAX_COLORS
    return prepare_redraw(redraw, mode=mode, game=game).level(
        max_colors=max_colors, merge_distance=merge_distance, name=name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Redraw PNG or trusted fixed-plane SVG")
    parser.add_argument("output", type=Path)
    parser.add_argument("--colors", type=int, help="Optional maximum palette size")
    parser.add_argument("--merge-distance", type=float, default=DEFAULT_DISTANCE,
                        help="CIE76 distance for nearby colors, 0 retains original colors")
    parser.add_argument("--name", default="选色填涂")
    parser.add_argument("--mode", choices=MODES, default="balanced")
    parser.add_argument("--flutter", type=Path, help="Also export a Flutter decodePicture JSON")
    args = parser.parse_args()
    if len({p.resolve() for p in (args.source, args.output, args.flutter) if p}) != (3 if args.flutter else 2):
        parser.error("Input and output paths must differ")
    if args.source.suffix.lower() == ".svg":
        prepared = prepare_svg(args.source.read_bytes(), mode=args.mode)
    else:
        prepared = prepare_redraw(args.source, mode=args.mode)
    level = prepared.level(max_colors=args.colors, merge_distance=args.merge_distance, name=args.name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(level, ensure_ascii=False), encoding="utf8")
    if args.flutter:
        if __package__:
            from .paint_flutter import to_flutter_picture
        else:
            from paint_flutter import to_flutter_picture
        picture = to_flutter_picture(level)
        args.flutter.parent.mkdir(parents=True, exist_ok=True)
        args.flutter.write_text(json.dumps(picture, ensure_ascii=False), encoding="utf8")
    print(level["id"], len(level["palette"]), "colors", len(level["regions"]), "regions")

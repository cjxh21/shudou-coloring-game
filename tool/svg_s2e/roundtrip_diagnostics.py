"""Supplementary SVG diagnostics. These never change the benchmark verdict.

The reference canvas is 512 px. Rasterize both drawings with the same 1 px
pen at 2x, retaining filled silhouettes as occluders. Report the worse of
the two directional distance percentiles. Each outlier rate is relative
to the ink of the drawing being sampled, in percent, not a fraction.
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import cairosvg
import cv2
import numpy as np

if __package__:
    from .roundtrip_bench import evaluate_roundtrip as ev
else:
    from roundtrip_bench import evaluate_roundtrip as ev

SCALE = 2
SIZE = 512 * SCALE
TOLERANCE_PX = 2.0


def _side(a, b):
    return (a, b) if a < b else (b, a)


def _covers_chord(chord, strokes):
    """Require one straight ink segment to cover the complete closure."""
    if chord in strokes:
        return True
    # path_d merges collinear sides through T junctions. Each coordinate of
    # both the vertex and the interpolated through line was independently
    # rounded to .001 SVG units. Bound the cross product by just that combined
    # rounding error. Never extend a segment longitudinally to bridge a gap.
    for start, end in strokes:
        dx, dy = end[0] - start[0], end[1] - start[1]
        for point in chord:
            if point == start or point == end:
                continue
            x, y = point[0] - start[0], point[1] - start[1]
            if not 0 < x*dx + y*dy < dx*dx + dy*dy:
                break
            if abs(x*dy - y*dx) >= .001 * (abs(dx) + abs(dy)):
                break
        else:
            return True
    return False


def _geometry(node):
    """Return the evaluator's explicit segment count, straight sides and gaps."""
    tag = ev.local_tag(node.tag)
    if tag == "path":
        segments, counts = ev._parse_path_segments(node.get("d", ""))
        count = sum(counts.get(k, 0) for k in "LHVCSQTA")
        sides, ends = set(), {}
        for seg in segments:
            a, b = seg["p0"], seg["p1"]
            if seg["kind"] == "L":
                sides.add(_side(a, b))
            ends.setdefault(seg["subpath"], [a, b])[1] = b
        return count, sides, {_side(a, b) for a, b in ends.values() if a != b}
    if tag in ("rect", "circle", "ellipse"):
        return 4, set(), set()
    if tag == "line":
        points = [tuple(ev.parse_float(node.get(k + i)) for k in "xy") for i in "12"]
    else:
        points = ev._parse_points_attr(node.get("points", ""))
        if tag == "polygon" and points:
            points.append(points[0])
    sides = {_side(a, b) for a, b in zip(points, points[1:])}
    gaps = {_side(points[0], points[-1])} if points and points[0] != points[-1] else set()
    return max(0, len(points) - 1), sides, gaps


def geometry_cost(svg):
    """A second count including true closures and all visible instances.

    Count the actual sides of a rounded box and two half-arcs per ellipse
    on both sides of the comparison. A fill and stroke on the same element
    share one path. A separate use instance has its own expanded cost.
    """
    root = ET.fromstring(svg)
    box = ev.get_viewbox(root)
    by_id = {n.get("id"): n for n in root.iter() if n.get("id")}
    stored = instances = 0

    def size(node, paint):
        tag = ev.local_tag(node.tag)
        if tag == "rect":
            if ev.is_background_rect(node, box) and paint.get("stroke", "none") == "none":
                return 0
            return 8 if max(ev.parse_float(node.get(k)) for k in ("rx", "ry")) > 0 else 4
        if tag in ("circle", "ellipse"):
            return 2
        if tag == "path":
            parts, _ = ev._parse_path_segments(node.get("d", ""))
            ends = {}
            for p in parts:
                ends.setdefault(p["subpath"], [p["p0"], p["p1"]])[1] = p["p1"]
            implicit = 0
            if paint.get("fill", "black") != "none":
                implicit = sum(a != b for a, b in ends.values())
            return len(parts)+implicit
        return _geometry(node)[0]

    def visit(node, inherited):
        nonlocal stored, instances
        paint = ev.get_effective_paint(node, inherited)
        tag = ev.local_tag(node.tag)
        if tag == "use":
            target = node.get("href") or node.get("{http://www.w3.org/1999/xlink}href", "")
            ref = by_id[target.removeprefix("#")]
            instances += size(ref, ev.get_effective_paint(ref, paint))
        elif tag in ev.GEOM_TAGS:
            stored += size(node, paint)
        for child in node:
            visit(child, paint)

    visit(root, {})
    return stored, stored+instances


def _visible_ink(path: Path, *, count=False):
    root = ET.parse(path).getroot()
    viewbox = ev.get_viewbox(root)
    width = str(2 * viewbox[2] / SIZE)
    # Snapshot the referenced geometry before normalizing the original. A
    # scaled fill can reference a path inheriting its stroke from #ink. The
    # instance inherits #fills paint, so it must not duplicate that stroke.
    targets = {el.get("id"): copy.deepcopy(el) for el in root.iter()
               if el.get("id") and ev.local_tag(el.tag) in ev.GEOM_TAGS}
    strokes = set()
    fills = []
    ink_segments = 0

    def visit(node, inherited):
        nonlocal ink_segments
        tag = ev.local_tag(node.tag)
        if tag in ("defs", "symbol", "clippath", "mask") or node.get("display") == "none":
            return
        paint = ev.get_effective_paint(node, inherited)
        if ev.parse_float(paint.get("opacity"), 1) <= 0:
            return
        instance = tag == "use"
        if instance:
            href = node.get("href") or node.get("{http://www.w3.org/1999/xlink}href", "")
            ref = targets.get(href.removeprefix("#"))
            if ref is None:
                return
            paint = ev.get_effective_paint(ref, paint)
            # Replace the local reference with its geometry in painter order.
            shift = f"translate({node.get('x', '0')} {node.get('y', '0')})"
            transform = f"{node.get('transform', '')} {shift} {ref.get('transform', '')}"
            node.tag = ref.tag
            node.attrib = dict(ref.attrib, transform=transform)
            node.attrib.pop("id", None)
            tag = ev.local_tag(node.tag)
        if tag not in ev.GEOM_TAGS:
            for child in node:
                visit(child, paint)
            return

        filled = (tag != "line" and paint.get("fill", "black").lower() not in ("none", "transparent")
                  and ev.parse_float(paint.get("fill-opacity"), 1) > 0)
        ink = (ev.is_dark_rgb(ev.parse_color(paint.get("stroke")))
               and ev.parse_float(paint.get("stroke-width"), 1) > 0
               and ev.parse_float(paint.get("stroke-opacity"), 1) > 0)
        if count and (ink or filled) and not (ev.is_background_rect(node, viewbox) and not ink):
            n, sides, gaps = _geometry(node)
            if ink:
                ink_segments += n
                strokes.update(sides)
            if filled:
                fills.append((n, gaps, instance))
        style = ev.parse_style(node.attrib.pop("style", ""))
        for key in ("fill-rule", "stroke-linecap", "stroke-linejoin"):
            if key in style:
                node.set(key, style[key])
        node.attrib.pop("vector-effect", None)
        node.set("fill", "white" if filled else "none")
        node.set("stroke", "black" if ink else "none")
        node.set("stroke-width", width)

    visit(root, {})
    # Scalable previews may leave exactly one straight chord implicit in a
    # <use> fill. It is closed only when a real stroke supplies that side.
    closed = sum(bool(n) and (not gaps or (ref and len(gaps) == 1
                                         and _covers_chord(next(iter(gaps)), strokes)))
                 for n, gaps, ref in fills)
    raw = cairosvg.svg2png(bytestring=ET.tostring(root), output_width=SIZE,
                          output_height=SIZE, background_color="white")
    mask = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE) < 128
    return mask, ink_segments, closed, len(fills)


def _distance(source, target):
    """P95, maximum and percentage of source ink farther than the tolerance."""
    dt = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 5)
    errors = dt[source] / SCALE
    return (float(np.percentile(errors, 95)), float(errors.max()),
            100 * float(np.mean(errors > TOLERANCE_PX)))


def measure(gt: Path, pred: Path, rep: dict) -> dict:
    """Read counts from evaluate_pair and add independent visible-ink checks."""
    ref, *_ = _visible_ink(gt)
    out, ink_segments, closed, fills = _visible_ink(pred, count=True)
    if ref.any() and out.any():
        a95, amax, missing = _distance(ref, out)
        b95, bmax, extra = _distance(out, ref)
        p95, maximum = round(max(a95, b95), 3), round(max(amax, bmax), 3)
    else:
        # The nearest point in an empty drawing is undefined.
        p95 = maximum = None
        missing, extra = (100.0 if ref.any() else 0.0), (100.0 if out.any() else 0.0)

    parsimony = rep["parsimony"]
    topology = rep["topology"]
    ends = topology["endpoints"]
    issues = []
    for key, name in (("closed_loops", "闭环"), ("endpoints", "开口端点")):
        item = topology[key]
        if item["pred"] != item["gt"]:
            issues.append(f"{name}由 {item['gt']} 个变为 {item['pred']} 个")
    if closed < fills:
        issues.append(f"{fills - closed} 个填色区未闭合")
    if p95 is not None and p95 > 1:
        issues.append(f"墨线偏差 P95 达 {p95:.2f} px")
    if maximum is not None and maximum > 4:
        issues.append(f"局部墨线偏差达 {maximum:.2f} px")
    if missing > 1:
        issues.append(f"漏笔 {missing:.2f}%")
    if extra > 1:
        issues.append(f"多笔 {extra:.2f}%")
    return {
        "segments": parsimony["pred_ref_segments"],
        "gt_segments": parsimony["gt_ref_segments"],
        "ink_segments": ink_segments,
        "p95_px": p95,
        "max_px": maximum,
        "extra_ink_pct": round(extra, 3),
        "missing_ink_pct": round(missing, 3),
        "open_ends": ends["pred"],
        "gt_open_ends": ends["gt"],
        "closed_fills": closed,
        "fills": fills,
        "issues": issues,
    }

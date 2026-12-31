"""Fit and validate shared color boundaries for the outline-free game."""
import sys

import cv2
import numpy as np

from . import flat_native, paint_level as paint
from .fast_outlines import outlines
from .fast_raster import FastDrawing
from .paint_contours import cubics, Side


def _polyline(planar, edge):
    p = edge.points
    delta = np.diff(p, axis=0)
    turns = np.flatnonzero((delta[1:] != delta[:-1]).any(axis=1)) + 1
    chain = p[np.r_[0, turns, len(p)-1]]
    return [planar.Segment(a, b) for a, b in zip(chain, chain[1:])]


def _tiny(planar, edge):
    """Only for a single turn or an island with perimeter at most 8 px."""
    if not edge.left or not edge.right or len(edge.points) < 3:
        return _polyline(planar, edge)
    p = edge.points
    delta = np.diff(p, axis=0)
    turns = np.flatnonzero((delta[1:] != delta[:-1]).any(axis=1)) + 1
    free = edge.closed and not edge.anchored
    if free:
        if np.any(delta[0] != delta[-1]):
            turns = np.r_[0, turns]
        else:
            free = False
    start = p[0] if not free else .5*(p[0]+p[-2])
    last = start
    result = []
    for i in turns:
        corner = p[i]
        a = .5*(corner + p[i-1 if i else -2])
        b = .5*(corner + p[i+1])
        if not np.array_equal(last, a):
            result.append(planar.Segment(last, a))
        result.append(planar.Segment(a, b, ((a+2*corner)/3, (b+2*corner)/3)))
        last = b
    end = start if free else p[-1]
    if not np.array_equal(last, end):
        result.append(planar.Segment(last, end))
    return result


def _fit(planar, e, scale):
    if not e.left or not e.right:
        return _polyline(planar, e)
    if len(e.points) < 4 or (e.closed and len(e.points) <= 9):
        return _tiny(planar, e)
    segments = planar.fit_edge(e.points, e.closed, scale, tol=.76, straight=.68,
                               angle=35, anchored=e.anchored)
    if not any(s.arc for s in segments):
        return segments
    # Convert fitted ellipse arcs once, so both sides use the identical
    # cubic controls through the intersection test and browser rendering.
    result = []
    for s in segments:
        if s.arc:
            for part in cubics(Side(tuple(s.start), tuple(s.end), s.arc)):
                result.append(planar.Segment(np.asarray(part.a), np.asarray(part.b),
                                             tuple(np.array(part.params).reshape(-1, 2))))
        else:
            result.append(s)
    return result


def _area(segment):
    """Green's integral along a line or cubic, including the sign in SVG space."""
    a, b = segment.start, segment.end
    if not segment.controls:
        return .5 * (a[0]*b[1] - a[1]*b[0])
    c, d = segment.controls
    # Integrate (x dy - y dx)/2 in the Bernstein basis. The control
    # polygon can have the opposite sign from a small curved lens.
    return ((a[0]*b[1] - a[1]*b[0])
            + 6*(a[0]*c[1]-a[1]*c[0] + d[0]*b[1]-d[1]*b[0])
            + 3*(a[0]*d[1]-a[1]*d[0] + c[0]*d[1]-c[1]*d[0]
                 + c[0]*b[1]-c[1]*b[0])) / 20


def _vanishing(graph):
    areas = {}
    change = set()
    for ring in graph.rings:
        if not ring.face or not 0 < abs(ring.area) <= 512:
            continue
        signed = 0.
        for ref in ring.refs:
            i = abs(ref)
            if i not in areas:
                areas[i] = sum(map(_area, graph.edge(i).segments))
            signed += areas[i] if ref > 0 else -areas[i]
        if signed / ring.area < .50:
            change.update(map(abs, ring.refs))
    return change


# Standard deviation along the walk and maximum chord error, in source pixels.
# Each pass is used only on edges that still have a failed geometric check.
_REFITS = ((1.42, .66), (.90, .36), (.68, .22))


def _guarded(planar, edge, level, contacts):
    """Fit smoothed support points with pinned junctions and a local error budget."""
    p = edge.points
    if not edge.left or not edge.right or len(p) < 4:
        return _polyline(planar, edge)
    sigma, error = _REFITS[level]
    loop = edge.closed
    support = p[:-1] if loop else p
    if level == 2 and len(p) > 16:
        # A tight chord tolerance on a lightly filtered diagonal recovers the
        # original steps. Retain a wider sampling window on long runs.
        sigma = 1.18
    q = planar.smooth(support, min(sigma, len(p)/12), loop)
    if loop:
        q = np.vstack((q, q[0]))
    if edge.anchored or not loop:
        q[0], q[-1] = p[0], p[-1]
    # Use a second support near the crossing to keep two narrow sides
    # from taking the same shortcut. Never split at the crossing itself.
    cuts = {0, len(p)-1}
    if loop:
        cuts.add(int(np.argmax(((q-q[0])**2).sum(1))))
    for pt in contacts:
        k = int(np.argmin(((p-pt)**2).sum(1)))
        if 1 < k < len(p)-2 and all(abs(k-m) > 2 for m in cuts):
            cuts.add(k)
    cuts = sorted(cuts)
    knots = [q[0]]
    for i, j in zip(cuts, cuts[1:]):
        run = cv2.approxPolyDP(q[i:j+1].astype(np.float32), error, False)
        knots.extend(run.reshape(-1, 2)[1:-1].astype(float))
        knots.append(q[j])
    points = np.array(knots)
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    directions = delta / np.maximum(lengths[:, None], 1.e-9)
    # Local cubic interpolation. Keep distinct tangents at sharp corners
    # (the norm of the two unit directions' sum is 2*cos(turn/2)).
    tangents = np.zeros_like(points)
    tangents[1:-1] = directions[:-1] + directions[1:]
    if loop and not edge.anchored:
        tangents[0] = tangents[-1] = directions[-1] + directions[0]
    norms = np.linalg.norm(tangents, axis=1)
    tangents /= np.maximum(norms[:, None], 1.e-9)
    smooth = norms >= 1.72
    # Use one tangent per join. Limit its angle using the *longer* chord
    # so a tiny neighbor cannot bow an otherwise straight run.
    for i in np.flatnonzero(smooth):
        a, b = (i-1) % len(delta), i % len(delta)
        longest = a if lengths[a] > lengths[b] else b
        bias = tangents[i] - directions[longest]
        tangents[i] = directions[longest] + bias * min(
            1., error*2/max(1e-8, lengths[longest]*np.linalg.norm(bias)))
    result = []
    for j, (a, b) in enumerate(zip(points, points[1:])):
        if not lengths[j]:
            continue
        if level < 2 and (smooth[j] or smooth[j+1]):
            u = tangents[j] if smooth[j] else directions[j]
            v = tangents[j+1] if smooth[j+1] else directions[j]
            result.append(planar.Segment(a, b, (a+u*lengths[j]/3, b-v*lengths[j]/3)))
        else:
            result.append(planar.Segment(a, b))
    return result


def _repair(graph, planar, check, scale):
    """Validate both sides after each repair, including holes and thin lenses."""
    attempts = {}
    while True:
        changes = {i: [] for i in _vanishing(graph)}
        for a, _, b, _, point in check(graph, scale, fine=True).pairs():
            changes.setdefault(a, []).append(point)
            changes.setdefault(b, []).append(point)
        if not changes:
            return attempts
        pending = {i for i in changes if attempts.get(i, 0) < len(_REFITS)}
        if not pending:
            # Let the upload adapter retry the alternate fitter on the same
            # PNG. Never silently export the entire staircase of a long edge.
            raise ValueError("Cannot fit a nonintersecting color boundary")
        for i in pending:
            e = graph.edge(i)
            step = attempts.get(i, 0)
            e.segments = _guarded(planar, e, step, changes[i])
            attempts[i] = step+1


def _pack(prepared):
    # This preview deliberately imposes no game palette budget. Only exactly
    # equal RGB values share a number, each face still has its own hit test.
    ids = {}
    numbers = [ids.setdefault(c, len(ids)+1) for c in prepared.colors]
    return prepared.pack(list(ids), np.asarray(numbers), {"maxColors": None}, "保真试涂")


def trace(labels, colors, *, game_budget=None):
    planar, untangle, native = flat_native.engine()
    check = sys.modules[untangle.__module__].CrossingCheck
    graph = planar.trace(labels)
    scale = .94
    for e in graph.edges:
        e.segments = _fit(planar, e, scale)
    constrained = _repair(graph, planar, check, scale)
    raw = planar._serialize(graph, colors, 0, labels.shape, "#111111",
                            1., True, [], scale, {}, "#ffffff", True)[0]
    drawing = FastDrawing(raw)
    groups = {i: {i} for i in drawing.nodes}
    result = drawing.export(groups, {i: el.get("fill") for i, el in drawing.nodes.items()})
    raster = drawing.raster_ids(result, paint.SAMPLE_WIDTH)
    area = np.bincount(raster.ravel(), minlength=max(groups, default=0)+1)
    if area[0] and cv2.erode(np.uint8(raster == 0), None).any():
        raise ValueError("Uncovered area in the subdivision")
    area[0] = 0
    prepared = paint.prepare_regions(groups, result, raster, area,
                                     outline_builder=lambda fills: outlines(fills, drawing))
    if game_budget is None:
        level = _pack(prepared)
    else:
        # The palette was chosen before tracing. Use the game's area-based
        # numbering without changing the swatches or joining any more faces.
        pigments = set(prepared.colors)
        if len(pigments) > game_budget:
            raise ValueError("Apply the game palette before tracing")
        level = prepared.level(max_colors=game_budget, merge_distance=0)
        if {item["hex"] for item in level["palette"]} != pigments:
            raise ValueError("Game numbering changed the palette")
    level["meta"].update(engine="svg_s2e.fidelity", nativeFit=native, crossings=0,
                         sharedSegments=sum(len(e.segments) for e in graph.edges),
                         constrained=len(constrained), gridEdges=0, fitScale=scale)
    return level

"""SVG export optimizations for a shared subdivision.

Only the scalable painter can shorten a hidden fill boundary. The explicit
game paths and all ink geometry keep the original shared edges.
"""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from planar_fit import Segment, _arc_center, join_pair, norm, unit


def stroke_runs(graph, used, scale, pens=None):
    """Follow unclaimed ink through a junction only on the same primitive."""
    free = {i for i, edge in enumerate(graph.edges, 1) if edge.ink and i not in used}
    next_ref = {}
    for refs in graph.nodes.values():
        options = [j for j in refs if abs(j) in free]
        for a, b in combinations(options, 2):
            if a in next_ref or b in next_ref or a == -b:
                continue
            first, second = graph.edge(a), graph.edge(b)
            if pens is not None:
                # Preserve the measured pen when regrouping a refined drawing.
                if abs(pens[abs(a)]-pens[abs(b)]) > .09*scale:
                    continue
            elif abs(first.width-second.width) > .35*scale:
                continue
            if join_pair(first.oriented(-a)[-1], second.oriented(b)[0]):
                next_ref[a] = b
                next_ref[b] = a
    for i in sorted(free):
        if i not in free:
            continue
        chain = [i]
        free.remove(i)
        for _ in range(2):
            while abs(j := next_ref.get(-chain[-1], 0)) in free:
                chain.append(j)
                free.remove(abs(j))
            chain = [-j for j in reversed(chain)]
        yield chain


def arc_frame(seg):
    """Map unit circle angle to a point on this endpoint-form SVG arc."""
    a, b = seg.start, seg.end
    # SVG's endpoint-to-center conversion after normalizing the ellipse.
    rx, ry, degrees, large, sweep = seg.arc
    tilt = np.deg2rad(degrees)
    c, s = np.cos(tilt), np.sin(tilt)
    rotation = np.array([[c, s], [-s, c]])
    radii = np.array([rx, ry])
    q = (b-a) @ rotation.T / (2*radii)
    length = norm(q)
    if length < 1e-6:
        return None
    radii = radii*max(length, 1.)
    q = q/max(length, 1.)
    shift = unit(q)[::-1]*[-1., 1.]*np.sqrt(max(0., 1.-q@q))*(1 if sweep != large else -1)
    center = (a+b)*.5 + (shift*radii) @ rotation
    start = np.arctan2(*(-q-shift)[::-1])
    theta = 2*np.arcsin(min(length, 1.))
    angle = (2*np.pi-theta if large else theta)*(1 if sweep else -1)
    return center, radii, rotation, start, angle


def _sample(seg, density):
    """Flatten for coverage tests only. Keep the analytic SVG in the output."""
    a, b = seg.start, seg.end
    if seg.controls:
        c, d = seg.controls
        length = norm(a-c) + norm(c-d) + norm(d-b)
        n = int(np.clip(np.ceil(length*density), 8, 512))
        t = np.linspace(0., 1., n+1)[:, None]
        v = 1-t
        return v**3*a + 3*v*v*t*c + 3*v*t*t*d + t**3*b
    if not seg.arc:
        return np.vstack([a, b])

    frame = arc_frame(seg)
    if frame is None:
        return np.vstack([a, b])
    center, radii, rotation, start, angle = frame
    n = int(np.clip(np.ceil(max(radii)*abs(angle)*density), 8, 512))
    t = start + np.linspace(0., angle, n+1)
    pts = center + (np.c_[np.cos(t), np.sin(t)]*radii) @ rotation
    pts[0], pts[-1] = a, b
    return pts


def _covered(samples, layers, owner):
    """Check the entire lens between the boundary and chord, not just the chord."""
    lens = np.vstack(samples)
    delta = lens[-1] - lens[0]
    cross = (lens-lens[0]) @ np.array([-delta[1], delta[0]], np.int64)
    # Clockwise exteriors. A shortcut may only extend into later paint.
    if min(cross) < 0:
        return False
    x, y, w, h = cv2.boundingRect(lens)
    tile = layers[y:y+h, x:x+w]
    if x < 0 or y < 0 or tile.shape != (h, w):
        return False
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [lens-np.int32([x, y])], 1)
    return tile[mask > 0].min() > owner


def _enclosures(pts):
    """Try a disk first, then a deterministic enclosing ellipse of the hull.

    A least-squares fit through a degenerate contour can perturb the input
    points randomly. Use convex hull weights instead. Each iteration gives
    more weight to the furthest contact. Scale the result to enclose every
    sample even if the iteration budget is exhausted.
    """
    center, radius = cv2.minEnclosingCircle(pts)
    yield np.array(center), np.array([radius, radius]), 0.
    if len(pts) < 5:
        return
    hull = cv2.convexHull(pts).reshape(-1, 2).astype(float)
    if len(hull) < 3:
        return
    q = np.column_stack([hull-hull.mean(0), np.ones(len(hull))])
    weights = np.full(len(q), 1./len(q))
    for _ in range(24):
        try:
            fit = np.linalg.solve((q.T*weights)@q, q.T).T
        except np.linalg.LinAlgError:
            return
        dist = (fit*q).sum(axis=1)
        k = int(dist.argmax())
        if dist[k] < 3.03:
            break
        gain = (dist[k]-3.)/(3.*(dist[k]-1.))
        weights *= 1.-gain
        weights[k] += gain
    origin = weights@hull
    x = hull-origin
    values, axes = np.linalg.eigh((x.T*weights)@x)
    if values[0] <= .01:
        return
    radii = np.sqrt(values)
    radii *= norm((x@axes)/radii).max()
    if radii[0] > .5 and radii[1] < 2.*radius:
        yield origin, radii, np.arctan2(axes[1, 0], axes[0, 0])


def _underpaint(samples, layers, owner, density):
    """Complete a fully occluded boundary with two half-arcs if possible.

    An enclosing disk or ellipse must leave the whole existing fill intact.
    Test all added area against later paint, including its outermost pixels.
    """
    pts = np.vstack(samples)
    if len(pts) < 3:
        return None
    for origin, radii, angle in _enclosures(pts):
        # Leave a raster cell of clearance around the enclosed shape.
        radius = radii+1.4
        axis = np.array([np.cos(angle), np.sin(angle)])
        a, b = (origin+radius[0]*axis)/density, (origin-radius[0]*axis)/density
        arc = (*np.round(radius/density, 4), np.degrees(angle), 0, 1)
        pieces = [Segment(a, b, arc=arc), Segment(b, a, arc=arc)]
        curve = np.vstack([np.rint(_sample(s, .5*density)*density).astype(np.int32)
                           for s in pieces])
        x, y, w, h = cv2.boundingRect(curve)
        if x < 0 or y < 0 or x+w > layers.shape[1] or y+h > layers.shape[0]:
            continue
        poly = np.zeros((h, w), np.uint8)
        offset = np.int32([x, y])
        cv2.fillPoly(poly, [curve-offset], 1)
        cv2.fillPoly(poly, [pts-offset], 0)
        extra = layers[y:y+h, x:x+w][poly > 0]
        if len(extra) and extra.min() > owner:
            return pieces
    return None


def _bridge(samples, layers, owner, scale, a, b, density):
    """Complete a hidden run underneath later opaque paint.

    Project the vertices of the original run onto the chord. An outward
    quadratic spanning the same endpoints can cover a convex turn where a
    straight closure would cut off live paint. Check coverage of the whole
    replacement lens, independent of the ordering of subsequent layers.
    """
    if _covered(samples, layers, owner):
        return Segment(a, b)
    delta = b-a
    length = norm(delta)
    if length < 3*scale:
        return None
    p = np.vstack(samples)/density-a
    normal = unit(delta)[::-1]*[-1., 1.]
    t = (p@delta)/(length*length)
    if t.min() < -.02 or t.max() > 1.02:
        return None
    height = -(p@normal)
    if height.max() > length*1.3:
        return None
    # A quadratic with height h projects to 4*h*t*(1-t) in this frame.
    height -= .02/density
    h = np.max(height/np.maximum(.001, 4*t*(1-t)))
    if h < 0. or h > length*1.7:
        return None
    # Elevate the quadratic to cubic for uniform serialization.
    bend = normal*(h*4./3.)
    shape = Segment(a, b, (a+delta/3-bend, b-delta/3-bend))
    candidate = np.rint(_sample(shape, 1.3/scale)*density).astype(np.int32)
    if _covered([*samples, candidate[::-1]], layers, owner):
        return shape
    return None


def _complete_disk(parts, samples, later, layers, owner, scale, density):
    """A partly occluded disk can be drawn with its original two arcs.

    The exposed arcs must belong to one oriented circle. For every gap the
    entire area between its old boundary and replacement arc must be hidden.
    The shared graph and the foreground cutouts remain unchanged.
    """
    visible = [s for s, hidden in zip(parts, later) if not hidden]
    if not visible or any(not s.arc or s.arc[0] != s.arc[1] or not s.arc[4] for s in visible):
        return None
    center, radius = _arc_center(visible[0]), visible[0].arc[0]
    if any(abs(s.arc[0]-radius) > 1e-4 or norm(_arc_center(s)-center) > 1e-4
           for s in visible):
        return None
    start = 0
    while start < len(parts):
        if not later[start]:
            start += 1
            continue
        end = start+1
        while end < len(parts) and later[end]:
            end += 1
        a, b = parts[start].start, parts[end-1].end
        u, v = a-center, b-center
        big = int(u[0]*v[1]-u[1]*v[0] < 0)
        arc = Segment(a, b, arc=(radius, radius, 0, big, 1))
        pts = np.rint(_sample(arc, 1.5/scale)*density).astype(np.int32)
        if not _covered([*samples[start:end], pts[::-1]], layers, owner):
            return None
        start = end
    a, b = center-[radius, 0.], center+[radius, 0.]
    arc = (radius, radius, 0, 0, 1)
    return [Segment(a, b, arc=arc), Segment(b, a, arc=arc)]


def _shortest(parts, samples, later, layers, owner, scale, density):
    # The starting side faces exposed paint. Each remaining interval can be
    # emitted intact or replaced by one bridge below subsequent opaque fills.
    if all(later):
        simple = _underpaint(samples, layers, owner, density)
        if simple:
            return simple
    n = len(parts)
    costs = [0]*(n+1)
    bridges = {}
    previous = list(range(-1, n))
    for end in range(1, n+1):
        costs[end] = costs[end-1]+1
        if not later[end-1]:
            continue
        for start in reversed(range(end-1)):
            if not later[start]:
                break
            if costs[start]+1 >= costs[end]:
                continue
            if norm(parts[end-1].end-parts[start].start) < 2*scale:
                continue
            candidate = _bridge(samples[start:end], layers, owner, scale,
                                parts[start].start, parts[end-1].end, density)
            if candidate:
                bridges[end] = candidate
                previous[end], costs[end] = start, costs[start]+1
    if not 2 <= costs[n] < n:
        return None
    result = []
    while n:
        start = previous[n]
        result.append(parts[start] if n == start+1 else bridges[n])
        n = start
    return result[::-1]


def _paint_order(graph, rings, shared, circles):
    """Move underpaint before outlines, respecting all enclosing faces.

    A hole may contain a whole connected subdivision. Requiring only the
    faces touching the hole to stay in front would leave its interior cells
    vulnerable to being painted over by the parent.
    """
    owners = {j: i for i, ring in enumerate(rings) for j in ring.refs}
    groups = np.arange(len(rings))
    for j, i in owners.items():
        if -j in owners and groups[owners[-j]] != groups[i]:
            groups[groups == groups[owners[-j]]] = groups[i]
    exteriors = {}
    for i, ring in enumerate(rings):
        exteriors.setdefault(ring.face, []).append(i)
    required = {key: set() for key in groups}
    for hole in graph.rings:
        if hole.area >= 0 or hole.face not in exteriors:
            continue
        parents = [i for i in exteriors[hole.face] if rings[i].area >= -hole.area]
        for j in hole.refs:
            if -j in owners:
                group = groups[owners[-j]]
                required[group].update(i for i in parents if groups[i] != group)

    order, done = [], set()
    pending = set(range(len(rings)))
    rank = [(i in shared or id(r) in circles, i) for i, r in enumerate(rings)]
    while pending:
        ready = [i for i in pending if required[groups[i]] <= done]
        if not ready:
            return list(range(len(rings)))
        first = min(ready, key=rank.__getitem__)
        pending.remove(first)
        done.add(first)
        order.append(first)
    return order


def covered_fills(graph, rings, shared, circles, shape, scale):
    """Find shorter underpaint paths without changing the signed face walks.

    Only consider an inked arc of a non-instanced face when every twin is
    the exterior of a strictly later fill. Never rely on a hole, a background
    face or an unpainted pen lift to conceal geometry. Each shortcut needs
    full coverage by the original paths in the prescribed painter order.
    """
    order = _paint_order(graph, rings, shared, circles)
    owners = {j: i for i, idx in enumerate(order) for j in rings[idx].refs}
    size = min(4./scale, 4096/max(shape))
    layers = np.zeros(tuple(round(n*size)+1 for n in shape), np.float32)
    candidates = {}
    for i, idx in enumerate(order):
        ring = rings[idx]
        parts = graph.segments(ring)
        samples = [np.rint(_sample(s, .8/scale)*size).astype(np.int32) for s in parts]
        cv2.fillPoly(layers, [np.vstack(samples)], i+1)
        if idx not in shared and id(ring) not in circles and len(parts) >= 3:
            later = [owners.get(-j, -1) > i and graph.edge(j).ink
                     for j in ring.refs for _ in graph.edge(j).segments]
            if any(later):
                # A leftmost vertex is on the convex hull and cannot hide
                # under a chord. Otherwise break the cycle on an exposed side.
                cut = later.index(False) if False in later else int(np.argmin([s.start[0] for s in parts]))
                candidates[i] = [seq[cut:]+seq[:cut] for seq in (parts, samples, later)]
    # Never dilate coverage. A one-cell expansion can expose underpaint
    # when the reviewer inspects the same drawing with a half-pixel pen.
    result = {}
    for i, args in candidates.items():
        shorter = (_complete_disk(*args, layers, i+1, scale, size)
                   or _shortest(*args, layers, i+1, scale, size))
        if shorter:
            result[order[i]] = shorter
    return result, order

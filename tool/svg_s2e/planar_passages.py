"""Recover narrow pigment passages before and after curve fitting.

Antialiasing may leave a continuous, colored trace along a diagonal with
no fully opaque pixel. First reconnect only supported labels. Later keep
the measured stroke banks from pinching off the recovered channel.
"""
from __future__ import annotations

import cv2
import numpy as np

from planar_calibrate import _ink_target, _render
from planar_compact import _sample
from planar_crossings import CrossingCheck
from planar_fit import join_pair, norm, unit


def _neighbors(labels, palette, scale):
    # A dark dot or a handful of isolated points is not enough to infer
    # the ratio of pigment to black. Leave those to the pocket detector.
    n = len(palette)
    size = np.bincount(labels.ravel(), minlength=n)
    ids = np.flatnonzero((size > 15*scale**2) & (palette.max(1) >= 103))
    pairs = []
    active = np.zeros(n, bool)
    for index, i in enumerate(ids):
        others = ids[index+1:]
        for j in others[np.max(abs(palette[others]-palette[i]), axis=1) <= 6]:
            pairs.append((i, j))
            active[i] = active[j] = True
    if not pairs:
        return
    lo = np.empty((n, 2), np.int32)
    lo[:] = labels.shape[::-1]
    hi = np.zeros_like(lo)
    yy, xx = np.nonzero(active[labels])
    keys = labels[yy, xx]
    for j, p in enumerate((xx, yy)):
        np.minimum.at(lo[:, j], keys, p)
        np.maximum.at(hi[:, j], keys, p)
    reach = round(22*scale)
    for i, j in pairs:
        a, b = np.maximum(lo[i], lo[j]), np.minimum(hi[i], hi[j])
        if np.any(a-b > reach):
            continue
        x, y = np.maximum(0, a-reach)
        u, v = b+reach+1
        yield i, j, np.s_[y:v, x:u]


def _connected(mask, first, second, connectivity):
    _, cc = cv2.connectedComponents(np.uint8(mask), connectivity=connectivity)
    common = (set(cc[first]) & set(cc[second])) - {0}
    return np.isin(cc, list(common)) if common else None


def _corridor(rgb, here, palette, i, j, scale):
    first, second = here == i, here == j
    d1 = cv2.distanceTransform(np.uint8(~first), cv2.DIST_L2, 5)
    gap = d1[second].min(initial=1e5)
    if gap > 21*scale:
        return None
    d2 = cv2.distanceTransform(np.uint8(~second), cv2.DIST_L2, 5)
    c = palette[i]
    pixels = rgb.astype(np.float32)
    alpha = (pixels @ c)/(c @ c)
    delta = np.max(abs(pixels-alpha[:, :, None]*c), axis=2)
    # No detours through a third core of the same color. This matters at
    # the repeated, nearly white wedges between neighboring spokes.
    allowed = ((delta < 19) & (alpha < 1.15) & ((alpha < .78) | first | second)
               & (d1+d2 < max(1.48*gap+1.5*scale, 9*scale)))
    touching = gap < 1.3*scale
    # A watershed can put the last antialiased pixel of a pocket on the
    # wrong bank. For adjacent labels insist on the full pigment at both ends.
    cores = (alpha > (.8 if touching else .50)) & allowed
    start, end = first & cores, second & cores
    if not start.any() or not end.any():
        return None
    strong = _connected(allowed & (alpha > .128), start, end, 8)
    if strong is None:
        return None
    # The brighter trace may touch diagonally. A solid, black four-way
    # cut must still block it even when the diagonal looks convincing.
    path = _connected(allowed & (alpha > .021), start, end, 4)
    if path is None:
        return None
    strand = strong & ~(first | second)
    if any(k and np.max(abs(palette[k]-c)) <= 9 for k in np.unique(here[strand])):
        return None
    if touching:
        if np.ptp(c) < 14 or _connected(allowed & (alpha > .136), start, end, 4) is None:
            return None
        # A short transverse pinch is plausible. A faint signal along a
        # whole shared edge is usually JPEG ringing on a real divider.
        strand = (strong & (abs(d1-d2) <= max(1., .5*scale))
                  & (d1+d2 <= gap+3*scale))
        if not strand.any() or strand.sum() > 5*scale:
            return None
    elif np.count_nonzero(strand) < 2*scale or np.median(alpha[strand]) < .18:
        return None
    # Give the trace a centerline on each flank, within the original ink.
    middle = cv2.dilate(np.uint8(strand), None, iterations=max(1, round(1.2*scale)))
    take = (middle > 0) & ((pixels.max(2) < 35) | path)
    if _connected(first | second | take, start, end, 4) is None:
        return None
    return take


def recover_diagonals(rgb, labels, colors, scale):
    palette = np.array([[0, 0, 0], *colors[1:]], np.float32)
    parent = np.arange(len(colors))
    changed = set()
    result = labels
    for i, j, roi in _neighbors(labels, palette, scale):
        if parent[i] == parent[j]:
            continue
        take = _corridor(rgb[roi], labels[roi], palette, i, j, scale)
        if take is None:
            continue
        if not changed:
            result = labels.copy()
        result[roi][take] = i
        changed.add(i)
        parent[parent == parent[j]] = parent[i]
    if not changed:
        return labels, colors, set()
    lut, inv = np.unique(parent, return_inverse=True)
    return (inv.astype(np.int32)[result], [colors[i] for i in lut],
            {int(inv[i]) for i in changed})


def _polyline(s, scale):
    if s.controls or s.arc:
        return _sample(s, 1.6/scale)
    n = min(512, max(3, round(norm(s.start-s.end)*1.6/scale)))
    return np.linspace(s.start, s.end, n)


def _closest(p, q):
    """Closest endpoint projection in either direction for two disjoint polylines."""
    best = None
    for reverse, (u, v) in enumerate(((p, q), (q, p))):
        length = norm(v[1:]-v[:-1])
        tangent = unit(v[1:]-v[:-1])
        rel = u[:, None]-v[None, :-1]
        dot = np.clip((rel*tangent).sum(2), 0., length)
        distance = norm(rel-dot[..., None]*tangent)
        i, j = np.unravel_index(distance.argmin(), distance.shape)
        if best is None or distance[i, j] < best[0]:
            point = v[j]+dot[i, j]*tangent[j]
            frac = dot[i, j]/max(length[j], 1e-9)
            pair = [(u[i], i/(len(u)-1)), (point, (j+frac)/(len(v)-1))]
            if reverse:
                pair.reverse()
            best = (distance[i, j], *pair)
    return best


def _restrict(p, box, margin):
    near = np.where(np.all((p > box[0]-margin) & (p < box[1]+margin), axis=1))[0]
    if not len(near):
        return None
    return max(0, int(near[0])-1), min(len(p), int(near[-1])+2)


def _close_pairs(graph, colors, bg, scale, pens):
    """Compare only different boundary edges of one exterior face."""
    cache = {}
    for ring in graph.rings:
        if ring.area <= 0 or ring.face in (0, bg) or colors[ring.face].max() < 50:
            continue
        keys = [(abs(j), k) for j in ring.refs if abs(j) in pens
                for k in range(len(graph.edge(j).segments))]
        if len(keys) < 2:
            continue
        for j, k in keys:
            if (j, k) not in cache:
                p = _polyline(graph.edge(j).segments[k], scale)
                cache[j, k] = p, (p.min(0), p.max(0))
        boxes = np.array([cache[key][1] for key in keys])
        radii = np.array([pens[j]/2 for j, _ in keys])
        # Sweep the minimum x, then compare the bounding boxes in each slab.
        lo = boxes[:, 0]-radii[:, None]
        hi = boxes[:, 1]+radii[:, None]
        order = lo[:, 0].argsort()
        stop = np.searchsorted(lo[order, 0], hi[order, 0]+.4*scale)
        for h, i in enumerate(order):
            for j in order[h+1:stop[i]]:
                if (keys[i][0] == keys[j][0] or lo[j, 1] > hi[i, 1]+.4*scale
                        or lo[i, 1] > hi[j, 1]+.4*scale):
                    continue
                radius = radii[i]+radii[j]
                p, q = cache[keys[i]][0], cache[keys[j]][0]
                # A common endpoint is a real junction, not a blocked passage.
                if norm(p[[0, -1], None]-q[None, [0, -1]]).min() < .32*scale:
                    continue
                first = _restrict(p, boxes[j], radius+scale)
                second = _restrict(q, boxes[i], radius+scale)
                if not first or not second:
                    continue
                a, b = first
                x, y = second
                dist, (u, s), (v, t) = _closest(p[a:b], q[x:y])
                if not .47*radius < dist < radius+.28*scale:
                    continue
                s = (a+s*(b-a-1))/(len(p)-1)
                t = (x+t*(y-x-1))/(len(q)-1)
                yield dist-radius, ring.face, radius, (keys[i], u, s), (keys[j], v, t)


def _signal(rgb, color, p, q, scale):
    c = color.astype(np.float32)
    center = (p+q)*.5
    x, y = np.maximum(0, np.floor(center-2.1*scale).astype(int))
    u, v = np.ceil(center+2.1*scale).astype(int)
    pixels = rgb[y:v, x:u].astype(np.float32)
    yy, xx = np.mgrid[:pixels.shape[0], :pixels.shape[1]]
    delta = np.stack((xx+.5+x, yy+.5+y), axis=2)-center
    t = unit(p-q)
    along = delta @ t
    across = delta @ (t[::-1]*[-1., 1.])
    value = (pixels @ c)/(c @ c)
    peak = np.abs(pixels-value[:, :, None]*c).max(axis=2)
    mask = ((abs(along) < 1.55*scale) & (abs(across) < 1.45*scale)
            & (value > .13) & (value < 1.18) & (peak < 23))
    return np.where(mask, value.clip(0, 1), 0.).sum()/scale**2



def _raster_loss(graph, pens, moving, target, center, scale):
    """Render a crop, caching the ink contributed by static pens."""
    import cairocffi as cairo

    def group(j, k):
        return None, [graph.edge(j).segments[k]], [pens[j]]

    runs = [group(j, k) for j, k in sorted(moving)]
    samples = np.vstack([[s.start, *s.controls, s.end] for _, parts, _ in runs for s in parts])
    lo = np.maximum(0, np.floor(samples.min(0)-6*scale).astype(int))
    hi = np.minimum(np.ceil(samples.max(0)+6*scale).astype(int), target.shape[::-1])
    x, y = lo
    u, v = hi
    if u <= x or v <= y:
        return None, None
    keep = []
    for j, pen in pens.items():
        for k, seg in enumerate(graph.edge(j).segments):
            if (j, k) in moving:
                continue
            if not seg.arc:
                pts = np.array([seg.start, *seg.controls, seg.end])
                if np.any(pts.min(0) > hi+pen) or np.any(pts.max(0) < lo-pen):
                    continue
            keep.append(group(j, k))
    blank = 1.-target[y:v, x:u]
    remaining = 1.-_render(cairo, keep, blank.shape, lo)
    yy, xx = np.mgrid[y:v, x:u]
    d2 = (xx+.5-center[0])**2+(yy+.5-center[1])**2
    heat = 1.+7.*np.exp(-d2/(12*scale**2))

    def residual():
        return blank-remaining*(1.-_render(cairo, runs, blank.shape, lo))

    return residual, heat


def _fit_gap(graph, plan, scale, pair, target, recovered):
    """Fit a bank to the raster under a lower bound on visible pigment.

    Keep the pen widths and graph nodes fixed. Each degree of freedom is
    either one control handle, one shared internal knot, or the lateral
    deflection of an initially straight side. Exact arcs stay analytic.
    """
    _, _, radius, left, right = pair
    controls = []
    moving = set()
    bowed = []
    normal = unit(left[1]-right[1])
    center = (left[1]+right[1])*.5

    def variables(side, direction):
        (j, k), _, t = side
        pieces = graph.edge(j).segments
        part = pieces[k]

        def allow(points, coefficient, penalty=.12):
            controls.append((points, [p.copy() for p in points], direction*coefficient, penalty))

        if part.arc:
            return part
        if min(t, 1.-t) < .03:
            pos = k+int(t > .5)
            if 0 < pos < len(pieces):
                first, last = pieces[pos-1:pos+1]
                if not (first.arc or last.arc or join_pair(first, last)):
                    moving.update(((j, pos-1), (j, pos)))
                    allow([first.end, last.start], 1.)
            return part
        if min(t, 1.-t) < .10:
            return part
        if part.controls:
            allow([part.controls[0]], 3*t*(1.-t)**2)
            allow([part.controls[1]], 3*t*t*(1.-t))
        elif (norm(part.end-part.start) > 9*scale and
              all(key is None or j != abs(key) for key in plan.reuse.values())):
            a, b = part.start, part.end
            part.controls = ((2*a+b)/3, (a+2*b)/3)
            bowed.append(part)
            allow(part.controls, 3*t*(1-t), 2.)
        else:
            return part
        moving.add((j, k))
        return part

    a = variables(left, normal)
    b = variables(right, -normal)
    if not controls:
        return False
    origin = np.zeros(2*len(controls))

    def update(z):
        for (points, base, _, _), diff in zip(controls, z.reshape(-1, 2)):
            for ref, original in zip(points, base):
                ref[:] = original+diff*scale

    def discard():
        update(origin)
        for part in bowed:
            part.controls = ()
        return False

    def gap():
        distance = _closest(_polyline(a, scale), _polyline(b, scale))[0]
        return (distance-radius)/scale

    raster, heat = _raster_loss(graph, plan.pens, moving, target, center, scale)
    if raster is None:
        return discard()

    def residual(z):
        update(z)
        return raster()

    initial = residual(origin)
    weight = np.sqrt(heat).ravel()/scale
    rhs = np.hstack([axis for _, _, axis, _ in controls])
    penalty = np.repeat([p for _, _, _, p in controls], 2)
    delta = origin
    best = None
    step = .16
    for _ in range(4):
        actual = residual(delta)
        jac = np.array([((residual(delta+d)-residual(delta-d))*(.5/step)).ravel()
                        for d in step*np.eye(len(rhs))])*weight
        hessian = jac@jac.T+np.diag(penalty)
        force = -jac@(actual.ravel()*weight)-penalty*delta
        change = np.linalg.solve(hessian, force)
        update(delta)
        # Project the quadratic minimum onto the clearance constraint.
        needed = .24-gap()
        if rhs@change < needed:
            axis = np.linalg.solve(hessian, rhs)
            change += axis*((needed-rhs@change)/(rhs@axis))
        delta = delta+change
        if np.max(norm(delta.reshape(-1, 2))) > 3.2:
            break
        gain = (abs(initial)-abs(residual(delta)))/scale**2
        local, total = (gain*heat).sum(), gain.sum()
        # A true bottleneck has little weight in a global pixel error.
        # Spend a bounded error budget only for corroborated reconnections.
        accurate = (local > 0 and total > -2.) or (recovered and local > -21. and total > -9.)
        if accurate and (best is None or local > best[0]) and gap() >= .17:
            best = local, delta.copy()
    if best is None:
        return discard()
    update(best[1])
    if CrossingCheck(graph, scale, fine=True).pairs():
        return discard()
    return True


def preserve_passages(graph, rgb, colors, bg, scale, plan, recovered):
    """Keep both incident faces consistent when opening a pinched corridor."""
    if plan is None:
        return 0
    pairs = sorted(_close_pairs(graph, colors, bg, scale, plan.pens), key=lambda p: p[0])
    target = None
    busy = set()
    changes = 0
    for pair in pairs:
        _, face, _, first, second = pair
        edges = {first[0][0], second[0][0]}
        if busy & edges:
            continue
        supported = face in recovered
        signal = _signal(rgb, colors[face], first[1], second[1], scale)
        if signal < (.22 if supported else .45):
            continue
        if target is None:
            target = _ink_target(rgb)
            if target is None:
                return changes
        if _fit_gap(graph, plan, scale, pair, target, supported):
            busy.update(edges)
            changes += 1
    return changes

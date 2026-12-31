"""Open ink for flat illustrations. Leave the existing H3 path untouched."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

import centerline_svg as cl
from planar_compact import _sample
from planar_fit import fit_edge, line_equation, norm, path_d, unit


@lru_cache(maxsize=1)
def _delete_tables():
    """Two Guo-Hall passes. Preserve 8-connected diagonal strokes."""
    tables = np.zeros((2, 256), np.uint8)
    for code in range(256):
        n, ne, e, se, s, sw, w, nw = [(code >> i) & 1 for i in range(8)]
        starts = sum((not n and (ne or e), not e and (se or s),
                      not s and (sw or w), not w and (nw or n)))
        a = (nw | n) + (ne | e) + (se | s) + (sw | w)
        b = (n | ne) + (e | se) + (s | sw) + (w | nw)
        if starts == 1 and 2 <= min(a, b) <= 3:
            tables[0, code] = not ((s or sw or not nw) and w)
            tables[1, code] = not ((n or ne or not se) and e)
    return tables


def _thin(binary):
    raster = binary.astype(np.uint8)
    neighbors = np.float32([[128, 1, 2], [64, 0, 4], [32, 16, 8]])
    previous = -1
    while (size := cv2.countNonZero(raster)) != previous:
        previous = size
        for table in _delete_tables():
            codes = cv2.filter2D(raster, -1, neighbors, borderType=cv2.BORDER_CONSTANT)
            raster &= 1 - cv2.LUT(codes, table)
    return raster.astype(bool)


def _owner_coverage(gray, labels, colors):
    """Fractional black opacity. The thresholded mask hides narrow air gaps."""
    base = np.array([0., *(c @ [.299, .587, .114] for c in colors[1:])], np.float32)
    return np.clip(1. - gray / np.maximum(base[labels], 1.), 0., 1.).astype(np.float32)


def _geometry(graph, shape, width, scale):
    """Use measured contours for exclusion, fitted ones for contact targets."""
    boundary = np.zeros(shape, np.uint8)
    samples = []
    for edge in graph.edges:
        if not (edge.left and edge.right):
            continue
        cv2.polylines(boundary, [np.rint(edge.points-.5).astype(np.int32)], False, 1,
                      max(2, round(width + 2*scale)))
        if not edge.ink:
            continue
        for seg in edge.segments:
            if seg.controls or seg.arc:
                p = _sample(seg, 2./scale)
            else:
                count = int(np.ceil(norm(seg.end-seg.start)*2./scale))
                p = np.linspace(seg.start, seg.end, max(2, count+1))
            samples.append(p)
    return boundary, np.vstack(samples) if samples else np.empty((0, 2))


def _tangent(p, scale):
    """Estimate an outward tangent, shortening the span at a curved tip."""
    n = min(len(p)-1, max(3, round(7*scale)))
    near = min(n, max(2, round(4*scale)))
    short, long = unit(p[0]-p[near]), unit(p[0]-p[n])
    return unit(1.3*short - .3*long) if short @ long > .74 else long


def _contact(p, curve, alpha, scale, width, straight=False):
    """Stop on an existing ink centerline only across a supported corridor."""
    if not len(curve) or len(p) < 3:
        return None
    direction = unit(p[0]-p[-1]) if straight else _tangent(p, scale)
    delta = curve - p[0]
    radius = max(11.*scale, 4.*width)
    if straight and len(p) > 12*scale:
        radius = max(radius, 14.*scale, 5.*width)
    near = norm(delta) < radius
    delta = delta[near]
    if not len(delta):
        return None
    length = norm(delta)
    along = delta @ direction
    cross = abs(delta @ (direction[::-1]*[-1., 1.]))
    limit = .45*width if straight else 1.6*scale + .36*along
    select = (along > .64*length) & (cross < limit)
    if not select.any():
        return None
    delta, length = delta[select], length[select]
    if straight:
        # On grazing joins an abrupt lateral shift of a single pixel at the
        # cap can bend an entire cable. Stop inside the ink on the same axis.
        delta = along[select, None] * direction
    cross = cross[select]
    steps = max(14, int(np.ceil(2.4*radius)))
    rays = p[0] + delta[:, None, :] * np.linspace(0., 1., steps)[None, :, None]
    strength = cv2.remap(alpha, np.float32(rays-.5), None, cv2.INTER_LINEAR)
    # A full pixel of light interrupts an otherwise convincing tangent.
    score = length + cross*1.9 + 10.*scale*(1. - strength.mean(axis=1))
    valid = (strength.min(axis=1) > .67) & (strength.mean(axis=1) > .9)
    if valid.any():
        index = np.argmin(np.where(valid, score, np.inf))
        # A straight stem can cross two edges close enough that the
        # exclusion mask removes the short interval between the crossings.
        # Continue only across an independently inked, uncovered middle.
        if straight and len(p) > 12*scale:
            farther = valid & (length > length[index]+2.*width) & (strength.min(1) > .86)
            if farther.any():
                j = int(np.argmin(np.where(farther, score, np.inf)))
                middle = rays[j, norm(rays[j]-p[0]) > length[index]+.5*width]
                local = curve[near]
                if len(middle) and norm(middle[:, None]-local).min(1).max() > .85*width:
                    index = j
        return p[0]+delta[index]
    return None


def _air_gap(p, target, curve, alpha, scale, pen, nominal):
    """Find a light trough between two dark banks across the whole pen.

    A near miss smaller than one pixel can have a dark central ray even
    after AA. A trough only on one flank usually means a bent stroke.
    """
    if target is None:
        target = curve[norm(curve-p[0]).argmin()]
        if norm(target-p[0]) > .5*(pen+nominal)+1.6*scale:
            return None
    delta = target-p[0]
    distance = norm(delta)
    if distance < .5*pen:
        return None
    axis = unit(delta)
    side = axis[::-1]*[-1., 1.]
    t = np.linspace(0., 1.4, 29)
    off = np.linspace(-.25, .25, 5)
    xy = target + pen*(-t[:, None, None]*axis + off[None, :, None]*side)
    cover = cv2.remap(alpha, np.float32(xy-.5), None, cv2.INTER_LINEAR)
    profile = cover.mean(axis=1)
    low = 4+int(np.argmin(profile[4:18]))
    banks = min(profile[:3].mean(), profile[21:25].mean())
    if not (banks > .78 and banks-profile[low] > .11 and cover[low].max() < .88):
        return None
    # Protect an air channel when rasterized at smaller display scales.
    clearance = .5*(pen+nominal) + scale + 1.
    return target-axis*clearance


def _contacts(points, curve, alpha, scale, width, nominal):
    normal, offset = line_equation(points)
    error = points @ normal - offset
    straight = np.abs(error).max() < .65*scale and np.mean(abs(error)) < .12*scale
    if straight:
        points = points - error[:, None]*normal
    targets = [_contact(p, curve, alpha, scale, width, straight)
               for p in (points, points[::-1])]
    head, tail = targets
    if head is not None and tail is not None:
        if norm(head-tail) < max(norm(points[0]-points[-1]), 2*width):
            return points, [None, None]
    for i, p in enumerate((points, points[::-1])):
        if targets[1-i] is None:
            continue
        cap = _air_gap(p, targets[i], curve, alpha, scale, width, nominal)
        if cap is not None:
            p[0] = cap
            targets[i] = None
    return points, targets


def _extend(points, targets, scale):
    # Continue from observed samples instead of creating an isolated jump.
    for side, dst in zip((1, -1), targets):
        if dst is not None:
            p = points[::side]
            count = int(np.ceil(norm(dst-p[0])/scale))
            extension = np.linspace(dst, p[0], count+1)[:-1]
            points = np.vstack((extension, p))[::side]
    return points


def _join_halves(strokes, alpha, scale, fragments):
    """Reunite short facing remnants only across an inked quadratic."""
    halves = []
    for i, (p, targets, w, closed, branched) in enumerate(strokes):
        if closed or branched or len(p) > 12*scale or sum(t is None for t in targets) != 1:
            continue
        # Outer end first, toward the adjacent outline.
        half = p if targets[0] is None else p[::-1]
        dst = targets[1] if targets[0] is None else targets[0]
        halves.append((i, half, dst, w))
    # A tiny opposite remnant can be too short to resolve a direction.
    # Never draw it by itself. Test both orientations against nearby ink.
    for i, (p, w) in enumerate(fragments):
        halves.extend([(-1-i, p, None, w), (-1-i, p[::-1], None, w)])
    consumed, joined = set(), []
    for j, (i, p, a, pen) in enumerate(halves):
        if i in consumed:
            continue
        for k, q, b, width in halves[j+1:]:
            if i == k or k in consumed or norm(p[-1]-q[-1]) > 6.5*max(pen, width):
                continue
            if b is not None and a is not None and norm(a-b) > 2*max(pen, width):
                continue
            start, end = p[0], q[0]
            chord = end-start
            length = norm(chord)
            if length < 4*pen or (p[-1]-start)@chord <= 0 or (q[-1]-end)@chord >= 0:
                continue
            normal = unit(chord)[::-1]*[-1., 1.]
            z = np.vstack((p, q[::-1]))-start
            t = z@chord / length**2
            if np.diff(t).min() < -.02 or max(t) > 1.01 or min(t) < -.01:
                continue
            col = 4*t*(1.-t)
            h = float((col@(z@normal))/max(col@col, 1e-6))
            if abs(h) > length/3 or max(abs(z@normal-h*col)) > 1.05*scale:
                continue
            t = np.linspace(0., 1., int(np.ceil(length/scale))+1)
            curve = start + t[:, None]*chord + (4*t*(1.-t)*h)[:, None]*normal
            coverage = cv2.remap(alpha, np.float32(curve[:, None]-.5), None, cv2.INTER_LINEAR)
            if coverage.min() > .74 and coverage.mean() > .9:
                joined.append((curve, [None, None], .5*(pen+width), False, False))
                consumed.update((i, k))
                break
    return [stroke for i, stroke in enumerate(strokes) if i not in consumed] + joined


def _meet(strokes, curve, alpha, scale):
    """Let two converging branches end at the same point on the wall."""
    contacts = []
    for index, (points, targets, pen, _, _) in enumerate(strokes):
        for i, dst in enumerate(targets):
            if dst is not None:
                p = points[::1-2*i]
                contacts.append((dst, p[0], targets, i, pen, index))
    used, joined = set(), set()
    for i, (a, u, first, end1, w1, ix) in enumerate(contacts):
        if i in used:
            continue
        for j in range(i+1, len(contacts)):
            b, v, second, end2, w2, jx = contacts[j]
            if first is second or j in used or norm(a-b) > 1.2*min(w1, w2):
                continue
            if norm(u-v) < norm(a-b)+scale or not -.65 < unit(a-u)@unit(b-v) < .85:
                continue
            mid = .5*(a+b)
            shared = curve[norm(curve-mid).argmin()]
            if norm(shared-mid) > .6*scale:
                continue
            rays = np.linspace([u, v], [shared, shared], 25)
            check = cv2.remap(alpha, np.float32(rays-.5), None, cv2.INTER_LINEAR)
            if check.min() > .63 and check.mean() > .87:
                first[end1] = second[end2] = shared
                used.update((i, j))
                joined.update((ix, jx))
                break
    return joined


def _tip_extension(points, near, gap, alpha, scale, pen):
    """A tapered V can end before the last full-width dark cap.

    Keep only the uncovered length. A sharp miter has little transverse
    ink at the tip, and a side branch fails the narrow-cone test.
    """
    if gap[0] > gap[-1]:
        points, gap = points[::-1], gap[::-1]
    if gap[0] > .5*pen or gap[-1] < .5*pen or gap.max() > gap[-1]+.25*scale:
        return None
    tip = points[-1]
    base = near[norm(near-tip).argmin()]
    axis = unit(tip-base)
    if axis @ unit(tip-points[0]) < .87:
        return None
    side = axis[::-1]*[-1., 1.]
    local = near[norm(near-base) < 2*pen] - base
    if (local@axis).max() > .5*scale or abs(local@side).max() > .8*pen:
        return None
    xy = np.linspace(base, tip, 9)[:, None] + .32*pen*np.arange(-1, 2)[None, :, None]*side
    values = cv2.remap(alpha, np.float32(xy-.5), None, cv2.INTER_LINEAR)
    if values[-1].min() > .52 and values[:, 1].min() > .85:
        return np.array([base, tip])
    return None


def _short_axis(piece, points, origin, scale, width):
    """Use foreground mass when a tiny diagonal is only a few pixels long."""
    cloud = np.argwhere(piece)[:, ::-1] + origin
    if len(cloud) < .8*width**2:
        return None
    values = np.linalg.eigvalsh(np.cov(cloud.T))
    if values[1] < 3.*values[0]:
        return None
    if len(points) > 3 and values[1] < 7.*values[0] and len(points) > 5*scale:
        return points
    normal, offset = line_equation(cloud)
    return points - (points@normal-offset)[:, None]*normal


def _usable_length(chains, minimum):
    return sum(len(c.points) for c in chains if len(c.points) >= minimum)


def flat_details(ink, graph, scale, width, spur, gray, labels, colors, center_detail):
    """Yield SVG path strings and local pen widths without altering any face."""
    boundary, curve = _geometry(graph, ink.shape, width, scale)
    alpha = _owner_coverage(gray, labels, colors)
    min_points = max(4, spur*scale)
    residual = np.uint8(ink & (boundary == 0))
    _, cc, stats, _ = cv2.connectedComponentsWithStats(residual, connectivity=8)
    strokes, fragments = [], []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < max(5, spur*scale**2) or max(w, h) < 4*scale:
            continue
        piece = np.pad(cc[y:y+h, x:x+w] == i, 1)
        chains, _ = cl.build_topology_and_chains(_thin(piece))
        branched = len(chains) > 1
        if branched:
            # A one-pixel notch on a V can split a continuous angle in two.
            # Prefer a connected alternative whenever it retains the arms.
            legacy = cl.cleanup_staircases(cl.zhang_suen_thin(piece))
            joined, _ = cl.build_topology_and_chains(legacy)
            if _usable_length(joined, min_points) >= .8*_usable_length(chains, min_points):
                chains = joined
        for chain in chains:
            if len(chain.points) < max(3, min_points*.6):
                continue
            tiny = max(w, h) < 7*scale or len(chain.points) < min_points
            pts = np.asarray(chain.points) + [x-.5, y-.5]
            pts, pen = center_detail(pts, gray, labels, colors, scale, chain.closed, width)
            if tiny:
                if branched or chain.closed:
                    continue
                observed = pts.copy()
                pts = _short_axis(piece, pts, [x-.5, y-.5], scale, width)
                if pts is None:
                    continue
            targets = [None, None]
            if not chain.closed:
                # A tapered outline can leave a tiny wedge after subtraction.
                # Reject chains that lie entirely beside a fitted contour.
                if len(curve) and len(pts) <= 12*scale:
                    near = np.max(abs(curve-pts[0]), axis=1) < 22*scale
                    if near.any():
                        gap = norm(pts[:, None]-curve[near]).min(axis=1)
                        if np.count_nonzero(gap > pen) < 2*scale:
                            if not tiny:
                                tip = _tip_extension(pts, curve[near], gap, alpha, scale, pen)
                                if tip is not None:
                                    strokes.append((tip, [None, None], pen, False, False))
                            continue
                pts, targets = _contacts(pts, curve, alpha, scale, pen, width)
                if tiny:
                    found = [t for t in targets if t is not None]
                    if len(found) != 1:
                        if not found:
                            fragments.append((observed, pen))
                        continue
                    # A clipped star point has several existing arms at the
                    # contact. Only a clear wall supports a new tiny pen lift.
                    local = curve[norm(curve-found[0]) < 2.*pen]
                    if len(local) > 3:
                        shape = np.linalg.eigvalsh(np.cov(local.T))
                        if shape[0] > .15*shape[1]:
                            fragments.append((observed, pen))
                            continue
                    free = pts[0] if targets[0] is None else pts[-1]
                    if norm(free-found[0]) < 1.7*pen:
                        continue
            strokes.append((pts, targets, pen, chain.closed, branched))
    strokes = _join_halves(strokes, alpha, scale, fragments)
    joined = _meet(strokes, curve, alpha, scale)
    for i, (pts, targets, pen, closed, branched) in enumerate(strokes):
        pts = _extend(pts, targets, scale)
        angle = 36. if closed or branched else 68.
        if i in joined and len(pts) <= 21*scale:
            # Do not turn a short rounded arm into a V after snapping its end.
            angle = 90.
        parts = fit_edge(pts, closed, scale, tol=1.05*scale, straight=.9*scale, angle=angle)
        if parts:
            yield path_d(parts, closed), pen

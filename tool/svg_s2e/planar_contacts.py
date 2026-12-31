"""Recover T junctions hidden by the width of a circular outline.

The last visible interior pixel is often several pixels from the actual
intersection, particularly when a long curve grazes a circle. Estimate the
incoming curve outside the mixed-ink neighborhood, then move every incident
edge to the same verified intersection before fitting its final controls.
"""
from collections import defaultdict

import cv2
import numpy as np

from planar_fit import Segment, _arc_center, norm, unit


def _contact(graph, refs, scale):
    """One unmodeled stroke terminates on two adjacent arcs of one disk."""
    if len(refs) != 3:
        return None
    circles, arms = [], []
    for ref in refs:
        edge = graph.edge(ref)
        if not (edge.left and edge.right and edge.ink):
            return None
        if not edge.segments:
            arms.append(ref)
            continue
        s = edge.segments[0]
        if len(edge.segments) != 1 or not s.arc or s.arc[0] != s.arc[1]:
            return None
        circles.append((_arc_center(s), s.arc[0]))
    if len(arms) == 1:
        (c, r), (d, t) = circles
        if norm(c-d)+abs(r-t) < .001*scale:
            return arms[0], c, r
    return None


def _arc(edge, center, radius):
    a, b = edge.points[[0, -1]]
    angles = np.unwrap(np.arctan2(*(edge.points-center).T[::-1]))
    turn = angles[-1]-angles[0]
    edge.segments = [Segment(a, b, arc=(radius, radius, 0, int(abs(turn) > np.pi), int(turn > 0)))]


def _can_slide(graph, refs, point):
    # Even two independently valid updates may approach each other on a
    # short arc. Limit each move to less than half its available chord.
    for ref in refs:
        edge = graph.edge(ref)
        if edge.segments:
            s = edge.oriented(ref)[0]
            if norm(point-s.start) > .42*norm(s.start-s.end):
                return False
    return True


def _slide(graph, refs, point):
    for ref in refs:
        edge = graph.edge(ref)
        edge.points[0 if ref > 0 else -1] = point
        if edge.segments:
            seg = edge.oriented(ref)[0]
            center = _arc_center(seg)
            seg.start[:] = point
            # Moving through a diameter changes the large-arc bit.
            a, b = seg.start-center, seg.end-center
            big = (a[0]*b[1]-a[1]*b[0])*(1 if seg.arc[-1] else -1) < 0.
            target = edge.segments[0 if ref > 0 else -1]
            target.arc = (*target.arc[:3], int(big), target.arc[-1])


def _extrapolate(points, center, radius, scale, start, stop):
    """Intersect a local quadratic with a circle in the stroke's tangent frame."""
    q = points[round(start*scale):round(stop*scale)]
    if len(q) < 10 or norm(q[-1]-q[0]) < .53*(stop-start)*scale:
        return None
    axis = unit(q[-1]-q[0])
    frame = np.array([axis, axis[::-1]*[-1., 1.]])
    t, y = ((q-points[0])@frame.T).T
    if t[0] < 0 or np.min(np.diff(t)) < -.3*scale:
        return None
    design = np.column_stack((t*t, t, np.ones(len(t))))
    a, b, d = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = np.abs(design @ [a, b, d]-y)
    if residual.mean() > .14*scale or residual.max() > .46*scale or abs(b) > .65:
        return None
    u, v = (center-points[0])@frame.T
    roots = np.roots([a*a, 2*a*b, 1+b*b+2*a*(d-v), 2*(b*(d-v)-u), u*u+(d-v)**2-radius**2])
    valid = []
    for root in roots:
        z = root.real
        if abs(root.imag) > .0001 or abs(z) > 10*scale or z > t[0]-.6*scale:
            continue
        hit = points[0] + np.array([z, a*z*z+b*z+d]) @ frame
        # Reject near tangencies and the solution approaching from inside.
        if (axis+(2*a*z+b)*frame[1]) @ (hit-center) >= .115*radius:
            valid.append(hit)
    return valid[0] if len(valid) == 1 else None


def _arrival(points, center, radius, scale):
    """Require agreement across at least two tangent estimation windows."""
    if radius < 9*scale or len(points) < 30*scale:
        return None
    hits = []
    for a, b in ((5, 28), (8, 38), (12, 45), (15, 58)):
        if len(points) < (b+2)*scale:
            continue
        candidate = _extrapolate(points, center, radius, scale, a, b)
        if candidate is not None:
            hits.append(candidate)
    if len(hits) < 2:
        return None
    hits = np.asarray(hits)
    ok = norm(hits-np.median(hits, axis=0)) < 1.05*scale
    if ok.sum() < 2:
        return None
    point = center + radius*unit(hits[ok].mean(axis=0)-center)
    if .30*scale < norm(point-points[0]) < min(.22*radius, .22*len(points), 9*scale):
        return point
    return None


def _supported(gray, start, end, center, radius, scale):
    """Never continue across a gap or through the front disk."""
    p = np.linspace(start, end, 21)
    if np.min(norm(p-center)) < radius-.12*scale:
        return False
    sample = cv2.remap(gray, np.float32(p[:, None]-.5), None, cv2.INTER_LINEAR)
    return sample.max() < 74 and np.mean(sample) < 30


def _complete_circles(graph, scale, loops):
    """Recover noisy fragments between agreeing independently observed arcs."""
    for ring in graph.rings:
        if ring.area <= 0 or id(ring) in loops or len(ring.refs) < 3:
            continue
        edges = [graph.edge(j) for j in ring.refs]
        fixed = [e for e in edges if e.segments]
        missing = [e for e in edges if not e.segments]
        if len(fixed) < 2 or not missing or not all(e.ink for e in edges):
            continue
        arcs = [e.segments[0] for e in fixed]
        if not all(s.arc and s.arc[0] == s.arc[1] for s in arcs):
            continue
        center, r = _arc_center(arcs[0]), arcs[0].arc[0]
        if not .92 < ring.area/(np.pi*r*r) < 1.08:
            continue
        if any(s.arc[0] != r or norm(_arc_center(s)-center) > .01*scale for s in arcs):
            continue
        if any(max(abs(norm(e.points[[0, -1]]-center)-r)) > .05*scale for e in missing):
            continue
        span = sum(norm(np.diff(e.points, axis=0)).sum() for e in fixed)
        if span < np.pi*r:
            continue
        err = abs(norm(np.vstack([e.points for e in missing])-center)-r)
        if (np.median(err) < .12*scale and np.percentile(err, 85) < 1.1*scale
                and err.max() < min(.08*r, 3.7*scale)):
            for edge in missing:
                _arc(edge, center, r)
            loops[id(ring)] = center, r


def _intersection(center, radius, other, r, anchor):
    """Nearest non-grazing intersection of two circles."""
    d = norm(other-center)
    if d >= radius+r or d <= abs(radius-r):
        return None
    offset = (radius**2-r**2+d*d)/(2*d)
    h = np.sqrt(max(0., radius**2-offset**2))
    if h < .2*min(radius, r):
        return None
    axis = unit(other-center)
    mid = center+offset*axis
    side = h*axis[::-1]*[-1., 1.]
    return mid+side if norm(mid+side-anchor) < norm(mid-side-anchor) else mid-side


def _concentric(graph, samples, scale):
    """Fall back to an independently observed center on low-contrast rims.

    A dark pigment can pull a fraction of the samples to the outer side
    of the pen. Only accept a common center and pixel-aligned radius with
    broad support and a hard limit on every radial residual.
    """
    for edge in graph.edges:
        if not edge.segments:
            continue
        s = edge.segments[0]
        if not s.arc or s.arc[0] != s.arc[1]:
            continue
        center = _arc_center(s)
        d = norm(samples-center)
        radius = np.median(d)
        whole = round(float(radius))
        if (whole > 0 and s.arc[0] > 1.2*radius and abs(whole-radius) < .19*scale
                and np.mean(abs(d-whole) < .32*scale) > .60 and max(abs(d-whole)) < 1.55*scale):
            return center, whole
    return None


def _partial_circles(graph, ports, scale, fit):
    """Two faces separated by multiple arcs with other disks in front."""
    pairs = defaultdict(list)
    for j in ports:
        if -j in ports and j > 0:
            e = graph.edge(j)
            pairs[tuple(sorted((e.left, e.right)))].append(j)
    for refs in pairs.values():
        if len(refs) < 2:
            continue
        trim = max(2, round(4*scale))
        samples = np.vstack([graph.edge(j).points[trim:-trim] for j in refs])
        if len(samples) < 32*scale:
            continue
        model = fit(samples, scale) or _concentric(graph, samples, scale)
        if not model:
            continue
        c, radius = model
        angles = np.sort(np.arctan2(*(samples-c).T[::-1]))
        if np.diff(np.r_[angles, angles[0]+2*np.pi]).max() > .85*np.pi:
            continue
        joint = {}
        for j in refs+[-j for j in refs]:
            center, r, arms = ports[j]
            endpoint = graph.edge(j).points[0 if j > 0 else -1]
            x = _intersection(c, radius, center, r, endpoint)
            if (x is None or norm(x-endpoint) > min(3*scale, .43*r)
                    or not _can_slide(graph, arms, x)):
                break
            joint[j] = x
        else:
            for j, point in joint.items():
                _slide(graph, ports[j][2], point)
            for j in refs:
                _arc(graph.edge(j), c, radius)


def refine_contacts(graph, scale, loops, gray, fit):
    """Process whole disks, interrupted disks, then individual arrivals."""
    _complete_circles(graph, scale, loops)
    ports = {}
    for refs in graph.nodes.values():
        hit = _contact(graph, refs, scale)
        if hit:
            j, center, radius = hit
            ports[j] = (center, radius, refs)
    _partial_circles(graph, ports, scale, fit)
    for j, (center, radius, refs) in ports.items():
        edge = graph.edge(j)
        if edge.segments:
            continue
        p = edge.points if j > 0 else edge.points[::-1]
        x = _arrival(p, center, radius, scale)
        if x is None or not _can_slide(graph, refs, x):
            continue
        cut = round(7*scale)
        if _supported(gray, x, p[cut], center, radius, scale):
            _slide(graph, refs, x)
            # The old, mixed-ink endpoint would introduce a false bend.
            p[:cut] = np.linspace(x, p[cut], cut, endpoint=False)


def covered_ends(graph, pens, scale):
    """Mark ends where a round cap would protrude into a thinner disk.

    A butt cap is safe only when its full diameter is inside the crossing
    pen. SVG applies the cap style to both ends of a path at once.
    """
    safe, thicker = set(), set()
    for refs in graph.nodes.values():
        if len(refs) != 3 or any(abs(ref) not in pens for ref in refs):
            continue
        for i, ref in enumerate(refs):
            a, b = refs[i-2], refs[i-1]
            s = graph.edge(a).oriented(a)[0]
            t = graph.edge(b).oriented(b)[0]
            if (not (s.arc and t.arc) or s.arc[0] != s.arc[1] or t.arc[0] != t.arc[1]
                    or s.arc[0] != t.arc[0]):
                continue
            center = _arc_center(s)
            if norm(center-_arc_center(t)) > .001*scale:
                continue
            tip = graph.edge(ref).oriented(ref)[0]
            if tip.arc:
                if tip.arc[0] != tip.arc[1]:
                    continue
                across = unit(tip.start-_arc_center(tip))
            else:
                ray = (tip.controls[0] if tip.controls else tip.end)-tip.start
                across = unit(ray)[::-1]*[-1., 1.]
            sw = pens[abs(ref)]
            rim = min(pens[abs(a)], pens[abs(b)])
            endpoints = tip.start + np.array([-.5, .5])[:, None]*sw*across
            if np.max(abs(norm(endpoints-center)-s.arc[0])) < .5*rim:
                safe.add(ref)
                if sw-rim > .09*scale:
                    thicker.add(ref)
    return safe, thicker

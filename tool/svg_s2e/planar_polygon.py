"""Subpixel observations for straight boundaries and occluded polygon tips.

This pass runs after calibration and before final stroke grouping. It reads
only the native black-on-flat input and the fitted shared graph. Mixed or
unreliable drawings retain their existing corners, handles and pen widths.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, permutations
import math

import numpy as np

from planar_calibrate import _arc, _ink_target
from planar_crossings import CrossingCheck
from planar_fit import Segment, _arc_center, fmt, join_pair, norm, unit
from planar_graph import Edge


@dataclass
class _Observation:
    n: np.ndarray
    h: float
    residual: float
    support: float
    width: float


    def signed(self, p):
        return p @ self.n - self.h


def _line(q):
    center = q.mean(0)
    a = q - center
    n = np.linalg.eigh(a.T @ a)[1][:, 0]
    return (n, float(n @ center))


def _measure(s, edge, rgb, colors, scale):
    """Integrate two visible flanks independently and fit their bisector."""
    a, b = (s.start, s.end)
    delta = b - a
    length = norm(delta)
    if length < 12 * scale or edge.left == 0 or edge.right == 0:
        return
    major = int(abs(delta[1]) > abs(delta[0]))
    minor = 1 - major
    left, right = (colors[edge.left], colors[edge.right])
    normal = np.array([-delta[1], delta[0]]) / length
    if normal[minor] < 0:
        left, right = (right, left)
    if min(max(left), max(right)) < 24:
        return
    # One exact row (or column) at a time, no interpolation along the ink normal.
    low, high = sorted([a[major], b[major]])
    step = abs(normal[minor])
    trim = min(8.0 * scale, 0.205 * length)
    z = np.arange(math.ceil(low + trim * step - 0.5), math.floor(high - trim * step - 0.5) + 1)
    if len(z) < 7:
        return
    frac = (z + 0.5 - a[major]) / delta[major]
    center = a[minor] + frac * delta[minor]
    side = int(math.ceil(7 * scale))
    offsets = np.arange(-side, side + 1)
    pos = np.floor(center).astype(int)[:, None] + offsets[None, :]
    if major == 0:
        y, x = (pos, z[:, None])
    else:
        y, x = (z[:, None], pos)
    values = rgb[y.clip(0, rgb.shape[0] - 1), x.clip(0, rgb.shape[1] - 1)].astype(float)
    intensity = values.max(axis=2)
    # The nearest fully black sample selects the correct pen at a narrow channel.
    anchor = np.argmin(intensity + 1.25 * np.abs(pos + 0.5 - center[:, None]), axis=1)
    idx = np.arange(len(anchor))
    keep = intensity[idx, anchor] < max(18, 0.2 * min(max(left), max(right)))
    x0 = pos[idx, anchor] + 0.5
    halves = []
    for direction, color in ((-1, left), (1, right)):
        ref = np.asarray(color, dtype=float)
        slots = anchor[:, None] + direction * np.arange(1, side + 1)[None, :]
        observed = values[idx[:, None], np.clip(slots, 0, 2 * side)]
        visible = np.clip(observed @ ref / float(ref @ ref), 0, 1)
        remain = 1 - visible
        # Stop at the first plateau, so a neighboring stroke cannot pull the fit.
        definite = remain < 0.081
        first = np.argmax(definite, axis=1)
        keep &= definite.any(axis=1)
        same = np.linalg.norm(observed[idx, first] - ref, axis=1) < max(18, 0.11 * norm(ref))
        keep &= same
        running = np.arange(side)[None, :] < first[:, None]
        partial = (remain * running).sum(axis=1)
        halves.append(0.5 + partial)
    width = sum(halves) * step
    lo, hi = halves
    q = np.column_stack((z + 0.5, x0 + 0.5 * (hi - lo)))
    if major:
        q = q[:, ::-1]
    keep &= (width > 0.68 * scale) & (width < 5.1 * scale)
    if keep.sum() < max(0.62 * len(z), 7):
        return
    q, width = (q[keep], width[keep])
    # Remove local intersections and retain a contiguous, well-conditioned flank.
    ok = np.ones(len(q), bool)
    for _ in range(3):
        n, h = _line(q[ok])
        err = abs(q @ n - h)
        ok = err < max(0.105 * scale, 3 * np.median(err))
        if ok.sum() < max(6, 0.7 * len(q)):
            return
    support = np.ptp((q[ok] - a) @ unit(delta))
    if support < max(5.8 * scale, 0.39 * length):
        return
    cost = np.median(err)
    if np.percentile(err, 85) > 0.165 * scale or cost > 0.084 * scale:
        return
    if abs(n @ unit(delta)) > 0.23 or max(abs(np.array([a, b]) @ n - h)) > 4.7 * scale:
        return
    return _Observation(n, h, float(np.mean(err[ok])), float(support),
                        float(np.median(width[ok])))


def _key(p):
    return tuple(np.round(p, 6))


def _linear(s):
    return not s.arc and (not s.controls)


def _observations(graph, rgb, colors, scale):
    model = {}
    for j, e in enumerate(graph.edges, 1):
        if not e.ink or not e.left or (not e.right):
            continue
        for k, s in enumerate(e.segments):
            if s.arc:
                continue
            v = _measure(s, e, rgb, colors, scale)
            if v:
                model[j, k] = v
    return model


def _aligned(seg, obs, scale):
    a, b = (seg.start, seg.end)
    if max(abs(obs.signed(np.array([a, b])))) > 0.82 * scale:
        return False
    controls = np.array(seg.controls)
    if max(abs(obs.signed(controls))) > 1.12 * scale:
        return False
    if np.min(np.diff(np.vstack([a, controls, b]), axis=0) @ unit(b - a)) < -0.15 * scale:
        return False
    return True


def _circle_join(segments, lines, p, scale):
    """Solve along the common circle, ignoring unstable near-tangencies."""
    arcs = [s for s in segments if s.arc]
    if not arcs or not lines:
        return
    c = _arc_center(arcs[0])
    r = arcs[0].arc[0]
    if any(s.arc[0] != s.arc[1] or abs(s.arc[0] - r) > 1e-5 or
           norm(_arc_center(s) - c) > 1e-5 for s in arcs):
        return
    if any((norm(s.end - s.start) > 1.95 * r for s in arcs)):
        return
    q = p.copy()
    for _ in range(3):
        u = unit(q - c)
        v = u[::-1] * [-1, 1]
        dn = np.array([o.n @ v for o in lines])
        if dn @ dn < 0.1:
            return
        q -= v * (dn @ np.array([o.signed(q) for o in lines])) / (dn @ dn)
        q = c + r * unit(q - c)
    if norm(q - p) > 0.65 * scale or max((abs(o.signed(q)) for o in lines)) > 0.16 * scale:
        return
    return q


def _support_ratio(graph, obs):
    length = sum((norm(s.end - s.start) for e in graph.edges if e.ink for s in e.segments))
    measured = sum((v.support for v in obs.values()))
    return float(measured / max(length, 1.0))


def _adjust(graph, obs, scale, *, restricted=False):
    # Every distinct vertex maps to all array references held by the adjacent
    # segments. Mutations affect both directed walks and the separate game paths.
    outgoing = defaultdict(list)
    pool = defaultdict(list)
    blocked = set()
    flags = defaultdict(int)
    edges = {}
    for j, e in enumerate(graph.edges, 1):
        for k, s in enumerate(e.segments):
            m = obs.get((j, k))
            if not restricted and m and s.controls and _aligned(s, m, scale):
                s.controls = ()
                flags['straightened'] += 1
            if s.controls:
                m = None
            endpoints = (_key(s.start), _key(s.end))
            edges[j, k] = endpoints
            for r in (0, 1):
                seg = s if r == 0 else s.reverse()
                key = endpoints[r]
                pool[key].append(seg.start)
                outgoing[key].append((seg, m, (j, k)))
                if not e.ink or not (e.left and e.right) or seg.controls:
                    blocked.add(key)
    old = {k: v[0].copy() for k, v in pool.items()}
    pos = {k: p.copy() for k, p in old.items()}
    locked = set(blocked)
    for key, rays in outgoing.items():
        if key in blocked or restricted:
            continue
        p = old[key]
        lines = [m for s, m, i in rays if m is not None]
        arms = [s for s, m, i in rays]
        if any((s.arc for s in arms)):
            q = _circle_join(arms, lines, p, scale)
            if q is None:
                locked.add(key)
                continue
            pos[key] = q
            locked.add(key)
            flags['circle'] += 1
            continue
        if len(lines) < 2:
            continue
        mat = np.stack([m.n for m in lines])
        rhs = np.array([m.h for m in lines])
        q, _, rank, _ = np.linalg.lstsq(mat, rhs, rcond=0.095)
        if rank < 2:
            continue
        length = min((norm(s.end - p) for s in arms))
        if max(abs(mat @ q - rhs)) > 0.31 * scale or norm(q - p) > min(1.95 * scale, 0.19 * length):
            continue
        # A grid prior needs actual support on at least two nonparallel flanks.
        grid = np.round(q / scale) * scale
        if abs(q - grid).max() < 0.18 * scale and max(abs(mat @ grid - rhs)) < 0.23 * scale:
            q = grid
        if len(arms) != len(lines) and norm(q - p) > 0.28 * scale:
            continue
        if norm(q - p) > 1e-05:
            flags['ray'] += 1
        pos[key] = q
    # Build maximal near-straight carriers. Project to the endpoints of the
    # whole run so all hidden subdivisions are exactly collinear, including
    # a tiny extension where only one side provided reliable ink evidence.
    links = {}
    for key, rays in outgoing.items():
        if key in locked:
            continue
        candidates = []
        for (s, m, i), (t, v, j) in combinations(rays, 2):
            if not _linear(s) or not _linear(t):
                continue
            if m is None and v is None and (not join_pair(s.reverse(), t)):
                continue
            p = pos[key]
            a = pos[_key(s.end)]
            b = pos[_key(t.end)]
            x = a - p
            y = b - p
            if min(norm(x), norm(y)) < 0.48 * scale or norm(b - a) < 10 * scale:
                continue
            d = unit(x) @ unit(y)
            if d > -0.991:
                continue
            axis = unit(b - a)
            off = norm(p - a - axis * ((p - a) @ axis))
            if off > (0.06 if restricted else 0.245) * scale:
                continue
            if m is not None and v is not None:
                if abs(m.n @ v.n) < 0.9991:
                    continue
            candidates.append((float(off / scale + 8 * (1 + d)), i, j))
        for _, i, j in sorted(candidates):
            if (key, i) in links or (key, j) in links:
                continue
            links[key, i] = j
            links[key, j] = i
    touched = set()
    groups = []
    for key, i in links:
        if i in touched:
            continue
        chain = [i]
        touched.add(i)
        for _ in range(2):
            k = key
            seg = i
            if _ == 1:
                k = next((u for u in edges[i] if u != key), key)
            while (other := links.get((k, seg))) is not None and other not in touched:
                chain.append(other)
                touched.add(other)
                u, v = edges[other]
                k = u if k == v else v
                seg = other
            chain.reverse()
        degree = defaultdict(int)
        for j in chain:
            for key in edges[j]:
                degree[key] += 1
        ends = [key for key, num in degree.items() if num == 1]
        if len(ends) != 2:
            continue
        middle = [key for key, num in degree.items() if num == 2]
        a, b = (pos[u] for u in ends)
        axis = unit(b - a)
        if norm(b - a) < 10 * scale:
            continue
        limit = (0.06 if restricted else 0.32) * scale
        if any(norm(pos[u] - a - axis * ((pos[u] - a) @ axis)) > limit for u in middle):
            continue
        if (restricted and any((not _linear(s) or
            norm(s.end - s.start) < 4.0 * scale for u in middle for s, _, _ in outgoing[u]))):
            continue
        groups.append((ends, middle))
    # A crossing of two through-runs has a single intersection. Freeze partial
    # dependencies rather than oscillating between non-concurrent constraints.
    carriers = defaultdict(list)
    for ends, middle in groups:
        for u in middle:
            carriers[u].append(ends)
    for _ in range(5):
        for key, axes in carriers.items():
            if len(axes) > 2:
                continue
            mat = []
            rhs = []
            for a, b in axes:
                n = unit(pos[b] - pos[a])[::-1] * [-1, 1]
                mat.append(n)
                rhs.append(pos[a] @ n)
            if len(axes) == 1:
                q = pos[key] + mat[0] * (rhs[0] - pos[key] @ mat[0])
            elif abs(np.linalg.det(mat)) > 0.14:
                q = np.linalg.solve(mat, rhs)
            else:
                continue
            if norm(q - old[key]) < (0.06 if restricted else 2.0) * scale:
                pos[key] = q
    for u, refs in pool.items():
        for p in refs:
            p[:] = pos[u]
    flags['carriers'] = len(groups)
    flags['middle'] = len(carriers)
    # Keep the sample endpoints consistent for downstream exporters. Do not
    # move the actual analytic ends of isolated loops to their first sample.
    for e in graph.edges:
        if e.anchored and e.segments:
            e.points[0] = e.segments[0].start
            e.points[-1] = e.segments[-1].end
    return dict(flags)


def _intersection(a, b):
    M = np.array([a.n, b.n])
    if abs(np.linalg.det(M)) < 0.21:
        return
    return np.linalg.solve(M, [a.h, b.h])


def _front(graph, r):
    return graph.edge(r).oriented(r)[0]


def _set_head(graph, r, pt):
    edge = graph.edge(r)
    if r > 0:
        edge.segments[0].start = pt.copy()
        edge.points[0] = pt
    else:
        edge.segments[-1].end = pt.copy()
        edge.points[-1] = pt


def _tip(graph, r, anchor, corner):
    edge = graph.edge(r)
    _set_head(graph, r, corner)
    if r > 0:
        edge.segments.insert(0, Segment(anchor.copy(), corner.copy()))
        edge.points = np.vstack((anchor, edge.points))
    else:
        edge.segments.append(Segment(corner.copy(), anchor.copy()))
        edge.points = np.vstack((edge.points, anchor))


def _split(graph, index, refs, A, B, Q, width):
    f, g, h, k = refs
    # Rewrite both signed face walks atomically. A positive reference runs
    # from A to B through Q. No new labels and no duplicated ink.
    node = {f: 0, k: 0, g: 1, h: 1}
    new = len(graph.edges) + 1
    changes = []
    faces = {}
    for ring in graph.rings:
        revised = []
        for j, r in enumerate(ring.refs):
            nxt = ring.refs[(j + 1) % len(ring.refs)]
            revised.append(r)
            if -r in node and nxt in node and (node[-r] != node[nxt]):
                sign = 1 if node[-r] == 0 else -1
                revised.append(sign * new)
                if sign in faces:
                    return False
                faces[sign] = ring.face
        if revised != ring.refs:
            changes.append((ring, revised))
    if len(faces) != 2 or faces[1] == faces[-1] or (not all(faces.values())):
        return False
    for ring, updated in changes:
        ring.refs = updated
    for r, side in node.items():
        _set_head(graph, r, A if side == 0 else B)
    chain = Edge(faces[1], faces[-1], np.array([A, Q, B]), True, True, width,
                 [Segment(A.copy(), Q.copy()), Segment(Q.copy(), B.copy())])
    graph.edges.append(chain)
    graph.nodes[index] = [f, k, new]
    graph.nodes[min(0, min(graph.nodes)) - 1] = [g, h, -new]
    return True


def _residual(pixels, target, lines, half):
    ink = np.zeros(len(pixels))
    for a, b in lines:
        v = b - a
        t = np.clip((pixels - a) @ v / max(1e-08, v @ v), 0.0, 1.0)
        dist = norm(pixels - a - v * t[:, None])
        ink = np.maximum(ink, np.clip(half + 0.5 - dist, 0, 1))
    return float(abs(ink - target).sum())


def _recover(graph, rgb, scale, evidence):
    """Check nonconcurrent incident rays for a short occluded foreground tip.

    A four-ray contraction can hide two different T contacts. A three-ray
    contraction can hide one bend. The two solutions have different signed
    face walks, but neither creates a new fill or renumbers a region.
    """
    target = None
    traces = []
    for index, refs in list(graph.nodes.items()):
        degree = len(refs)
        if degree not in (3, 4):
            # The extra segment is justified only by measured visible ink.
            continue
        if len(set(map(abs, refs))) != degree:
            continue
        obs = {r: evidence.get((abs(r), 0 if r > 0 else len(graph.edge(r).segments) - 1)) for r in refs}
        if not all(obs.values()):
            continue
        if any((s.controls or s.arc for s in [_front(graph, r) for r in refs])):
            continue
        if (min((o.support for o in obs.values())) < 12 * scale or
            max((o.residual for o in obs.values())) > 0.07 * scale):
            continue
        place = np.mean([_front(graph, r).start for r in refs], axis=0)
        mat = np.stack([v.n for v in obs.values()])
        rhs = np.array([v.h for v in obs.values()])
        shared = np.linalg.lstsq(mat, rhs, rcond=0.07)[0]
        residual = abs(mat @ shared - rhs)
        if max(residual) < 0.68 * scale:
            continue
        width = np.median([v.width for v in obs.values()])
        if max((abs(o.width - width) for o in obs.values())) > 0.55 * scale:
            continue
        if target is None:
            target = _ink_target(rgb)
        if target is None:
            continue
        delta = {r: _front(graph, r).end - place for r in refs}
        ahead = {r: _front(graph, r).end for r in refs}
        ys, xs = np.mgrid[-int(11 * scale):int(11 * scale) + 1, -int(11 * scale):int(11 * scale) + 1]
        yy = ys.ravel() + round(place[1])
        xx = xs.ravel() + round(place[0])
        if xx.min() < 0 or yy.min() < 0 or xx.max() >= rgb.shape[1] or (yy.max() >= rgb.shape[0]):
            continue
        pixels = np.column_stack((xx + 0.5, yy + 0.5))
        mask = target[yy, xx]
        base = _residual(pixels, mask, [(place, ahead[r]) for r in refs], width * 0.5)
        choices = []
        if degree == 4:
            ordered = sorted(refs, key=lambda r: np.arctan2(*delta[r][::-1]))
            orders = [ordered[j:] + ordered[:j] for j in range(4)]
        else:
            orders = list(permutations(refs))
        for order in orders:
            f, g, k = (order[0], order[1], order[-1])
            Q = _intersection(obs[f], obs[g])
            A = _intersection(obs[f], obs[k])
            if A is None or Q is None:
                continue
            if not (0.64 * scale < norm(Q - A) < 10.5 * scale and (Q - A) @ delta[f] < 0):
                continue
            if max(norm(place - A), norm(place - Q)) > 7.25 * scale:
                continue
            B = A
            if degree == 4:
                h = order[2]
                B = _intersection(obs[g], obs[h])
                if B is None or norm(place - B) > 7.25 * scale:
                    continue
                if not (0.64 * scale < norm(Q - B) < 10.5 * scale and (Q - B) @ delta[g] < 0):
                    continue
                if norm(A - B) < 1.2 * scale:
                    continue
            lines = [(Q, ahead[f]), (Q, ahead[g]), (A, ahead[k])]
            if degree == 4:
                lines.append((B, ahead[h]))
            cost = _residual(pixels, mask, lines, width * 0.5)
            choices.append((cost, order, A, B, Q))
        if not choices:
            continue
        cost, order, A, B, Q = min(choices, key=lambda item: item[0])
        # The extra segment is justified only by measured visible ink.
        if base - cost < max(3.7 * scale ** 2, 0.16 * base):
            continue
        if degree == 4:
            if not _split(graph, index, order, A, B, Q, width):
                continue
        else:
            f, g, k = order
            _set_head(graph, f, A)
            _set_head(graph, k, A)
            _tip(graph, g, A, Q)
        traces.append((list(refs), np.round(place, 2).tolist(), np.round(Q, 2).tolist(),
                       round(base - cost, 1)))
    return traces


def _tile(pts, width, box, closed, miter):
    import cairocffi as cairo
    x, y, w, h = box
    surface = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
    ctx = cairo.Context(surface)
    ctx.translate(-x, -y)
    ctx.set_line_join(cairo.LINE_JOIN_MITER if miter else cairo.LINE_JOIN_ROUND)
    ctx.set_miter_limit(4.0)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_width(width)
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    if closed:
        ctx.close_path()
    ctx.stroke()
    return np.frombuffer(surface.get_data(), np.uint8).reshape(h, -1)[:, :w].astype(np.float32) / 255.0


def _draw_run(ctx, d):
    """Draw our own path_d command stream once. Return only one linear run."""
    tokens = iter(d.split())
    linear = True
    closed = False
    points = []
    for command in tokens:
        if command == "M":
            if points:
                linear = False
            xy = float(next(tokens)), float(next(tokens))
            ctx.move_to(*xy)
            points.append(xy)
        elif command == "L":
            xy = float(next(tokens)), float(next(tokens))
            ctx.line_to(*xy)
            points.append(xy)
        elif command == "Z":
            ctx.close_path()
            closed = True
        elif command == "C":
            ctx.curve_to(*[float(next(tokens)) for _ in range(6)])
            linear = False
        elif command == "A":
            arc = tuple(float(next(tokens)) for _ in range(5))
            end = np.array([float(next(tokens)), float(next(tokens))])
            _arc(ctx, Segment(np.array(ctx.get_current_point()), end, arc=arc))
            linear = False
        else:
            raise ValueError("Unexpected internal path command")
    if linear and len(points) > 1:
        return np.asarray(points), closed
    return None


def _prefer_miter(points, closed, width, visible, target, scale):
    """Accept only if extra ink outside other strokes agrees with the PNG."""
    pad = math.ceil(2 * width + 1)
    x, y = np.maximum(0, np.floor(points.min(0)).astype(int) - pad)
    u, v = np.minimum(target.shape[::-1], np.ceil(points.max(0)).astype(int) + pad)
    if u <= x or v <= y:
        return False
    box = (int(x), int(y), int(u - x), int(v - y))
    old = _tile(points, width, box, closed, False)
    new = _tile(points, width, box, closed, True)
    base = visible[y:v, x:u]
    marked = np.maximum(new, base)
    changed = (marked - base > .08) & (new - old > .08)
    count = int(changed.sum())
    if count <= 2 * scale**2:
        return False
    ref = target[y:v, x:u]
    gain = (abs(base - ref) - abs(marked - ref))[changed].sum()
    return bool(gain > max(1.1 * scale**2, .18 * count))


def polygon_pens(runs, rgb, scale, report):
    """Resolve (width, use_miter) for each (d, width, butt_cap) in order.

    Supply only the natural-width black preview. Pass a false report to
    leave fixed pens, custom pens and other profiles unchanged. No SVG is
    constructed here. All decisions see the same unmodified coverage.
    """
    fallback = [(width, False) for _, width, _ in runs]
    if not report or not report.get("dominant") or not runs:
        return fallback
    target = _ink_target(rgb)
    if target is None:
        return fallback

    import cairocffi as cairo
    height, width = target.shape
    surface = cairo.ImageSurface(cairo.FORMAT_A8, width, height)
    ctx = cairo.Context(surface)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    candidates = []
    for i, (d, pen, butt) in enumerate(runs):
        w = float(fmt(pen))
        if w <= 0.:
            continue
        ctx.set_line_cap(cairo.LINE_CAP_BUTT if butt else cairo.LINE_CAP_ROUND)
        ctx.set_line_width(w)
        try:
            run = _draw_run(ctx, d)
        except (StopIteration, ValueError):
            # A future custom path must not influence another stroke's join.
            return fallback
        ctx.stroke()
        if butt or run is None:
            continue
        points, closed = run
        if norm(np.diff(points, axis=0)).sum() >= 18 * scale:
            candidates.append((i, points, closed, w))

    surface.flush()
    data = np.frombuffer(surface.get_data(), np.uint8).reshape(height, -1)
    visible = data[:, :width].astype(np.float32) / 255.
    nominal = report.get("consensus")
    result = fallback.copy()
    for i, points, closed, w in candidates:
        miter = len(points) > 2 and _prefer_miter(points, closed, w, visible, target, scale)
        pen = runs[i][1]
        if nominal is not None and .001 * scale < abs(w - nominal) < .125 * scale:
            pen = nominal
        result[i] = pen, miter
    return result


def _pen_consensus(obs, scale):
    # Shared edges often carry a second antialiased overlay. Estimate the
    # nominal width from the lower mode, never from one wide shared fringe.
    # Purely horizontal/vertical samples repeat one phase of the pixel grid.
    if sum((min(abs(o.n)) > 0.08 for o in obs.values())) < 3:
        return None
    widths = np.array([o.width for o in obs.values()]) / scale
    nominal = 0.5 * round(2.0 * np.percentile(widths, 20))
    if nominal < 1.5 or np.sum(abs(widths - nominal) < 0.08) < max(5, 0.25 * len(widths)):
        return None
    return nominal * scale


def _closed(graph, scale):
    for ring in graph.rings:
        parts = graph.segments(ring)
        if not parts:
            continue
        for a, b in zip(parts, parts[1:] + parts[:1]):
            if np.max(np.abs(a.end - b.start)) > 1e-05 * scale:
                return False
    return True


def refine_polygon_junctions(graph, rgb, colors, scale):
    """Atomically update the shared subdivision and keep existing ring ids.

    A nonempty 'split' invalidates any precomputed stroke runs and must be
    followed by a fresh grouping. Pass only black-on-flat drawings here.
    """
    obs = _observations(graph, rgb, colors, scale)
    ratio = _support_ratio(graph, obs)
    report = dict(split=[], observed=ratio, crossings=0)
    if not obs:
        return report
    candidate = deepcopy(graph)
    split = _recover(candidate, rgb, scale, obs)
    if split:
        obs = _observations(candidate, rgb, colors, scale)
    dominant = ratio >= 0.5
    move = _adjust(candidate, obs, scale, restricted=not dominant)
    if not dominant and not split and not move.get('middle'):
        return report
    if not _closed(candidate, scale):
        report['rollback'] = 'open face'
        return report
    pairs = CrossingCheck(candidate, scale).pairs()
    if (pairs or split) and CrossingCheck(candidate, scale, fine=True).pairs():
        report['rollback'] = 'crossing'
        return report
    graph.edges = candidate.edges
    graph.nodes = candidate.nodes
    for old, new in zip(graph.rings, candidate.rings):
        old.refs = new.refs
    report.update(move)
    report.update(split=split, dominant=dominant)
    if dominant:
        report['consensus'] = _pen_consensus(obs, scale)
    return report


def refresh_polygon_plan(graph, colors, bg, scale, nominal, share_loops, plan, report):
    """Use the existing allocator for invalidated chains, keeping calibrated pens."""
    if plan is None or not report.get('split'):
        return plan
    from planar_calibrate import _groups, InkPlan
    reuse, chains, groups = _groups(graph, colors, bg, scale, nominal, share_loops)
    pens = dict(plan.pens)
    for refs, _, pen in groups:
        for ref in refs:
            pens.setdefault(abs(ref), float(pen[0]))
    return InkPlan(reuse, chains, pens, plan.history)

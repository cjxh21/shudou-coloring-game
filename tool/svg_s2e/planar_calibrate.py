"""Raster feedback for shared black outlines in flat-color illustrations.

The graph keeps one primitive per original segment and both incident faces
read the same revised coordinates. Rendering uses the native measured pen,
even if a later game export requests a fixed display width.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from planar_compact import _sample, stroke_runs
from planar_crossings import CrossingCheck
from planar_fit import coalesce, join_pair, norm, unit


@dataclass
class InkPlan:
    """Reusable runs, remaining stroke chains and measured pen per unsigned edge."""
    reuse: dict[int, int | None]
    chains: list[list[int]]
    pens: dict[int, float]
    history: list[float]


def _ink_target(rgb):
    """Black over locally constant paint. A broad dark plateau is still paint."""
    peak = rgb.max(axis=2).astype(np.float32)
    kernel = np.ones((2, 2), np.uint8)
    hi, lo = cv.dilate(peak, kernel), cv.erode(peak, kernel)
    flat = (lo >= 9) & (hi - lo <= .8 + .025 * lo)
    flat = cv.dilate(flat.astype(np.uint8), kernel, anchor=(0, 0)).astype(bool)
    if flat.mean() < .12:
        return None
    dist, ids = cv.distanceTransformWithLabels(
        (~flat).astype(np.uint8), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
    ref = peak[flat][ids - 1]
    ref = np.where(dist > 3, np.maximum(ref, cv.dilate(peak, None)), ref)
    return np.clip(1. - peak / np.maximum(ref, 10.), 0., 1.)


def _arc(ctx, s):
    """SVG endpoint-form arc. Restore the canvas transform before stroking."""
    rx, ry, degrees, large, sweep = s.arc
    phi = math.radians(degrees)
    c, z = math.cos(phi), math.sin(phi)
    rot = np.array([[c, z], [-z, c]])
    radii = np.array([rx, ry])
    if min(radii) <= 0:
        ctx.line_to(*s.end)
        return
    q = (s.end - s.start) @ rot.T / (2. * radii)
    size = norm(q)
    if size < 1e-9:
        return
    radii = radii * max(size, 1.)
    q /= max(size, 1.)
    side = 1 if sweep != large else -1
    shift = unit(q)[::-1] * [-1., 1.] * math.sqrt(max(0., 1. - q @ q)) * side
    center = .5 * (s.start + s.end) + (shift * radii) @ rot
    start = math.atan2(*(-q - shift)[::-1])
    theta = 2 * math.asin(min(size, 1.))
    turn = (math.tau - theta if large else theta) * (1 if sweep else -1)
    ctx.save()
    ctx.translate(*center)
    ctx.rotate(phi)
    ctx.scale(*radii)
    draw = ctx.arc if sweep else ctx.arc_negative
    draw(0., 0., 1., start, start + turn)
    ctx.restore()


def _render(cairo, groups, shape, origin=None):
    """Only the editable shared pens are fitted. Free-detail paths stay intact."""
    h, w = shape
    surf = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
    ctx = cairo.Context(surf)
    if origin is not None:
        ctx.translate(-float(origin[0]), -float(origin[1]))
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_source_rgba(1., 1., 1., 1.)
    for _, parts, pen in groups:
        ctx.set_line_width(float(pen[0]))
        ctx.move_to(*parts[0].start)
        for s in parts:
            if s.arc:
                _arc(ctx, s)
            elif s.controls:
                ctx.curve_to(*s.controls[0], *s.controls[1], *s.end)
            else:
                ctx.line_to(*s.end)
        if np.array_equal(parts[0].start, parts[-1].end):
            ctx.close_path()
        ctx.stroke()
    surf.flush()
    data = np.frombuffer(surf.get_data(), np.uint8).reshape(h, surf.get_stride())
    return data[:, :w].astype(np.float32) / 255.


def _groups(graph, colors, bg, scale, nominal, share_loops):
    """Use the normal scalable export's pen allocation throughout the fit."""
    rings = sorted((r for r in graph.rings if r.area > 0 and r.face != bg),
                   key=lambda r: -r.area)
    reuse = share_loops(graph, rings, colors, scale)
    runs = []
    for i, chord in reuse.items():
        refs = rings[i].refs
        if chord is not None:
            k = refs.index(chord)
            refs = refs[k + 1:] + refs[:k]
        runs.append(refs)
    used = {abs(j) for refs in runs for j in refs}
    chains = list(stroke_runs(graph, used, scale))
    groups = []
    for refs in runs + chains:
        parts = [s for j in refs for s in graph.edge(j).oriented(j)]
        if not parts:
            continue
        closed = np.array_equal(parts[0].start, parts[-1].end)
        parts = coalesce(parts, closed)
        good = [graph.edge(j) for j in refs if graph.edge(j).width]
        lit = [e for e in good if min(colors[e.left].max(), colors[e.right].max()) > 32]
        chosen = lit or good
        if chosen:
            pen = sum(len(e.points) * e.width for e in chosen) / sum(len(e.points) for e in chosen)
            if abs(.5 * round(2. * pen) - pen) <= .06:
                pen = .5 * round(2. * pen)
        else:
            pen = nominal
        groups.append((refs, parts, np.array([pen], dtype=float)))
    return reuse, chains, groups


def _geometry(s):
    """Center, normal and endpoint/handle interpolation rows."""
    a, b = s.start, s.end
    if s.arc:
        p = _sample(s, 1.3)
        if len(p) < 4:
            return None
        vec = p[2:] - p[:-2]
        p = p[1:-1]
        basis = np.zeros((len(p), 4))
    else:
        length = norm(b - a)
        if s.controls:
            c, d = s.controls
            length = norm(a - c) + norm(c - d) + norm(d - b)
        if length < 1.6:
            return None
        t = np.linspace(0., 1., min(4096, max(5, int(length * 1.3) + 1)))[1:-1]
        u = 1. - t
        if s.controls:
            basis = np.column_stack([u**3, t**3, 3*u*u*t, 3*t*t*u])
            p = basis @ np.array([a, b, c, d])
            vec = np.column_stack([u*u, 2*u*t, t*t]) @ np.array([c - a, d - c, b - d])
        else:
            z = np.zeros_like(t)
            basis = np.column_stack([u, t, z, z])
            p = u[:, None] * a + t[:, None] * b
            vec = np.broadcast_to(b - a, p.shape)
    return p, unit(vec)[:, ::-1] * [-1., 1.], basis


def _key(p):
    return tuple(np.rint(p * 1e6).astype(np.int64))


def _constraints(graph):
    """Protect exact coalescing, canvas clips, circular runs and G1 tangencies."""
    frozen, smooth = set(), []
    rays, pool = defaultdict(list), defaultdict(list)
    curved = False
    for edge in graph.edges:
        for s in edge.segments:
            for point in (s.start, s.end):
                k = _key(point)
                pool[k].append(point)
                if s.arc or not edge.ink or not (edge.left and edge.right):
                    frozen.add(k)
            if edge.ink and not s.arc:
                rays[_key(s.start)].append(s)
                rays[_key(s.end)].append(s.reverse())
                curved |= bool(s.controls)
    if not curved:
        # Flat polygon networks already have exact line-intersection constraints.
        frozen.update(pool)
    for k, outgoing in rays.items():
        for i, a in enumerate(outgoing):
            for b in outgoing[i+1:]:
                if join_pair(a.reverse(), b):
                    frozen.update((k, _key(a.end), _key(b.end)))
                elif a.controls or b.controls:
                    x = a.controls[0] if a.controls else a.end
                    y = b.controls[0] if b.controls else b.end
                    if unit(x - a.start) @ unit(y - b.start) < -1. + 1e-10:
                        smooth.append((a.start, x, bool(a.controls), y, bool(b.controls)))
    movable = [refs for k, refs in pool.items() if k not in frozen]
    return movable, smooth


def _project(smooth):
    for origin, x, free_x, y, free_y in smooth:
        if free_x and free_y:
            axis = unit(x - y)
        else:
            axis = unit(x - origin) if free_y else unit(origin - y)
        if free_x:
            x[:] = origin + norm(x - origin) * axis
        if free_y:
            y[:] = origin - norm(y - origin) * axis


def _design(graph, groups, movable, variables, scale, smooth):
    """One unknown pair per shared vertex or cubic handle, one width per run."""
    assignments = []
    penalty = [1.]  # column zero is a frozen sentinel, always weighted by zero

    def add(kind, refs, weight):
        index = len(penalty)
        penalty.extend([weight] * (1 if kind == 'w' else 2))
        assignments.append((kind, index, refs, refs[0].copy()))
        return index

    vertices, controls, pens = {}, {}, {}
    if 'v' in variables:
        for refs in movable:
            index = add('v', refs, .33)
            for point in refs:
                vertices[id(point)] = index
    if 'c' in variables:
        for edge in graph.edges:
            if edge.ink:
                for s in edge.segments:
                    for point in s.controls:
                        controls[id(point)] = add('c', [point], .045)
    for refs, _, pen in groups:
        wi = 0
        if 'w' in variables and .5 * scale < pen[0] < 6. * scale:
            wi = add('w', [pen], 1.75)
        for j in refs:
            pens[abs(j)] = (wi, pen[0])

    points, normals, widths, indices, rows, owners = [], [], [], [], [], []
    for j, edge in enumerate(graph.edges, 1):
        if j not in pens or not edge.ink:
            continue
        wi, width = pens[j]
        if not .60 * scale < width < 5. * scale:
            continue
        for s in edge.segments:
            a, b = (vertices.get(id(p), 0) for p in (s.start, s.end))
            c, d = [controls.get(id(p), 0) for p in s.controls] if s.controls else (0, 0)
            if not any((wi, a, b, c, d)):
                continue
            model = _geometry(s)
            if model is None:
                continue
            p, n, basis = model
            keep = (norm(p - s.start) > .50 * scale) & (norm(p - s.end) > .50 * scale)
            if not keep.any():
                continue
            p, n, basis = p[keep], n[keep], basis[keep]
            ids = np.array([a, a+1 if a else 0, b, b+1 if b else 0,
                            c, c+1 if c else 0, d, d+1 if d else 0, wi])
            coeff = np.zeros((len(p), len(ids)))
            coeff[:, :8] = (basis[:, :, None] * n[:, None, :]).reshape(-1, 8)
            coeff[:, 8] = .5
            coeff[:, ids == 0] = 0.
            points.append(p)
            owners.append(np.tile([edge.left, edge.right], (len(p), 1)))
            normals.append(n)
            widths.append(np.full(len(p), width))
            indices.append(np.broadcast_to(ids, coeff.shape))
            rows.append(coeff)
    if not points:
        return None
    # Linearized G1 constraints couple neighboring controls to their common
    # vertex. The two normal motions are length-weighted in opposite arms.
    tangent_rows, tangent_ids = [], []
    for v, x, free_x, y, free_y in smooth:
        a = (controls if free_x else vertices).get(id(x), 0)
        b = (controls if free_y else vertices).get(id(y), 0)
        c = vertices.get(id(v), 0)
        if not (a or b or c):
            continue
        normal = unit(x - y)[::-1] * [-1., 1.]
        beta = norm(y - v) / max(norm(x - v) + norm(y - v), 1e-8)
        ids = np.array([a, a+1 if a else 0, b, b+1 if b else 0,
                        c, c+1 if c else 0, 0, 0, 0])
        row = np.r_[beta * normal, (1 - beta) * normal, -normal, 0., 0., 0.]
        row[ids == 0] = 0.
        tangent_rows.append(6. * row)
        tangent_ids.append(ids)
    return (assignments, np.array(penalty), np.concatenate(points), np.concatenate(normals),
            np.concatenate(widths), np.concatenate(indices), np.concatenate(rows),
            tangent_rows, tangent_ids, np.vstack(owners))


def _solve(mat, rhs, ids, penalty):
    """Preconditioned CG on 9-by-9 blocks, one reduction per sampled segment."""
    if not len(ids):
        return np.zeros(len(penalty))
    cuts = np.r_[0, np.flatnonzero(np.any(np.diff(ids, axis=0), axis=1)) + 1, len(ids)]
    index = ids[cuts[:-1]]
    blocks = np.array([mat[i:j].T @ mat[i:j] for i, j in zip(cuts, cuts[1:])])
    flat = index.ravel()

    def gather(v):
        return np.bincount(flat, weights=v.ravel(), minlength=len(penalty))

    def hessian(x):
        return gather(np.einsum('nij,nj->ni', blocks, x[index])) + penalty * x

    diag = gather(np.diagonal(blocks, axis1=1, axis2=2)) + penalty
    x = np.zeros(len(penalty))
    r = np.bincount(ids.ravel(), weights=(mat * rhs[:, None]).ravel(), minlength=len(penalty))
    direction = r / diag
    old = direction @ r
    for _ in range(26):
        hd = hessian(direction)
        alpha = old / max(1e-12, direction @ hd)
        x += alpha * direction
        r -= alpha * hd
        z = r / diag
        new = z @ r
        if new < 1e-7:
            break
        direction = z + (new / max(old, 1e-12)) * direction
        old = new
    return x


def _visibility(rgb, labels, colors, scale):
    """Estimate exposed fractions of small fills under an antialiased black pen."""
    palette = np.float32([[0, 0, 0], *colors[1:]])
    counts = np.bincount(labels.ravel(), minlength=len(colors))
    allow = (counts < 340*scale**2) & (palette.max(1) >= 38)
    y, x = np.nonzero(allow[labels])
    c = palette[labels[y, x]]
    signal = rgb[y, x].astype(np.float32)
    alpha = np.clip((signal*c).sum(1)/(c*c).sum(1), 0., 1.)
    good = (alpha > .32) & (np.abs(signal-alpha[:, None]*c).max(1) <= 16)
    coverage = np.zeros(labels.shape, np.float32)
    coverage[y[good], x[good]] = alpha[good]
    return labels, coverage, allow


def _pressure(evidence, owners, side, p, normals, width, scale):
    """Estimate how far a pen flank must retreat to reveal measured paint.

    At junctions both flanks of an edge can be occluded by another stroke.
    The ordinary ink residual then provides no correction. Only a pixel
    belonging to this side of this edge can request more clearance.
    """
    labels, coverage, allow = evidence
    idx = np.flatnonzero(allow[owners])
    if not len(idx):
        return idx, np.empty(0)
    direction = side*normals[idx]
    radius = .5*width[idx]
    rim = p[idx]+direction*radius[:, None]
    r = min(6, round(1.7*scale))
    offsets = np.mgrid[-r:r+1, -r:r+1].reshape(2, -1)
    xx = np.clip(np.floor(rim[:, 0]).astype(int)[:, None]+offsets[0], 0, labels.shape[1]-1)
    yy = np.clip(np.floor(rim[:, 1]).astype(int)[:, None]+offsets[1], 0, labels.shape[0]-1)
    alpha = coverage[yy, xx]
    dx, dy = xx+.5-rim[:, 0, None], yy+.5-rim[:, 1, None]
    gap = dx*direction[:, 0, None]+dy*direction[:, 1, None]
    across = dx*direction[:, 1, None]-dy*direction[:, 0, None]
    valid = ((alpha > 0.) & (labels[yy, xx] == owners[idx, None])
             & (np.abs(across) <= .81) & (gap >= -radius[:, None]-.20*scale))
    gap -= alpha-.50
    gap += .20*across**2+.095
    residual = np.min(np.where(valid, gap, 0.), axis=1)
    hit = residual < -.055
    return idx[hit], np.maximum(-.80*scale, residual[hit])


def _correction(target, actual, model, scale, extra, evidence):
    """A flank's integrated alpha residual estimates its outward displacement."""
    _, penalty, p, n, width, indices, rows, tangent_rows, tangent_ids, owners = model
    coefs, right, which = [], [], []
    grid = np.linspace(0., 1., 14)
    radii = .50 * width + extra * scale

    def sample(plane, xy):
        return np.concatenate([cv.remap(plane, xy[i:i+16000], None, cv.INTER_LINEAR)
                               for i in range(0, len(xy), 16000)])

    for side in (-1., 1.):
        xy = (p[:, None, :] + side * grid[None, :, None] * radii[:, None, None]
              * n[:, None, :] - .5).astype(np.float32)
        dst, src = sample(target, xy), sample(actual, xy)
        # Occluded flanks at contacts, narrow channels and crossings are unreliable.
        weight = (np.clip((src[:, 0] - .5) * 2., 0., 1.)
                  * np.clip((.45 - src[:, -1]) / .36, 0., 1.)
                  * np.clip((.65 - dst[:, -1]) / .53, 0., 1.)
                  * np.clip((dst[:, 0] + .12) / .86, 0., 1.))
        keep = weight > .08
        r = dst - src
        rhs = (r.sum(1) - .5 * r[:, 0] - .5 * r[:, -1]) * radii / (len(grid) - 1)
        weight = np.sqrt(weight / np.maximum(1., np.abs(rhs) / (.58 * scale)))
        co = rows[keep].copy()
        # Translation has opposite signs on the flanks, pen width has equal signs.
        co[:, :8] *= side
        coefs.append(co * weight[keep, None])
        right.append(rhs[keep] * weight[keep])
        which.append(indices[keep])
        if evidence is not None:
            hit, motion = _pressure(evidence, owners[:, int(side > 0)], side, p, n, width, scale)
            if len(hit):
                co = rows[hit].copy()
                co[:, :8] *= side
                coefs.append(co*1.8)
                right.append(motion*1.8)
                which.append(indices[hit])
    if tangent_rows:
        coefs.append(np.array(tangent_rows))
        right.append(np.zeros(len(tangent_rows)))
        which.append(np.array(tangent_ids))
    return _solve(np.vstack(coefs), np.concatenate(right), np.vstack(which), penalty)


def _apply(assignments, correction, gain, scale):
    for kind, k, refs, original in assignments:
        if gain == 0.:
            updated = original
        elif kind == 'w':
            change = np.clip(correction[k], -.50 * scale, .50 * scale)
            updated = np.clip(original + gain * change, .70 * scale, 5.5 * scale)
        else:
            delta = correction[k:k+2]
            limit = (.9 if kind == 'v' else 2.4) * scale
            updated = original + delta * (gain * min(1., limit / max(.001, norm(delta))))
        for point in refs:
            point[:] = updated


def _minimum_derivative(q):
    """Minimum of the three Bernstein coefficients' quadratic on [0,1]."""
    a, b, c = q[:, 0], q[:, 1], q[:, 2]
    den = a - 2. * b + c
    t = np.clip((a - b) / np.maximum(den, 1e-12), 0., 1.)
    at_t = a * (1 - t)**2 + 2 * b * (1 - t) * t + c * t**2
    return np.minimum(np.minimum(a, c), at_t)


def _projections(controls):
    """Check the complete derivative, including its stationary point."""
    chord = controls[:, 3] - controls[:, 0]
    axis = unit(chord)
    steps = np.diff(controls, axis=1)
    parallel = np.einsum('ijk,ik->ij', steps, axis)
    directed = steps * np.sign(chord)[:, None, :]
    return np.column_stack([_minimum_derivative(parallel),
                            _minimum_derivative(directed[:, :, 0]),
                            _minimum_derivative(directed[:, :, 1])])


def _shape_guard(graph, scale, allow_controls=True):
    curves = [s for e in graph.edges if e.ink for s in e.segments if not s.arc]
    if not curves:
        return lambda repair=False: []
    points = [(s.start, *s.controls, s.end) if s.controls else
              (s.start, s.start, s.end, s.end) for s in curves]
    original = np.array(points)
    chord = original[:, 3] - original[:, 0]
    length = norm(chord)
    initial = _projections(original)
    check = initial >= -1e-7
    # Also preserve significant x/y monotonicity on spans under four full pen widths.
    check[:, 1:] &= ((length < 20. * scale)[:, None]
                    & (np.abs(chord) > .22 * length[:, None]))
    bound = np.minimum(.20 * initial, .07 * scale)
    valid = length > .15 * scale

    def violations(repair=False):
        current = np.array(points)
        delta = current[:, 3] - current[:, 0]
        rotation = np.einsum('ij,ij->i', delta, chord)
        backward = np.any(check & (_projections(current) < bound - 1e-7), axis=1)
        collapsed = rotation < .30 * length**2
        failed = np.flatnonzero(valid & (backward | collapsed))
        if allow_controls and repair:
            # First project individual endpoint tangents onto the allowed
            # half-spaces. Moving both endpoints can impair a neighboring edge.
            for j in failed:
                if not curves[j].controls or collapsed[j]:
                    continue
                a, b, c, d = points[j]
                axes = (unit(d - a), np.array([np.sign(d[0]-a[0]), 0.]),
                        np.array([0., np.sign(d[1]-a[1])]))
                for k in np.flatnonzero(check[j]):
                    v = axes[k]
                    floor = bound[j, k] + .002 * scale
                    b += v * max(0., floor - (b - a) @ v)
                    c -= v * max(0., floor - (d - c) @ v)
        return [points[j] for j in failed]

    return violations


def _safe_step(assignments, delta, gain, scale, violations, smooth):
    """Shorten only offending moves. Keep both arms of a smooth join in sync."""
    index = {id(point): (k, k+1) for kind, k, refs, _ in assignments if kind != 'w'
             for point in refs}
    linked = {}
    for origin, x, _, y, _ in smooth:
        cluster = [k for p in (origin, x, y) for k in index.get(id(p), ())]
        for k in cluster:
            linked.setdefault(k, set()).update(cluster)
    for attempt in range(5):
        _apply(assignments, delta, gain, scale)
        _project(smooth)
        for _ in range(2):
            if not violations(repair=True):
                return True
            _project(smooth)
        broken = violations()
        if not broken:
            return True
        bad = {k for refs in broken for p in refs for k in index.get(id(p), ())}
        bad.update(a for k in list(bad) for a in linked.get(k, ()))
        if not bad:
            break
        delta[list(bad)] *= .38 if attempt < 2 else 0.
    _apply(assignments, delta, 0., scale)
    return False


def _witnesses(target, baseline):
    """Preserve visible small paint and the separation of distinct pigment cores."""
    count, ids, stats, _ = cv.connectedComponentsWithStats(
        (target < .41).astype(np.uint8), connectivity=4)
    small = (stats[:, 4] >= 3) & (stats[:, 4] <= 144)
    small[0] = False
    y, x = np.nonzero(small[ids])
    owned = ids[y, x]
    seen = np.bincount(owned, weights=baseline[y, x] < .5, minlength=count)
    floor = np.where(seen >= 2, np.ceil(seen * .55), 0.)

    # A witness is the deepest common interior point of a source and an
    # initially visible output region. Ignore unmatched and isolated pixels.
    num, old = cv.connectedComponents((baseline < .5).astype(np.uint8), connectivity=4)
    common = (old > 0) & (ids > 0)
    dist = cv.distanceTransform(common.astype(np.uint8), cv.DIST_L2, 3)
    peak = np.zeros(num, np.float32)
    np.maximum.at(peak, old, dist)
    matched = np.bincount(old[common], minlength=num) >= 3
    flat = np.flatnonzero(common & (dist == peak[old]) & matched[old])
    _, first = np.unique(old.ravel()[flat], return_index=True)
    seeds = flat[first]
    origin = ids.ravel()[seeds]

    def lost_pixels(ink):
        after = np.bincount(owned, weights=ink[y, x] < .5, minlength=count)
        lost = (after < floor)[owned]
        pixels = np.column_stack([x[lost], y[lost]])
        n, new = cv.connectedComponents((ink < .5).astype(np.uint8), connectivity=4)
        out = new.ravel()[seeds]
        if not np.any(np.bincount(out, minlength=n)[1:] > 1):
            return pixels + .5
        # A previously spurious division inside one source island may close.
        merged = np.zeros(n, bool)
        for k in np.unique(out):
            if k and np.ptp(origin[out == k]):
                merged[k] = True
        if merged.any():
            # Find pixels that opened a bridge between neighboring interiors.
            mask = (old == 0) & merged[new]
            labels = np.float32(old)
            for r in (1, 2, 4):
                hi = cv.dilate(labels, None, iterations=r)
                lo = cv.erode(np.where(old, labels, np.float32(num)), None, iterations=r)
                cut = mask & (hi > lo)
                if cut.any():
                    break
            yy, xx = np.nonzero(cut if cut.any() else mask)
            pixels = np.vstack([pixels, np.column_stack([xx, yy])])
        return pixels + .5

    return lost_pixels


def calibrate(graph, rgb, colors, bg, scale, nominal, share_loops, *, steps=10,
              variables='vcw', labels=None):
    """Refine a shared flat-color graph in place, returning its scalable ink plan.

    Call after primitive fitting and before any fill path is emitted. The
    reference width is measured from the source, never a UI override.
    Skip for noisy/photographic profiles and for non-black ink. An empty
    result retains the original fit. Optional ablations use subsets of
    'v' (vertex), 'c' (control), 'w' (width).
    """
    if steps <= 0 or not graph.edges:
        return None
    try:
        import cairocffi as cairo
    except (ImportError, OSError):
        return None
    target = _ink_target(rgb)
    if target is None:
        return None
    reuse, chains, groups = _groups(graph, colors, bg, scale, nominal, share_loops)
    if not groups:
        return None
    movable, smooth = _constraints(graph)
    shape_violations = _shape_guard(graph, scale, 'c' in variables)
    crossing_check = CrossingCheck(graph, scale)
    if crossing_check.pairs():
        # A coarse chord at an acute angle may cut across a true arc.
        crossing_check = CrossingCheck(graph, scale, fine=True)
    evidence = _visibility(rgb, labels, colors, scale) if labels is not None else None

    def violations(repair=False):
        failed = shape_violations(repair)
        if failed:
            return failed
        # A locally monotone curve can still turn past its neighbor at a
        # T junction. Shorten the conflicting steps on both signed sides.
        for k, j, other, h, _ in crossing_check.pairs():
            for segment in (graph.edge(k).segments[j], graph.edge(other).segments[h]):
                failed.append((segment.start, *segment.controls, segment.end))
        return failed

    if 'c' not in variables:
        smooth = []
    actual = _render(cairo, groups, target.shape)
    lost_pixels = _witnesses(target, actual)
    initial_pen = [float(pen[0]) for _, _, pen in groups]
    error = float(np.abs(target - actual).sum())
    history = [round(error, 2)]
    for iteration in range(steps):
        model = _design(graph, groups, movable, variables, scale, smooth)
        if model is None:
            break
        delta = _correction(target, actual, model, scale, 1.65 if iteration < 2 else 1.10,
                            evidence)
        if not np.isfinite(delta).all():
            break
        previous = error
        for gain in (1., .45):
            if not _safe_step(model[0], delta.copy(), gain, scale, violations, smooth):
                continue
            ink = _render(cairo, groups, target.shape)
            lost = lost_pixels(ink)
            if len(lost):
                # Reject neighboring updates locally. A thin island should not
                # stop refinement of an unrelated path across the picture.
                if len(lost) > 256:
                    continue
                center = model[2]
                frozen = np.zeros(len(center), bool)
                for point in lost:
                    frozen |= norm(center - point) < 4.5 * scale
                guarded = delta.copy()
                guarded[model[5][frozen]] = 0.
                if not _safe_step(model[0], guarded, gain, scale, violations, smooth):
                    continue
                ink = _render(cairo, groups, target.shape)
                if len(lost_pixels(ink)):
                    continue
            new_error = float(np.abs(target - ink).sum())
            if new_error < error - .01:
                error, actual = new_error, ink
                history.append(round(error, 2))
                break
        else:
            _apply(model[0], delta, 0., scale)
            break
        if previous - error < max(.25, .001 * previous):
            break
    if len(history) == 1:
        return None
    # Keep a measured nominal pen if the fitted change is below subpixel noise.
    # This matters especially on very thin circular highlights.
    measured = [float(pen[0]) for _, _, pen in groups]
    for original, (_, _, pen) in zip(initial_pen, groups):
        if abs(pen[0] - original) <= .035 * scale:
            pen[0] = original
    simplified = _render(cairo, groups, target.shape)
    if len(lost_pixels(simplified)) or np.abs(target - simplified).sum() >= history[0]:
        for value, (_, _, pen) in zip(measured, groups):
            pen[0] = value
    pens = {abs(j): float(pen[0]) for refs, _, pen in groups for j in refs}
    return InkPlan(reuse, chains, pens, history)

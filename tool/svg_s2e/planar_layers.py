"""Produce a compact scaled SVG from a calibrated signed subdivision.

Every editable face keeps its ID. Only a boundary with a measured outline
may become a single path with both fill and stroke. Optimisation is done
from foreground to background, so geometry hidden under later paint can
be removed without changing other visible regions. Keep the signed graph
intact for independent hit regions in the fixed export.
"""
from __future__ import annotations

from copy import copy
from dataclasses import replace
from xml.sax.saxutils import quoteattr

import cairocffi as cairo
import cv2
import numpy as np

from planar_compact import arc_frame, stroke_runs
from planar_fit import Segment, coalesce, _arc_center
from planar_layer_fit import (LayerObjective, Shape, bbox, bezier, draw, new_buffer,
                              norm, pixels, polish, render_base, sample, trim)
from planar_layer_guard import choose, repair, untwist


def _as_curves(segs):
    """Arc conversion for the handful of adjacent mixed contours."""
    for seg in segs:
        if seg.controls:
            yield np.array([seg.start, *seg.controls, seg.end])
        elif not seg.arc:
            yield np.array([seg.start, seg.end])
        else:
            frame = arc_frame(seg)
            if frame is None:
                continue
            center, rs, R, start, span = frame
            a, b = seg.start, seg.end
            count = int(np.ceil(abs(span) / 2.35))
            t = np.linspace(start, start + span, count + 1)
            v = np.c_[np.cos(t), np.sin(t)]
            k = np.tan(0.25 * span / count) * 4.0 / 3.0
            pts = center + v * rs @ R
            pts[0], pts[-1] = (a, b)
            tang = k * (v[:, ::-1] * [-1.0, 1.0]) * rs @ R
            for j in range(count):
                yield np.array([pts[j], pts[j] + tang[j], pts[j + 1] - tang[j + 1], pts[j + 1]])


def _disk_hint(parts):
    """Recognise a common circle even across an arbitrary cut or foreground holes.

    Only positive sweeps along the outer perimeter vote. An inward arc on
    a punched-out cheek is not evidence for the circle of the whole region.
    A partial disk must also pass the compositing test below.
    """
    arcs = [p for p in parts if p.arc and p.arc[4] and p.arc[0] == p.arc[1]]
    if not arcs:
        return None
    radius = arcs[0].arc[0]
    center = _arc_center(arcs[0])
    if radius <= 0 or any(abs(p.arc[0]-radius) > .001
                          or norm(_arc_center(p)-center) > .001 for p in arcs):
        return None
    if len(parts) != len(arcs):
        span = 0.
        for p in arcs:
            a = 2*np.arcsin(min(1., norm(p.start-p.end)/(2*radius)))
            span += 2*np.pi-a if p.arc[3] else a
        if span < .8*np.pi:
            return None
    return (*center, radius, radius, 0.)


def _build(segs, key, clr, pen, closed=True):
    hint = _disk_hint(segs) if closed and key else None
    if hint is not None and all(p.arc and p.arc[4] for p in segs):
        return Shape(key, clr, pen, hint, None)
    segs = coalesce(segs, closed)
    if closed and len(segs) == 2 and segs[0].arc and segs[1].arc and np.allclose(segs[0].arc[:3], segs[1].arc[:3], atol=0.005):
        x, y = (segs[0].start + segs[0].end) * 0.5
        rx, ry, deg = segs[0].arc[:3]
        alpha = np.radians(deg)
        co, si = (np.cos(alpha), np.sin(alpha))
        vec = (segs[0].start - segs[0].end) * 0.5
        q = vec @ np.array([[co, -si], [si, co]]) / np.array([rx, ry])
        if abs(q @ q - 1.0) < 0.003:
            return Shape(key, clr, pen, (x, y, rx, ry, deg), None)
    return Shape(key, clr, pen, None, list(_as_curves(segs)), closed, hint=hint)


def _segments(d):
    ts = iter(d.split())
    if next(ts, None) != 'M':
        raise ValueError("An independent detail must start with M")

    def point():
        return np.array([float(next(ts)), float(next(ts))])
    a = start = point()
    for cmd in ts:
        if cmd == 'L':
            b = point()
            yield Segment(a, b)
        elif cmd == 'C':
            x, y, b = (point(), point(), point())
            yield Segment(a, b, (x, y))
        elif cmd == 'A':
            spec = tuple((float(next(ts)) for _ in range(5)))
            b = point()
            yield Segment(a, b, arc=spec)
        elif cmd == 'Z':
            if not np.array_equal(a, start):
                yield Segment(a, start)
            break
        else:
            raise ValueError(cmd)
        a = b


def _layers(graph, colors, bg, details, scale, plan, default):
    rings = sorted((r for r in graph.rings if r.area > 0 and r.face != bg), key=lambda r: -r.area)
    owner = {abs(j): i for i, r in enumerate(rings) for j in r.refs}

    def width(refs):
        measurements = [plan.pens.get(abs(j), default) if plan else graph.edge(j).width or default for j in refs]
        lengths = [len(graph.edge(j).points) for j in refs]
        return float(np.average(measurements, weights=lengths))
    drawn = set()
    layers = []
    for i, r in enumerate(rings):
        refs = r.refs
        own = [j for j in refs if owner[abs(j)] == i and graph.edge(j).ink]
        if all((graph.edge(j).ink for j in refs)) and own:
            pen = width(own)
            drawn.update(map(abs, own))
        else:
            pen = 0
        color = tuple(map(int, colors[r.face]))
        s = _build(graph.segments(r), i + 1, color, pen)
        layers.append(s)
    for chain in stroke_runs(graph, drawn, scale, plan.pens if plan else None):
        segs = [s for j in chain for s in graph.edge(j).oriented(j)]
        closed = np.array_equal(segs[0].start, segs[-1].end)
        layers.append(_build(segs, None, None, width(chain), closed))
    for d, pen in details:
        layers.append(_build(list(_segments(d)), None, None, pen, d.endswith('Z')))
    return layers


def _format(shapes, bg, background, size):
    h, w = size
    q = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'  <rect id="canvas-bg" width="{w}" height="{h}" fill={quoteattr(background)} />',
        '  <g id="fills">',
        f'    <rect x="0" y="0" width="{w}" height="{h}" fill="#%02X%02X%02X" />' % bg,
    ]
    inside = True
    for s in shapes:
        if not s.key and inside:
            inside = False
            q += ['  </g>', '  <g id="ink" fill="none" stroke="#000000">']
        z = s.svg()
        if s.key:
            z = z.replace('<path ', f'<path id="r{s.key}" ')
        q.append('    '+z)
    if inside:
        q += ['  </g>', '  <g id="ink">']
    q += ['  </g>', '</svg>', '']
    return '\n'.join(q)


def _try_disk(s, u, test):
    if s.hint is None or u.ell is not None or u.arcs < 2:
        return u
    disk = replace(u, curves=None, ell=s.hint, join='round')
    loss, peak, _ = test.eval(u)
    err, bad, _ = test.eval(disk)
    if err > loss+9. or bad > peak+3.:
        return u
    disk = polish(disk, test, passes=2)
    err, bad, _ = test.eval(disk)
    if err+.35*bad < loss+.35*peak+.4*max(1, u.arcs-2) and bad <= peak+.65:
        return disk
    return u


def _lens(s, u, test):
    """Try a pair of smooth cubic sides for a small, pointed closed shape.

    Find the longest chord between existing junctions. Refitting both arms
    together avoids tiny teeth where other regions once interrupted a side.
    Keep it only if it still explains the composited pixels.
    """
    if not s.key or u.ell is not None or not u.closed or not (3 <= s.arcs <= 8):
        return u
    if not any(len(c) > 2 for c in s.curves):
        return u
    knots = np.array([c[0] for c in s.curves])
    dist = norm(knots[:, None]-knots[None])
    i, j = np.unravel_index(dist.argmax(), dist.shape)
    if not 6*test.scale < dist[i, j] < 220*test.scale:
        return u
    arcs = []
    for run in (s.curves[i:j], s.curves[j:]+s.curves[:i]):
        if not run:
            return u
        points = np.vstack([sample(c) for c in run])
        fit, residual = bezier(points, np.ones(len(points)), points[0], points[-1])
        if (not np.isfinite(fit).all() or np.max(residual) > 2.4*test.scale
                or residual.mean() > .75*test.scale):
            return u
        # An unconstrained cubic can fit the same sampled boundary with a
        # tiny hook. Prefer the parameterization by accumulated chord length.
        chord = np.r_[0., np.cumsum(norm(np.diff(points, axis=0)))]
        t = chord[:, None]/max(chord[-1], .001)
        v = 1.-t
        mat = np.hstack([3*v*v*t, 3*t*t*v])
        rhs = points - v**3*points[0] - t**3*points[-1]
        fit[1:3] = np.linalg.lstsq(mat, rhs, rcond=None)[0]
        arcs.append(fit)
    trial = replace(s, curves=arcs, width=u.width, join='round')
    loss, peak, _ = test.eval(u)
    err, bad, _ = test.eval(trial)
    if err > loss+18. or bad > peak+8.:
        return u
    trial = polish(trial, test, passes=6)
    err, bad, _ = test.eval(trial)
    if err+.4*bad < loss+.4*peak+1.55*(u.arcs-2) and bad < peak+.95:
        return trial
    return u


def _primitive(s, u, test):
    if not s.key or s.ell is not None or s.arcs < 3:
        return u
    lo, hi = bbox(s)
    size = hi - lo
    if min(size) < 7 * test.scale:
        return u
    curves = s.curves
    axis = np.vstack([c[-1] - c[0] for c in curves])
    near = np.min(np.abs(axis), axis=1) < 0.55 * test.scale
    if np.sum(norm(axis)[near]) < 0.34 * sum(size):
        return u
    x, y = lo
    a, b = hi
    corners = np.array([[x, y], [a, y], [a, b], [x, b], [x, y]])
    v = replace(s, curves=[corners[k:k + 2] for k in range(4)], join='miter')
    loss, peak, area = test.eval(u)
    err, bad, change = test.eval(v)
    if err > max(40.0, loss + 60.0) or bad > max(18.0, peak + 9.0):
        return u
    # Align the primitive against the composited pixels before comparison.
    v = polish(v, test, passes=3)
    err, bad, change = test.eval(v)
    gain = u.arcs - 4
    if bad > peak + 1.5 or err + 0.3 * bad > loss + 0.3 * peak + 1.2 * gain:
        return u
    return v


def _pigment(s, u, test):
    """Keep the small colour patch visible even if its pigment is close to ink."""
    if not s.color or max(s.color) < 35 or s.width <= 0:
        return u
    c = np.array(s.color[::-1], np.float32) / 255.0
    f0 = test.start[:, :, :3].max(2) / c.max() * test.weight
    if f0.sum() > 54 * test.scale ** 2:
        return u
    # Estimate fractional surface coverage on the observed chromatic ray.
    strength = np.clip(test.target @ c / (c @ c), 0.0, 1.0)
    off = np.max(np.abs(test.target - strength[:, :, None] * c), 2)
    radius = round(1.6 * test.scale)
    near = cv2.dilate(f0, np.ones((radius * 2 + 1,) * 2, np.uint8))
    v = np.where((near > 0.015) & (off < 0.065), strength, 0.0)
    if v.sum() < 1.0:
        return s
    probe = copy(test)
    probe.target = np.repeat(v[:, :, None], 3, axis=2)
    probe.bottom = np.zeros_like(test.bottom)
    probe.top = np.zeros_like(test.top)
    probe.weight = (test.weight > 0.5).astype(np.float32)

    def pale(z):
        return replace(z, color=(255, 255, 255))
    probe.eval(pale(s), baseline=True)
    probe.small = max(1.0, v.sum() * 2)
    alt = replace(polish(pale(s), probe, passes=4), color=s.color)
    best = s
    merit = 0.0
    original = f0.sum()
    for z in (u, alt):
        score, high, _ = test.eval(z)
        if score > 5 or high > 5:
            continue
        part = probe.eval(pale(z))[0]
        active = probe.data[:, :, 0].astype(np.float32) / 255.0 * test.weight
        if active.sum() < 0.77 * original:
            continue
        mix = 0.45 * score + 0.18 * high + 3.5 * part
        if mix < merit:
            best = z
            merit = mix
    return best


def _fit(rgb, layers, bg, scale, locked, second=False):
    stash = render_base(layers, bg, dim=len(rgb))
    top = new_buffer(rgb.shape[1], rgb.shape[0])
    output = []
    for s, lower in list(zip(layers, stash))[::-1]:
        if s.key in locked:
            output.append(s)
            draw(top, s)
            continue
        test = LayerObjective(s, rgb, lower, pixels(top))
        u = s
        if not second and s.key and (s.width > 0.1) and (s.arcs >= 3):
            baseline = 0.0
            for d in (-s.width, -0.25 * scale, -0.45 * scale, 0.25 * scale):
                t = replace(s, width=max(0.0, s.width + d))
                err, peak, change = test.eval(t)
                if err + 0.3 * peak < baseline and peak < 7 * scale:
                    baseline = err + 0.3 * peak
                    u = t
        u = polish(u, test, passes=2 if second else 3)
        if not second and s.key:
            u = trim(u, test, pixels(top)[:, :, 3])
        if s.key and u.width > 0 and (u.ell is None) and (not second):
            v = replace(u, join='miter')
            err, peak, space = test.eval(u)
            err1, peak1, space1 = test.eval(v)
            if err1 + 0.32 * peak1 < err + 0.32 * peak - 0.05 and peak1 < peak + 1.0 and (space1 < space + 10):
                u = polish(v, test, passes=1)
        if not second:
            u = _primitive(s, u, test)
            u = _try_disk(s, u, test)
            u = _lens(s, u, test)
        u = _pigment(s, u, test)
        output.append(u)
        draw(top, u)
    return output[::-1]


def _layer_pack(d, layers, background):
    rgb, graph, colors, bg, scale = (d.rgb, d.graph, d.colors, d.bg, d.scale)
    shape = rgb.shape[:2]
    color = tuple(map(int, colors[bg]))
    rings = sorted((r for r in graph.rings if r.area > 0 and r.face != bg), key=lambda r: -r.area)
    locked = {i for i, r in enumerate(rings, 1) if not all((graph.edge(j).ink for j in r.refs))}
    fitted = _fit(rgb, layers, color, scale, locked)
    fitted = _fit(rgb, fitted, color, scale, locked, second=True)
    info = [untwist(s, scale) for s in fitted]
    fitted = [s for s, _, _ in info]
    trimmed = sum(n for _, n, _ in info)
    pending = sum(q for _, _, q in info)
    changes = repair(fitted, scale)
    changes += repair(fitted, scale, fine_pass=True)
    stats = dict(changes=changes, trimmed=trimmed, pending=pending, status='fitted',
                 start=sum(s.arcs for s in layers), end=sum(s.arcs for s in fitted))
    return _format(fitted, color, background, shape), stats


def _axis_family(d, layers):
    """Test repeated, axis-aligned rectangles as one *rendered* hypothesis."""
    if len(layers) < 3 or not all((s.key and s.width and s.curves for s in layers)):
        return None
    scale = d.scale
    pens = np.array([s.width for s in layers]) / scale
    if np.ptp(pens) > 0.45:
        return None
    rects = []
    for s in layers:
        edges = np.array([c[-1] - c[0] for c in s.curves])
        aligned = np.min(np.abs(edges), axis=1) < 0.7 * scale
        if norm(edges[aligned]).sum() < 0.65 * norm(edges).sum():
            return None
        (x, y), (u, v) = np.rint(bbox(s) / scale) * scale
        if min(u - x, v - y) < 5 * scale:
            return None
        p = np.array([[x, y], [u, y], [u, v], [x, v], [x, y]])
        rects.append(replace(s, curves=[p[i:i + 2] for i in range(4)], join='miter'))
    # Equally sized neighbours can have identical support but a visibly
    # different blended fringe. Compare in row order, large planes first.
    rects.sort(key=lambda s: (-np.prod(s.curves[2][0] - s.curves[0][0]), s.curves[0][0][1], s.curves[0][0][0]))
    peak = int(round(float(np.median(pens)) * 20.0))
    src = d.rgb[:, :, ::-1]
    color = tuple((int(a) for a in d.colors[d.bg]))
    frame = new_buffer(src.shape[1], src.shape[0])
    ctx = cairo.Context(frame)
    ctx.set_source_rgb(*[c / 255 for c in color])
    best = None
    merit = 1e+20
    for step in range(max(1, peak - 5), peak + 6):
        candidate = [replace(s, width=scale * step / 20.0) for s in rects]
        ctx.paint()
        for shape in candidate:
            draw(frame, shape)
        delta = cv2.absdiff(src, pixels(frame)[:, :, :3])
        # A repeat is acceptable only if all visible details agree.
        if np.count_nonzero(delta.max(2) > 24) > len(layers) * scale ** 2:
            continue
        score = cv2.norm(delta, cv2.NORM_L2SQR)
        if score < merit:
            best, merit = (candidate, score)
    return best


def propose(drawing, *, background='#FFFFFF'):
    """Scaled preview only. Reuse the prepared subdivision without mutating it."""
    d = drawing
    layers = _layers(d.graph, d.colors, d.bg, d.details, d.scale, d.calibrated, d.estimate)
    if d.polygon and d.polygon.get('dominant') and (not d.details):
        candidate = _axis_family(d, layers)
        if candidate:
            svg = _format(candidate, tuple(map(int, d.colors[d.bg])), background, d.rgb.shape[:2])
            return (svg, dict(status='rectangles', start=sum((s.arcs for s in layers)), end=4 * len(layers)))
    return _layer_pack(d, layers, background)


def scaled_export(drawing, standard, background):
    # For isolated side-by-side pairs the only internal boundary is a
    # divider, with no crossing object to explain dissimilar outlines.
    # Keep its exact reverse walk and single pen in both output modes.
    links = [e for e in drawing.graph.edges
             if e.left and e.right and drawing.bg not in (e.left, e.right)]
    if (links and all(not e.closed for e in links)
            and len({i for e in links for i in (e.left, e.right)}) == 2*len(links)):
        return standard
    return choose(drawing, standard, propose(drawing, background=background))

"""Validate the geometry and visible targets of a candidate layer stack."""
from __future__ import annotations

from dataclasses import replace
import re
from xml.etree import ElementTree as ET

import cairosvg
import cv2
import numpy as np

from planar_crossings import CrossingCheck
from planar_fit import Segment
from planar_graph import Edge, Graph
from planar_layer_fit import (Params, bbox, draw, new_buffer, norm, pixels, polys,
                              sample, unit)


def _codes(shapes, box, density):
    """Sample editable IDs at subpixel centers through all overlying strokes."""
    x, y, w, h = map(int, box)
    surface = new_buffer(w, h)
    for layer in shapes:
        code = layer.key or 0
        color = (0, code // 256, code % 256) if layer.color else None
        draw(surface, replace(layer, color=color), (x, y), density, True)
    v = pixels(surface)
    return (v[:, :, 3].copy() > 127, v[:, :, 0].astype(np.int32) + v[:, :, 1].astype(np.int32) * 256)


def _components(a, minimum=12):
    count, lab, st, cent = cv2.connectedComponentsWithStats(a.astype(np.uint8), connectivity=4)
    ids = np.flatnonzero(st[1:, 4] >= minimum) + 1
    return (ids[np.argsort(-st[ids, 4])], lab)


def _touch(a):
    ids, lab = _components(a)
    if len(ids) < 2:
        return
    d = cv2.distanceTransform((lab != ids[0]).astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmin(np.where(lab == ids[1], d, 10000000000.0)), d.shape)
    d2 = cv2.distanceTransform((lab != ids[1]).astype(np.uint8), cv2.DIST_L2, 5)
    v, u = np.unravel_index(np.argmin(np.where(lab == ids[0], d2, 10000000000.0)), d2.shape)
    if d[y, x] > 52:
        return
    # Equidistant ties may fall on opposite ends of the same contact.
    if (x - u) ** 2 + (y - v) ** 2 > 80:
        yy, xx = np.nonzero(lab == ids[0])
        j = np.argmin((xx - x) ** 2 + (yy - y) ** 2)
        u, v = (xx[j], yy[j])
    return np.array([x + u + 1.0, y + v + 1.0]) * 0.5


def _moves(s, point, own, scale):
    """Move the incident curve locally, preferring changes without degree growth."""
    if s.width > 0.68 * scale:
        for d in (0.04, 0.12, 0.22, 0.36, 0.58):
            yield (d * 1.8, replace(s, width=max(0.4 * scale, s.width - d * scale)))
    if s.ell is not None:
        z = np.array(s.ell[:2])
        n = unit(point - z) * (1 if own else -1)
        for d in (0.03, 0.08, 0.16, 0.28, 0.4):
            yield (d * 1.8, replace(s, ell=(*z + n * d * scale, *s.ell[2:])))
        return
    near = []
    for k, c in enumerate(s.curves):
        a = sample(c)
        j = int(np.argmin(norm(a - point)))
        near.append((float(norm(a[j] - point)), k, j / (len(a) - 1), a[j]))
    dist, k, t, p = min(near, key=lambda q: q[0])
    if dist > 4.5 * scale:
        return
    curves = s.curves
    params = Params(s)
    n = (len(params.initial) - int(s.width > 0)) // 2
    start = sum((len(c) - 1 for c in curves[:k]))
    end = (start + len(curves[k]) - 1) % n
    a = unit(point - p)
    if own:
        a = -a
    # Nearest normal can point either way on a thin folded contour.
    for delta in (0.03, 0.08, 0.16, 0.27, 0.43, 0.65, 0.9):
        for sign in (1.0, -1.0):
            q = params.initial.copy()
            pts = q[:2 * n].reshape(n, 2)
            indices = list(range(start, start + len(curves[k]) - 1)) + [end]
            for j in indices:
                pts[j] += a * delta * sign * scale
            yield (delta, params.shape(q))


def _folds(s, scale):
    """Inspect one colour path at export precision, never cross between layers."""
    if not s.key or s.ell is not None:
        return []
    segs = []
    for c in s.curves:
        a = np.round(c, 3)
        segs.append(Segment(a[0], a[-1], tuple(a[1:-1])))
    graph = Graph([Edge(1, 2, None, False, True, 1., segs)], [], {})
    return CrossingCheck(graph, scale, fine=True).pairs(with_parameters=True)


def _before(c, t, end):
    if len(c) == 2:
        return np.array([c[0], end])
    a, b, h, _ = c
    w = 1.-t
    return np.array([a, w*a+t*b, w*w*a+2*w*t*b+t*t*h, end])


def _cut_loop(s, issue):
    """At a self intersection, keep the larger closed lobe in traversal order."""
    _, i, _, j, p, t, u = issue
    curves = s.curves
    if i == j and t < u:
        t, u = u, t

    def loop(i, j, t, u):
        n = j-i if j>i else len(curves)-i+j
        middle = (curves*2)[i+1:i+n]
        first = _before(curves[i][::-1], 1.-t, p)[::-1]
        last = _before(curves[j], u, p)
        return [first, *middle, last]

    def area(arc):
        return abs(cv2.contourArea(np.float32(np.vstack([polys(c) for c in arc]))))

    chain = loop(i, j, t, u)
    if i != j:
        other = loop(j, i, u, t)
        if area(other) > area(chain):
            chain = other
    return replace(s, curves=chain)


def untwist(s, scale):
    issues = _folds(s, scale)
    n = 0
    while issues and n < 12:
        s = _cut_loop(s, issues[0])
        n += 1
        issues = _folds(s, scale)
    return s, n, len(issues)


def repair(layers, scale, *, fine_pass=False):
    """Guard the topology of the painter's actual coverage, including tiny bridges."""
    density = 2.0 / scale

    def extent(s):
        ll, hi = bbox(s)
        return (np.maximum(0, np.floor(ll * density - 9).astype(int)), np.minimum(1024, np.ceil(hi * density + 9).astype(int)))
    bounds = [extent(s) for s in layers]
    changes = []
    for i in reversed(range(len(layers))):
        s = layers[i]
        if not s.key:
            continue
        lo, hi = bounds[i]
        box = (*lo, *hi - lo)
        own, idx = _codes([s], box, density)
        cover = np.zeros_like(idx, np.int16)
        front = []
        for j in range(i + 1, len(layers)):
            p, q = bounds[j]
            if (p >= hi).any() or (lo >= q).any():
                continue
            group, _ = _codes([layers[j]], box, density)
            cover += group
            front.append(j)
        visible = (idx == s.key) & (cover == 0)
        mid = _touch(visible)
        if mid is None:
            continue

        # Resolve a remaining bottleneck at higher density in a small crop.
        if fine_pass:
            zoom = 4
            pos = mid + lo
            start = np.maximum(lo, np.floor(pos - 44).astype(int))
            stop = np.minimum(hi, np.ceil(pos + 44).astype(int))
            local_box = tuple(int(c*zoom) for c in (*start, *stop-start))
            hi_density = density*zoom
            _, idx = _codes([s], local_box, hi_density)
            cover = np.zeros_like(idx, np.int16)
            for j in front:
                group, _ = _codes([layers[j]], local_box, hi_density)
                cover += group
            visible = (idx == s.key) & (cover == 0)
            fine = _touch(visible)
            if fine is None:
                continue
            pos = fine/zoom + start
        else:
            zoom, local_box, hi_density, fine, pos = 1, box, density, mid, mid+lo
        point = pos / density
        witness = visible.sum()
        best = None
        merit = 1000000.0
        for j in [i, *front]:
            p, q = bounds[j]
            if (p > pos).any() or (q < pos).any():
                continue
            old = layers[j]
            contact, _ = _codes([old], local_box, hi_density)
            y, x = map(int, fine[::-1])
            r = 15 if fine_pass else 5
            local = contact[max(0, y-r):y+r+1, max(0, x-r):x+r+1]
            if j > i and (not local.any()):
                continue
            for cost, u in _moves(old, point, i == j, scale):
                if cost > merit:
                    continue
                alpha, here = _codes([u], local_box, hi_density)
                if i == j:
                    probe = (here == s.key) & (cover == 0)
                else:
                    probe = (idx == s.key) & (cover - contact + alpha == 0)
                if probe.sum() < witness * 0.985:
                    continue
                n, _ = _components(probe, 12*zoom)
                if len(n) != 1:
                    continue
                err = cost + (.002*np.count_nonzero(alpha ^ contact)+.003*np.count_nonzero(probe ^ visible))/zoom**2
                if err < merit:
                    merit = err
                    best = (j, u)
        if best and merit < 1.4 and not _folds(best[1], scale):
            j, u = best
            layers[j] = u
            bounds[j] = extent(u)
            changes.append([i + 1, j + 1, round(float(merit), 3)])
    return changes


def _raster(svg, size, ids=False):
    """Optional publication guard on the actual XML. No file or reference data."""
    if ids:
        root = ET.fromstring(svg)
        seen = set()
        for el in root.iter():
            el.set('shape-rendering', 'crispEdges')
            code = el.get('data-region-idx')
            if code:
                i = int(code)
                if not 0 < i < 65536 or i in seen:
                    raise ValueError('Invalid editable region id')
                seen.add(i)
                el.set('fill', f'#{i:06x}')
            elif el.tag.endswith('rect'):
                el.set('fill', '#000')
            if el.get('stroke', 'none') != 'none':
                el.set('stroke', '#000')
        data = ET.tostring(root)
    else:
        data = svg.encode()
    raw = cairosvg.svg2png(bytestring=data, output_width=size, output_height=size)
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if ids:
        return (bgr[:, :, 0].astype(np.int32) + 256 * bgr[:, :, 1].astype(np.int32), seen)
    return bgr[:, :, ::-1].copy()


def _properties(svg):
    """Stored commands of this serializer's explicit paths, including closing lines."""
    size = 0
    n_inks = 0
    for el in ET.fromstring(svg).iter():
        d = el.get('d')
        if not d:
            continue
        chunks = re.findall('[MLCAZ]|-?\\d+(?:\\.\\d+)?', d)
        size += sum((cmd in ('C', 'L', 'A') for cmd in chunks))
        if chunks[-1] == 'Z' and list(map(float, chunks[1:3])) != list(map(float, chunks[-3:-1])):
            size += 1
        if el.get('stroke', 'none') != 'none':
            n_inks += 1
    return (size, n_inks)


def _match_ids(source, fitted):
    """Protect tiny patches and shared interfaces, including like-colour neighbours."""
    a, old = _raster(source, 1024, ids=True)
    b, new = _raster(fitted, 1024, ids=True)
    if old != new:
        return 'region set'
    k = max(old, default=0) + 1
    expected = np.bincount(a.ravel(), minlength=k)
    actual = np.bincount(b.ravel(), minlength=k)
    same = np.bincount(a[a == b], minlength=k)
    mixed = (a != 0) & (b != 0) & (a != b)
    conflict = np.bincount(b[mixed], minlength=k)
    for i in old:
        if actual[i] == 0 or actual[i] < 0.36 * expected[i]:
            return f'coverage {i}'
        if same[i] < 0.55 * min(actual[i], expected[i]):
            return f'drift {i}'
        if conflict[i] > max(12, 0.025 * actual[i]):
            return f'contact {i}'

    # Compare connected components on their own support boxes.
    def counts(im):
        result = {}
        # Scan endpoints alone suffice to bound every horizontal run.
        change = np.ones_like(im, dtype=bool)
        change[:, 1:-1] = (im[:, 1:-1] != im[:, :-2]) | (im[:, 1:-1] != im[:, 2:])
        y, x = np.where(change & (im > 0))
        values = im[y, x]
        x0, y0 = (np.full(k, 1024, int), np.full(k, 1024, int))
        x1, y1 = (np.zeros(k, int), np.zeros(k, int))
        np.minimum.at(x0, values, x)
        np.minimum.at(y0, values, y)
        np.maximum.at(x1, values, x)
        np.maximum.at(y1, values, y)
        for i in old:
            if x1[i] >= x0[i]:
                tile = im[y0[i]:y1[i] + 1, x0[i]:x1[i] + 1] == i
                result[i] = len(_components(tile, 16)[0])
        return result
    pieces = counts(b)
    if max(pieces.values(), default=0) > 1:
        before = counts(a)
        for i, n in pieces.items():
            if n > max(1, before.get(i, 0)):
                return f'fragment {i}'
    return ''


def choose(drawing, standard, trial):
    """Keep a layer pack only if its source reconstruction and coverage are sound."""
    base, info = standard
    svg, stats = trial
    before, _ = _properties(base)
    after, strokes = _properties(svg)
    rgb = drawing.rgb

    def err(xml):
        diff = cv2.absdiff(rgb, _raster(xml, len(rgb)))
        return (float(diff.mean()), int(np.count_nonzero(diff.max(2) > 88)))
    m0, b0 = err(base)
    m1, b1 = err(svg)
    reason = ''
    if stats.get('pending'):
        reason = 'fold'
    elif after > 1.12 * before or (after > before and m1 > 0.9 * m0):
        reason = 'more geometry'
    elif m1 > m0 + 0.025 or b1 > 1.12 * b0 + 8 * drawing.scale ** 2:
        reason = 'ink or colour'
    else:
        reason = _match_ids(base, svg)
    report = dict(stats, fallback=reason, stored_before=before, stored_after=after,
                  native_mae=[round(m0, 5), round(m1, 5)], bad_pixels=[b0, b1])
    if reason:
        return (base, dict(info, layered=report))
    return svg, dict(info, n_inks=strokes, svg_bytes=len(svg.encode()), layered=report,
                     planar=dict(info['planar'], reused_loops=0),
                     ink_stats=dict(info['ink_stats'], num_paths=strokes))

"""Topology checks on the analytic edges, independent of visible stroke width.

A small lens formed by two crossing cubics is often entirely covered by
ink. Its interior can still belong to three paths in an even-odd hit test.
Check the centerlines before painting, including during raster refinement.
"""
from __future__ import annotations

import numpy as np

from planar_compact import _sample, arc_frame
from planar_fit import norm


def _cross(a, b):
    return a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]


def _point_derivative(s, t):
    a, b = s.start, s.end
    if s.arc:
        frame = arc_frame(s)
        if frame is not None:
            center, radii, rotation, start, angle = frame
            v = start+t*angle
            x, y = np.cos(v), np.sin(v)
            return (center+(radii*[x, y])@rotation,
                    angle*(radii*[-y, x])@rotation)
    if not s.controls:
        return (1.-t)*a+t*b, b-a
    c, d = s.controls
    w = 1.-t
    first = w*w*a+2*w*t*c+t*t*d
    last = w*w*c+2*w*t*d+t*t*b
    return w*first+t*last, 3.*(last-first)


def _refine(s, r, point, t, u):
    """Polish the pair of chord parameters before cutting either curve."""
    def det(a, b):
        return a[0]*b[1]-a[1]*b[0]

    common = None
    if min(t, 1.-t) < .1 and min(u, 1.-u) < .1:
        start = s.start if t < .5 else s.end
        if np.array_equal(start, r.start if u < .5 else r.end):
            common = 0. if t < .5 else 1.
    for _ in range(9):
        v, dv = _point_derivative(s, t)
        w, dw = _point_derivative(r, u)
        # Divide the residual by the known root at a shared vertex.
        # Otherwise Newton steps on an almost tangent pair can converge
        # back to the vertex and silently keep the adjacent small loop.
        if common is not None and abs(t-common) > 1e-12:
            dv = dv-(v-w)/(t-common)
        den = det(dv, dw)
        if abs(den) < 1e-12:
            break
        dt, du = det(w-v, dw)/den, det(w-v, dv)/den
        if max(abs(dt), abs(du)) > .06:
            break
        point = .5*(v+w)
        t, u = min(max(t+dt, 0.), 1.), min(max(u+du, 0.), 1.)
        if max(abs(dt), abs(du)) < 1e-10:
            break
    return point, t, u


class CrossingCheck:
    """Reuse tessellation parameters while vertices and handles are moving.

    Chords are for inspection only. Sample cubics more densely at their
    endpoints, where branches initially leave the same vertex. Elliptic
    arcs are fixed during calibration.
    """
    def __init__(self, graph, scale, *, fine=False):
        self.segments = []
        self.fine = fine
        self.knots = []
        positions, moving, controls, coefficients = [], [], [], []
        offset = 0
        for k, e in enumerate(graph.edges, 1):
            if not (e.left and e.right):
                continue
            for j, s in enumerate(e.segments):
                self.segments.append((k, j, s))
                if s.arc:
                    q = _sample(s, (4. if fine else 1.5)/scale)
                    t = np.linspace(0., 1., len(q))
                    if fine:
                        eps = 1.e-5
                        a, _ = _point_derivative(s, eps)
                        b, _ = _point_derivative(s, 1.-eps)
                        q = np.vstack([q[0], a, q[1:-1], b, q[-1]])
                        t = np.concatenate(([0., eps], t[1:-1], [1.-eps, 1.]))
                    self.knots.append(t)
                else:
                    a, b = s.start, s.end
                    if s.controls:
                        c, d = s.controls
                        length = norm(c-a)+norm(d-c)+norm(b-d)
                        n = int(np.clip(np.ceil(length/scale*(3. if fine else .55)), 10, 768))
                        t = .5-.5*np.cos(np.linspace(0., np.pi, n+1))
                        if fine:
                            # The first chord at a tangential T can already
                            # be on the wrong side of the other branch.
                            eps = min(1e-5, .25*t[1])
                            t = np.concatenate(([0., eps], t[1:-1], [1.-eps, 1.]))
                        u = 1.-t
                        basis = np.column_stack([u**3, 3*u*u*t, 3*u*t*t, t**3])
                        controls.append((a, c, d, b))
                    else:
                        n = int(np.clip(np.ceil(norm(a-b)/(5.*scale)), 1, 512))
                        t = np.linspace(0., 1., n+1)
                        basis = np.column_stack([1.-t, np.zeros_like(t), np.zeros_like(t), t])
                        controls.append((a, a, b, b))
                    self.knots.append(t)
                    moving.append(np.arange(offset, offset+len(t)))
                    coefficients.append(basis)
                    q = np.zeros((len(t), 2))
                positions.append(q)
                offset += len(q)
        if not positions:
            return
        lengths = np.array([len(q) for q in positions])
        self.points = np.vstack(positions)
        self.ids = np.repeat(np.arange(len(positions)), lengths-1)
        self.indices = np.arange(len(self.ids)) + self.ids
        self.controls = controls
        if moving:
            self.moving = np.concatenate(moving)
            self.weights = np.vstack(coefficients)
            self.which = np.repeat(np.arange(len(controls)), [len(b) for b in coefficients])
        self.epsilon = .0001*scale

    def _parameter(self, chord, fraction):
        """Interpolate a crossing estimate on the same grid as the sweep."""
        start = np.searchsorted(self.ids, self.ids[chord])
        knots = self.knots[self.ids[chord]]
        u = knots[chord-start:chord-start+2]
        return float(u[0]+fraction*(u[1]-u[0]))

    def pairs(self, *, with_parameters=False):
        """Sweep x intervals, then reject non-overlapping y ranges."""
        if not self.segments:
            return []
        if self.controls:
            control = np.array(self.controls)[self.which]
            self.points[self.moving] = np.einsum("ni,nij->nj", self.weights, control)
        p = self.points
        a, b = p[self.indices], p[self.indices+1]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        order = lo[:, 0].argsort()
        stop = np.searchsorted(lo[order, 0], hi[order, 0], side="right")
        counts = stop-np.arange(len(stop))-1
        x = np.repeat(np.arange(len(stop)), counts)
        y = x+np.arange(len(x))+1-np.repeat(np.cumsum(counts)-counts, counts)
        x, y = order[x], order[y]
        good = (((self.ids[x] != self.ids[y]) | (np.abs(y-x) > 1))
                & (lo[x, 1] <= hi[y, 1]) & (lo[y, 1] <= hi[x, 1]))
        x, y = x[good], y[good]
        u, v, w = b[x]-a[x], b[y]-a[y], a[y]-a[x]
        det = _cross(u, v)
        hit = abs(det) > 1e-10
        t = _cross(w, v)/np.where(hit, det, 1.)
        q = _cross(w, u)/np.where(hit, det, 1.)
        hit &= (t >= -1e-8) & (t <= 1+1e-8) & (q >= -1e-8) & (q <= 1+1e-8)
        out = {}
        endpoint = 1.e-8 if self.fine or with_parameters else self.epsilon
        for i in np.flatnonzero(hit):
            first, second = self.ids[x[i]], self.ids[y[i]]
            (k, j, s), (l, h, r) = self.segments[first], self.segments[second]
            point = a[x[i]]+t[i]*u[i]
            if (min(norm(point-s.start), norm(point-s.end)) < endpoint and
                    min(norm(point-r.start), norm(point-r.end)) < endpoint):
                continue
            if self.fine or with_parameters:
                point, first_t, second_t = _refine(
                    s, r, point, self._parameter(x[i], t[i]), self._parameter(y[i], q[i]))
                if (min(norm(point-s.start), norm(point-s.end)) < self.epsilon and
                        min(norm(point-r.start), norm(point-r.end)) < self.epsilon):
                    continue
            entry = (k, j, l, h, point)
            if with_parameters:
                entry += (first_t, second_t)
            out[min(first, second), max(first, second)] = entry
        return list(out.values())


def _trim(segment, point, scale):
    """Keep the part beyond a spurious lens, using de Casteljau subdivision."""
    if not segment.controls:
        return
    a, b = segment.start, segment.end
    c, d = segment.controls
    q = _sample(segment, 3/scale)
    t = np.argmin(norm(q-point))/(len(q)-1)
    for _ in range(5):
        u = 1.-t
        x = u**3*a+3*t*u*u*c+3*t*t*u*d+t**3*b
        v = 3*((c-a)*u*u+(d-c)*2*t*u+(b-d)*t*t)
        t = float(np.clip(t+(point-x)@v/max(1e-10, v@v), 0., 1.))
    u = 1.-t
    c[:] = u*u*c+2*t*u*d+t*t*b
    d[:] = u*d+t*b


def _move_node(graph, s, r, point, scale):
    """Never move just one of the signed sides incident to a vertex."""
    origin = s.start.copy()
    rays = []
    for edge in graph.edges:
        for seg in edge.segments:
            if norm(seg.start-origin) < 1e-5:
                rays.append(seg)
            if norm(seg.end-origin) < 1e-5:
                rays.append(seg.reverse())
    if any(norm(z.end-origin) > 1e-6 and
           norm(z.end-point) < max(.55*scale, .26*norm(z.end-origin)) for z in rays):
        return False
    if any(z.arc for z in rays) and not (s.arc or r.arc):
        return False
    _trim(s, point, scale)
    _trim(r, point, scale)
    for z in rays:
        z.start[:] = point
    return True


def _redirect(s, point, scale, level):
    """Use the direction beyond a fold if the common anchor cannot move."""
    if not s.controls:
        return
    v = s.start
    step = s.controls[0]-v
    q = _sample(s, 2.5/scale)
    i = np.argmin(norm(q-point))
    n = len(q)-1
    k = i+max(int(n*(.075*level+.08)), 1)
    reach = max(norm(point-v)*(1.23+.2*level), scale*(1.+.5*level))
    beyond = np.flatnonzero((norm(q-v) > reach) & (np.arange(n+1) >= k))
    t = (beyond[0] if len(beyond) else min(k, n))/n
    u = 1.-t
    c, d = s.controls
    tangent = u*u*step+2*u*t*(d-c)+t*t*(s.end-d)
    secant = (q[round(n*t)]-v)/max(3*t, .01)
    fraction = max(.10, min(1., .5*level))
    direction = secant*fraction+tangent*(1.-fraction)
    radius = min(.35*norm(step)+.65*norm(direction), norm(s.end-v)*.61)
    c[:] = v+direction*(radius/max(1e-9, norm(direction)))


def _retract_knot(edge, j, point, scale):
    """Retreat to observed support when two unrelated sharp tips overlap."""
    s = edge.segments[j]
    knot = j if norm(s.start-point) < norm(s.end-point) else j+1
    if 0 < knot < len(edge.segments):
        a, b = edge.segments[knot-1:knot+1]
        if a.arc or b.arc:
            return
        p = edge.points[np.argmin(norm(edge.points-point))]
        if norm(p-a.end) < 12*scale:
            new = .6*a.end+.4*p
            a.end[:] = new
            b.start[:] = new


def untangle(graph, scale):
    """Fix folds before moving vertices, and verify after the final update."""
    check = CrossingCheck(graph, scale, fine=True)
    issues = check.pairs()
    for step in range(6):
        if not issues:
            break
        for k, j, l, h, point in issues:
            s, r = graph.edge(k).segments[j], graph.edge(l).segments[h]
            if s is r:
                # A self-crossing cubic has no simple orientation. Pull
                # both handles toward the chord until the loop is gone.
                for ctrl, t in zip(s.controls, (.30, .70)):
                    ctrl[:] = .35*ctrl+.65*((1.-t)*s.start+t*s.end)
                continue
            rays = [(a, b) for a in (s, s.reverse()) for b in (r, r.reverse())
                    if norm(a.start-b.start) < 1e-5]
            if not rays:
                _retract_knot(graph.edge(k), j, point, scale)
                _retract_knot(graph.edge(l), h, point, scale)
                continue
            a, b = min(rays, key=lambda pair: norm(point-pair[0].start))
            if step == 0 and _move_node(graph, a, b, point, scale):
                continue
            _redirect(a, point, scale, step)
            _redirect(b, point, scale, step)
        # Arcs can be trimmed when we place a junction at the true crossing.
        issues = CrossingCheck(graph, scale, fine=True).pairs()
    return issues

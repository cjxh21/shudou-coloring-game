"""Opt-in fine topology check for roundtrip experiments.

Call install(planar_crossings) before importing the graph consumers. Coarse
checks and pairs containing SVG arcs retain the original chord sweep.
"""
from __future__ import annotations

import math

import numpy as np


def _cross(a, b):
    return a.real * b.imag - a.imag * b.real


def _point(p, t):
    if len(p) == 2:
        return p[0] + (p[1] - p[0]) * t
    a, b, c, d = p
    u = 1 - t
    return u**3 * a + 3*u*t*(u*b + t*c) + t**3 * d


def _self(p):
    # Divide P(t) - P(u) by (t-u). The vector equation is linear in
    # h = t² + tu + u² and s = t + u. A repeated root is a cusp, not a loop.
    a, b, c, d = p
    x, y, z = d - a + 3*(b-c), 3*(a-2*b+c), 3*(b-a)
    det = _cross(x, y)
    if not det:
        return
    h, s = _cross(y, z)/det, _cross(z, x)/det
    delta = 4*h - 3*s*s
    if delta > 1e-14:
        dt = math.sqrt(delta)
        t, u = (s-dt)*.5, (s+dt)*.5
        if t >= 0 and u <= 1:
            return t, u


def _bounds(p):
    x, y = zip(*((z.real, z.imag) for z in p))
    return min(x), min(y), max(x), max(y)


def _split(p):
    a, b, c, d = p
    x, y, z = (a+b)*.5, (b+c)*.5, (c+d)*.5
    m, n = (x+y)*.5, (y+z)*.5
    k = (m+n)*.5
    return (a, x, m, k), (k, n, z, d)


def _error(p):
    # The difference from the linear interpolant is itself a Bezier curve.
    if len(p) == 2:
        return 0.
    a, b, c, d = p
    return max(abs(b-a-(d-a)/3), abs(c-d+(d-a)/3))


def _separated(p, q, tol):
    # Project both hulls onto a normal to the chord. Particularly useful
    # for nearly parallel curves whose axis-aligned boxes heavily overlap.
    v = p[-1] - p[0]
    lo = hi = 0.
    for z in p[1:-1]:
        h = _cross(v, z-p[0])
        lo, hi = min(lo, h), max(hi, h)
    pad = tol * abs(v)
    values = [_cross(v, z-p[0]) for z in q]
    return min(values) > hi + pad or max(values) < lo - pad


def _simple_join(p, q):
    # Opposite open half planes through a common anchor prove that it is the
    # only possible contact. All internal Bernstein coefficients are positive.
    for a in (p[0], p[-1]):
        if a != q[0] and a != q[-1]:
            continue
        x = p[-1] if a == p[0] else p[0]
        y = q[-1] if a == q[0] else q[0]
        if x == a or y == a:
            continue
        normal = ((x-a)/abs(x-a) - (y-a)/abs(y-a)).conjugate()
        if (normal and all(((z-a)*normal).real > 0 for z in p if z != a)
                and all(((z-a)*normal).real < 0 for z in q if z != a)):
            return True
    return False


def _chords(a, b, c, d, tol):
    v, w, r = b-a, d-c, c-a
    det = _cross(v, w)
    if det:
        t, u = _cross(r, w)/det, _cross(r, v)/det
        if 0 <= t <= 1 and 0 <= u <= 1:
            return t, u
    # A tangent can straddle subdivision points without crossing a chord.
    # The closest points of two disjoint line segments include an endpoint.
    for initial, step, offset, swap in ((v, w, -r, False), (w, v, r, True)):
        if not step:
            continue
        for t in (0., 1.):
            z = (offset + t*initial) / step
            u = min(1., max(0., z.real))
            if abs(z-u)*abs(step) <= tol:
                return (u, t) if swap else (t, u)


def _intersect(p, q, tol, endpoint):
    if _simple_join(p, q) or p == q or p == q[::-1]:
        return
    if len(p) == len(q) == 2 and not _cross(p[1]-p[0], q[1]-q[0]):
        return  # Collinear strokes have no isolated intersection.
    stack = [(p, 0., 1., q, 0., 1.)]
    budget = 16384
    while stack:
        budget -= 1
        if not budget:  # Nearly coincident spans: defer to the chord sweep.
            raise ArithmeticError("subdivision budget exhausted")
        a, t0, t1, b, u0, u1 = stack.pop()
        x, y, X, Y = _bounds(a)
        l, m, L, M = _bounds(b)
        if X+tol < l or L+tol < x or Y+tol < m or M+tol < y:
            continue
        if _separated(a, b, tol) or _separated(b, a, tol):
            continue
        e, f = _error(a), _error(b)
        if max(e, f) <= tol:
            hit = _chords(a[0], a[-1], b[0], b[-1], 3*tol)
            if hit is not None:
                t, u = hit
                t, u = t0 + (t1-t0)*t, u0 + (u1-u0)*u
                z = _point(p, t)
                if (min(abs(z-p[0]), abs(z-p[-1])) < endpoint and
                        min(abs(z-q[0]), abs(z-q[-1])) < endpoint):
                    continue
                return t, u
        elif e >= f:
            a1, a2 = _split(a)
            mid = .5*(t0+t1)
            stack.extend(((a2, mid, t1, b, u0, u1), (a1, t0, mid, b, u0, u1)))
        else:
            b1, b2 = _split(b)
            mid = .5*(u0+u1)
            stack.extend(((a, t0, t1, b2, mid, u1), (a, t0, t1, b1, u0, mid)))


def install(crossings_module):
    base = crossings_module.CrossingCheck
    if getattr(base, "_trial_clip", False):
        return base

    class SubdivisionCheck(base):
        _trial_clip = True

        def __init__(self, graph, scale, *, fine=False):
            if not fine:
                super().__init__(graph, scale, fine=False)
                return
            self.fine, self.graph, self.scale = True, graph, scale
            self.epsilon = 1e-4*scale
            self.segments = [(i, j, s) for i, edge in enumerate(graph.edges, 1)
                             if edge.left and edge.right
                             for j, s in enumerate(edge.segments)]

        def pairs(self, *, with_parameters=False):
            if not self.fine:
                return super().pairs(with_parameters=with_parameters)
            arcs = {(i, j) for i, j, s in self.segments if s.arc}
            fallback = None
            out = []
            if arcs:
                fallback = base(self.graph, self.scale, fine=True).pairs(
                    with_parameters=with_parameters)
                out.extend(r for r in fallback if r[:2] in arcs or r[2:4] in arcs)
            curves = {k: tuple(complex(*z) for z in (s.start, *s.controls, s.end))
                      for k, (_, _, s) in enumerate(self.segments) if not s.arc}
            tol = 1e-11*self.scale

            def record(i, j, hit):
                if hit is None:
                    return
                t, u = hit
                p, q = curves[i], curves[j]
                a, b = _point(p, t), _point(q, u)
                if abs(a-b) > 8*tol:
                    return
                z = (a+b)*.5
                if (min(abs(z-p[0]), abs(z-p[-1])) < self.epsilon and
                        min(abs(z-q[0]), abs(z-q[-1])) < self.epsilon):
                    return
                row = (*self.segments[i][:2], *self.segments[j][:2],
                       np.array([z.real, z.imag]))
                out.append((*row, t, u) if with_parameters else row)

            active = []
            for (x, y, X, Y), i in sorted((_bounds(p), i) for i, p in curves.items()):
                p = curves[i]
                if len(p) == 4:
                    record(i, i, _self(p))
                active = [row for row in active if row[0]+tol >= x]
                for _, lo, hi, j in active:
                    if hi+tol < y or Y+tol < lo:
                        continue
                    try:
                        record(i, j, _intersect(p, curves[j], tol, self.epsilon))
                    except ArithmeticError:
                        if fallback is None:
                            fallback = base(self.graph, self.scale, fine=True).pairs(
                                with_parameters=with_parameters)
                        keys = {self.segments[i][:2], self.segments[j][:2]}
                        out.extend(r for r in fallback if {r[:2], r[2:4]} == keys)
                active.append((X, y, Y, i))
            return out

    crossings_module.CrossingCheck = SubdivisionCheck
    return SubdivisionCheck

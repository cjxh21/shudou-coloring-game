"""Fit oriented, reversible SVG primitives to a sampled planar edge."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


def fmt(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".") if abs(value) >= 0.0005 else "0"


def xy(pt) -> str:
    return f"{fmt(pt[0])} {fmt(pt[1])}"


@dataclass
class Segment:
    start: np.ndarray
    end: np.ndarray
    controls: tuple = ()
    arc: tuple = ()

    def reverse(self) -> Segment:
        arc = (*self.arc[:-1], 1 - self.arc[-1]) if self.arc else ()
        return Segment(self.end, self.start, self.controls[::-1], arc)

    def command(self) -> str:
        if self.arc:
            return "A " + " ".join(map(fmt, self.arc)) + " " + xy(self.end)
        if self.controls:
            return f"C {xy(self.controls[0])} {xy(self.controls[1])} {xy(self.end)}"
        return f"L {xy(self.end)}"


def _arc_center(s):
    """Center of a circular SVG A command in endpoint notation."""
    radius, _, _, big, sweep = s.arc
    d = s.end - s.start
    h = np.sqrt(max(radius**2 - (d @ d)*.25, 0.))
    side = unit(d)[::-1]*[-1, 1]
    return (s.start + s.end)*.5 + side*h*(1 if big != sweep else -1)


def join_pair(a, b):
    """Combine exact subdivisions with no change to the underlying graph."""
    if norm(a.end-b.start) > 1e-6:
        return None
    if not a.arc and not b.arc and not a.controls and not b.controls:
        if norm(unit(a.end-a.start) - unit(b.end-b.start)) < 1e-7:
            return Segment(a.start, b.end)
    elif a.controls and b.controls:
        # Invert de Casteljau subdivision only for exact children. A common
        # tangent alone does not imply a common cubic polynomial.
        u, v = a.end-a.controls[1], b.controls[0]-b.start
        l1, l2 = norm(u), norm(v)
        if min(l1, l2) < 1e-7:
            return None
        t = l1/(l1+l2)
        if norm((1.-t)*u-t*v) > 1e-7:
            return None
        x = a.start+(a.controls[0]-a.start)/t
        y = b.end+(b.controls[1]-b.end)/(1.-t)
        q = (1.-t)*x+t*y
        if (norm((1.-t)*a.controls[0]+t*q-a.controls[1]) < 1e-6
                and norm((1.-t)*q+t*b.controls[1]-b.controls[0]) < 1e-6):
            return Segment(a.start, b.end, (x, y))
    elif (a.arc and b.arc and a.arc[0] == a.arc[1] and a.arc[:3] == b.arc[:3]
          and a.arc[-1] == b.arc[-1] and norm(a.start-b.end) > 1e-5):
        center = _arc_center(a)
        if norm(center - _arc_center(b)) < 1e-5:
            u, m, v = a.start-center, a.end-center, b.end-center
            turn = 1 if a.arc[-1] else -1

            def angle(x, y):
                return np.arctan2(turn*(x[0]*y[1]-x[1]*y[0]), x @ y) % (2*np.pi)

            total = angle(u, m) + angle(m, v)
            if total < 2*np.pi-1e-5:
                arc = (*a.arc[:3], int(total > np.pi), a.arc[-1])
                return Segment(a.start, b.end, arc=arc)
    return None


def coalesce(parts, closed):
    if len(parts) < 2:
        return parts
    result = []
    for part in parts:
        combined = join_pair(result[-1], part) if result else None
        if combined:
            result[-1] = combined
        else:
            result.append(part)
    if closed and len(result) >= 3:
        combined = join_pair(result[-1], result[0])
        if combined:
            result[0] = combined
            result.pop()
    return result


def path_d(parts: list[Segment], closed: bool) -> str:
    parts = coalesce(parts, closed)
    # Rotate a loop to let the SVG close command draw its last straight edge.
    if closed:
        for i, seg in enumerate(parts):
            if not seg.arc and not seg.controls:
                parts = parts[i + 1:] + parts[:i] + [seg]
                break
    start = parts[0].start
    if closed and not parts[-1].arc and not parts[-1].controls:
        parts = parts[:-1]
    return " ".join([f"M {xy(start)}", *(s.command() for s in parts)] + (["Z"] if closed else []))


def norm(v):
    return np.hypot(v[..., 0], v[..., 1])


def unit(v):
    return v / np.maximum(norm(v)[..., None], 1e-9)


def smooth(p, sigma, closed=False):
    if len(p) <= 3:
        return p.copy()
    pad = int(math.ceil(3 * sigma))
    ext = np.pad(p, ((pad, pad), (0, 0)), mode="wrap" if closed else "edge")
    return cv2.GaussianBlur(ext, (1, 2 * pad + 1), sigma)[pad:-pad]


def _bezier(p, tol, left=None, right=None):
    """Orthogonal least squares with monotone parameters and optional G1 joins.

    First solve in chord-length coordinates. Then project along the tangent
    and solve for the handle corrections in the normal direction. Keeping
    only normal residuals avoids bias towards constant-speed Beziers.
    """
    length = np.r_[0., np.cumsum(norm(np.diff(p, axis=0)))]
    t = length / max(length[-1], 1e-9)
    a, b = p[0], p[-1]
    origin = np.array([a, b])
    columns = []
    for i, tangent in enumerate([left, right]):
        for v in (np.eye(2) if tangent is None else [unit(tangent)]):
            col = np.zeros((2, 2))
            col[i] = v
            columns.append(col)
    basis = np.array(columns).reshape(-1, 4).T
    lo = np.zeros(len(t))
    hi = np.ones(len(t))
    handles = origin.copy()
    best = (math.inf, None, None)
    for step in range(14):
        u = 1 - t
        w = np.stack((3*u*u*t, 3*t*t*u), axis=1)
        residual = p - (u[:, None]**3 * a + t[:, None]**3 * b + w @ handles)
        if step == 0:
            mat = np.kron(w, np.eye(2)) @ basis
            delta = np.linalg.lstsq(mat, residual.ravel(), rcond=None)[0]
        else:
            derivative = ((u*u)[:, None] * (handles[0]-a)
                          + (2*t*u)[:, None] * (handles[1]-handles[0])
                          + (t*t)[:, None] * (b-handles[1])) * 3
            tangent = unit(derivative)
            normal = tangent[:, ::-1] * [-1, 1]
            dist = norm(residual)
            cost = float(np.mean(dist**2))
            # A one-sided residual alone accepts loops hidden between two
            # parameter samples. Bound each Bezier interval by its control
            # polygon after subdivision, including endpoint backtracking.
            dt = np.diff(t)[:, None] / 3
            curve = p-residual
            d1 = derivative[:-1]*dt
            d2 = derivative[1:]*dt
            bound = norm(d1) + norm(np.diff(curve, axis=0)-d1-d2) + norm(d2)
            if cost < best[0] and np.all(bound <= np.diff(length) + 2*tol):
                best = (cost, Segment(a, b, tuple(handles)), dist)
            if (best[1] and dist.max() < tol * .28) or step == 13:
                break
            # Solve the reduced Gauss-Newton system after eliminating t.
            mat = (w[:, :, None] * normal[:, None, :]).reshape(-1, 4) @ basis
            rhs = (normal * residual).sum(axis=1)
            delta = np.linalg.lstsq(mat, rhs, rcond=1e-4)[0]
            if norm((basis @ delta).reshape(2, 2)).max() > length[-1] * .32:
                delta *= length[-1] * .32 / np.linalg.norm(delta)
            drift = residual - w @ (basis @ delta).reshape(2, 2)
            dt = (drift * tangent).sum(axis=1) / np.maximum(norm(derivative), 1e-5)
            lo[1:] = .5 * (t[:-1] + t[1:])
            hi[:-1] = lo[1:]
            new_t = t + np.clip(dt, -.12, .12)
            # Keep order while allowing a coherent shift of a whole arc.
            bad = np.flatnonzero(np.diff(new_t) < 0)
            if len(bad):
                idx = np.r_[bad, bad + 1]
                new_t[idx] = np.clip(new_t[idx], lo[idx], hi[idx])
            t = np.maximum.accumulate(np.clip(new_t, 0, 1))
            t[0], t[-1] = 0., 1.
        handles = handles + (basis @ delta).reshape(2, 2)
        if norm(handles - origin).max() > length[-1] * 1.6:
            break
    return best[1:]


def _paired_span(p, tol, cut):
    """Attempt a smooth two-cubic fit without committing to a worst-error cut."""
    x, y = p[:cut+1], p[cut:]
    if min(len(x), len(y)) < 6:
        return None
    a, dx = _bezier(x, tol)
    if a is None or dx.max() > tol:
        return None
    b, dy = _bezier(y, tol)
    if b is None or dy.max() > tol:
        return None
    u, v = unit(a.end-a.controls[1]), unit(b.controls[0]-b.start)
    if u @ v < .95:
        return None
    tangent = unit(u+v)
    a, dx = _bezier(x, tol, None, -tangent)
    b, dy = _bezier(y, tol, tangent, None)
    if a is None or b is None or max(dx.max(), dy.max()) > tol:
        return None
    if min((a.end-a.controls[1]) @ tangent, (b.controls[0]-b.start) @ tangent) <= 0:
        return None
    return [a, b]


def _span(p, tol, straight, left=None, right=None, depth=0):
    a, b = p[0], p[-1]
    delta = b - a
    span = norm(delta)
    if len(p) < 5 or depth >= 14:
        return [Segment(a, b)]
    along = (p-a) @ unit(delta)
    normal = unit(delta)[::-1] * [-1, 1]
    deviations = abs((p-a) @ normal)
    if (span > 0 and deviations.max() <= straight
            and along.min() > -straight and along.max() < span+straight):
        return [Segment(a, b)]
    segment, err = _bezier(p, tol, left, right)
    if segment is not None and err.max() <= tol:
        return [segment]
    cut = len(p) // 2
    if err is not None:
        margin = max(2, len(p) // 5)
        cut = margin + int(np.argmax(err[margin:-margin]))
    k = min(cut, len(p)-1-cut, 4)
    tangent = p[cut+k] - p[cut-k]
    pieces = (_span(p[:cut+1], tol, straight, left, -tangent, depth+1)
              + _span(p[cut:], tol, straight, tangent, right, depth+1))
    # On a smooth S the largest residual can be near a crest, far from
    # the best knot. Compare complete fits at the same error tolerance.
    if depth == 0 and len(pieces) > 2 and left is None and right is None:
        for fraction in (.5, .4, .6, .3, .7, .25, .75):
            pair = _paired_span(p, tol, round(fraction*(len(p)-1)))
            if pair:
                return pair
    return pieces


def _ellipse(p, tol):
    if len(p) < 14:
        return None
    (x, y), (d1, d2), angle = cv2.fitEllipse(p.astype(np.float32))
    r1, r2 = d1 * .5, d2 * .5
    if min(r1, r2) < 1.5 or max(r1, r2) > len(p):
        return None
    axis = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    center = np.array([x, y])
    q = (p-center) @ np.stack([axis, axis[::-1]*[-1, 1]]).T
    radius = np.array([r1, r2])
    error = abs(norm(q / radius) - 1) / np.maximum(norm(q / radius**2), 1e-7)
    if error.max() > tol or np.mean(error) > min(.035 * r1, .48 * tol):
        return None
    # Two half-arcs have exact endpoints and do not split steep ellipses.
    start, end = center + axis*r1, center - axis*r1
    # A rounded diameter slightly shorter than 2r moves the SVG arc center
    # by O(sqrt(r*precision)). Let the SVG radius correction absorb rounding.
    r1 = math.floor(norm(np.round(start, 3)-np.round(end, 3))*500.) / 1000.
    arc = (r1, r2, angle, 0, int(cv2.contourArea(p.astype(np.float32), oriented=True) > 0))
    return [Segment(start, end, arc=arc), Segment(end, start, arc=arc)]


def _corners(p, closed, scale, threshold):
    """Local peaks of the tangent jump, discounting sustained curvature."""
    n = len(p)
    k = min(round(7 * scale), (n-1)//3)
    if k < 3:
        return []
    ids = np.arange(n)

    def turns(window):
        a = p - p[(ids-window) % n]
        b = p[(ids+window) % n] - p
        return np.degrees(np.arccos(np.clip((unit(a)*unit(b)).sum(axis=1), -1, 1)))

    turn = turns(k)
    broad = turns(min(2*k, (n-1)//2))
    score = turn - .40 * np.maximum(broad-turn, 0)
    if not closed:
        score[:k] = score[-k:] = 0
        score[k:2*k] = turn[k:2*k]
        score[-2*k:-k] = turn[-2*k:-k]
    candidates = np.flatnonzero(score > threshold)
    peaks = []
    for i in candidates[np.argsort(-score[candidates])]:
        if all(min(abs(i-j), n-abs(i-j)) >= 1.5*k for j in peaks):
            peaks.append(int(i))
    return sorted(peaks)


def line_equation(pts):
    dx, dy, x, y = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, .01, .01).ravel()
    normal = np.array([-dy, dx], dtype=float)
    return normal, normal @ [x, y]


def curved_junction(incoming, scale):
    """Intersect independently measured bends outside a three-way ink blob.

    Project onto each arm's local axis and use a quadratic for transverse
    displacement. Reject corners, short arms, folds and ill-conditioned
    intersections. All three extrapolations must meet near the pixel vertex.
    """
    start, stop = round(8*scale), round(32*scale)
    if len(incoming) != 3 or min(map(len, incoming)) < 34*scale:
        return None
    anchor = np.mean([p[0] for p in incoming], axis=0)
    if any(norm(p[0]-anchor) > 1.8*scale for p in incoming):
        return None
    arms = []
    for p in incoming:
        q = p[start:stop] - p[0]
        axis = unit(q[-1]-q[0])
        normal = axis[::-1]*[-1, 1]
        x, y = q @ axis, q @ normal
        if np.ptp(x) < 12*scale or np.diff(x).min() < -.5*scale:
            return None
        mat = np.column_stack([np.ones(len(x)), x, x*x])
        coeff = np.linalg.lstsq(mat, y, rcond=None)[0]
        error = abs(mat @ coeff-y)
        if error.max() > .65*scale or error.mean() > .19*scale or abs(coeff[2]) > .026/scale:
            return None
        if abs(coeff[2])*np.ptp(x)**2 < .28*scale:
            coeff[:2] = np.linalg.lstsq(mat[:, :2], y, rcond=None)[0]
            coeff[2] = 0.
        arms.append((p[0], axis, normal, coeff))

    vertex = anchor.copy()
    for _ in range(5):
        normals, offsets = [], []
        for origin, axis, normal, (a, b, c) in arms:
            x = (vertex-origin) @ axis
            normals.append(normal - (b+2*c*x)*axis)
            offsets.append(a + b*x + c*x*x - (vertex-origin) @ normal)
        move, _, rank, _ = np.linalg.lstsq(normals, offsets, rcond=.09)
        if rank < 2:
            return None
        vertex += move
        if norm(move) < .01*scale:
            if norm(vertex-anchor) < 6*scale and max(map(abs, offsets)) < .7*scale:
                return vertex
            break
    return None


def fit_edge(points, closed=False, scale=1., tol=1., straight=.75, angle=36.,
             anchored=False, ink_gap=None):
    """Return segments in traversal order. Junctions are fixed by the graph."""
    p = np.asarray(points, dtype=float)
    if len(p) < 2:
        return []
    if closed and norm(p[0]-p[-1]) < 1e-6:
        p = p[:-1]
    if len(p) < 4:
        return [Segment(a, b) for a, b in zip(p, np.roll(p, -1, axis=0))][:len(p)-1+int(closed)]
    if closed and not anchored:
        ellipse = _ellipse(p, tol)
        if ellipse:
            return ellipse
        if len(p) <= 32 * scale and len(p) <= 36:
            # On tiny islands a single tangent window can span two corners.
            # Keep measured vertices instead of extrapolating a distant apex.
            poly = cv2.approxPolyDP(p.astype(np.float32), min(tol, .65*scale), True)
            vertices = poly.reshape(-1, 2).astype(float)
            if len(vertices) >= 3:
                return [Segment(a, b) for a, b in zip(vertices, np.roll(vertices, -1, axis=0))]
    q = smooth(p, 1.15*scale, closed)
    corners = _corners(q, closed, scale, angle)
    if anchored:
        corners = [i for i in corners if min(i, len(q)-1-i) > 11*scale]
    if closed and not anchored:
        if not corners:
            corners = [0]
        offset = corners[0]
        q, p = np.roll(q, -offset, axis=0), np.roll(p, -offset, axis=0)
        corners = [i-offset for i in corners]
    if closed:
        q, p = np.vstack([q, q[0]]), np.vstack([p, p[0]])
    if anchored or not closed:
        q[0], q[-1] = p[0], p[-1]
    cuts = sorted(set([0, *corners, len(q)-1]))
    if closed and len(cuts) == 2:
        cuts.insert(1, int(np.argmax(norm(q-q[0]))))
    # Intersect local tangent lines at a sharp tip. A pixel-centre skeleton
    # stops *inside* an acute wedge even when each side is perfectly straight.
    rounded = set()
    for j, i in enumerate(cuts[:-1]):
        if j == 0 and (anchored or not closed):
            continue
        n = len(q)-1
        prev = cuts[j-1] if j else cuts[-2] - n
        size = min(round(scale * 16), (i-prev)//2, (cuts[j+1]-i)//2)
        if size < 5 or i not in corners:
            continue
        ids = np.arange(max(2, size//3), size+1)
        if anchored:
            far = min(round(34*scale), i-prev-3, cuts[j+1]-i-3)
            if far > 20*scale:
                span = np.arange(round(12*scale), far+1)
                sides = [q[(i+sign*span) % n] for sign in (-1, 1)]
                lines = [line_equation(side) for side in sides]
                if all(max(abs(side @ u - d)) < .48*scale
                       for side, (u, d) in zip(sides, lines)):
                    ids = span
                    size = far
        mat, rhs = zip(line_equation(q[(i-ids) % n]), line_equation(q[(i+ids) % n]))
        if abs(np.linalg.det(mat)) < .16:
            continue
        v = np.linalg.solve(mat, rhs)
        if norm(v-q[i]) < min(size*.82, 11*scale):
            # A round end can have well-defined side tangents too. Do not
            # extrapolate their intersection out into unpainted paper.
            if ink_gap is not None:
                x, y = np.floor(v).astype(int)
                if (0 <= x < ink_gap.shape[1] and 0 <= y < ink_gap.shape[0]
                        and ink_gap[y, x] > 1.25*scale):
                    rounded.add(i)
                    if i == 0 and closed:
                        rounded.add(n)
                    continue
            q[i] = v
    if closed:
        q[-1] = q[0]
    result = []
    for a, b in zip(cuts, cuts[1:]):
        piece = q[a:b+1]
        trim = min(round((10 if anchored else 3)*scale), (b-a)//5)
        if a in rounded or b in rounded:
            trim = min(trim, round(2*scale))
        if trim:
            piece = np.vstack([piece[0], piece[trim+1:-trim-1], piece[-1]])
        if anchored and len(piece) > 22:
            normal, level = line_equation(piece[2:-2])
            if (np.max(abs(piece[2:-2] @ normal - level)) < straight*.6
                    and np.max(abs(piece[[0, -1]] @ normal - level)) < 2.9*straight):
                result.append(Segment(piece[0], piece[-1]))
                continue
        result.extend(_span(piece, tol, straight))
    return result

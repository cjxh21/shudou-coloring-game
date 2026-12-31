"""Optimise layer curves against input pixels with higher paint held fixed.

Cairo buffers use premultiplied BGRA. Evaluate only pixels where a trial
differs from the starting layer, with both composited error and local peak
error. Only the scaled rendering uses these independent candidates.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cairocffi as cairo
import numpy as np
import cv2

from planar_fit import fmt


def xy(a):
    return ' '.join(map(fmt, np.asarray(a).ravel()))


@dataclass
class Shape:
    """One independent fill, a transparent stroke, or a fill with its pen."""
    key: int | None
    color: tuple | None
    width: float
    ell: tuple | None
    curves: list | None
    closed: bool = True
    cap: str = 'round'
    join: str = 'round'
    hint: tuple | None = None

    def svg(self):
        extra = f' data-region-idx="{self.key}"' if self.key is not None else ''
        fill = '#%02X%02X%02X' % self.color if self.color else 'none'
        stroke = ''
        if self.width > 0:
            stroke = (f' stroke="#000000" stroke-width="{fmt(self.width)}"'
                      f' stroke-linejoin="{self.join}" stroke-linecap="{self.cap}"')
        style = extra + f' fill="{fill}"' + stroke
        if self.ell is not None:
            x, y, r, s, deg = self.ell
            # Two genuine half-ellipse arcs. Explicit A commands retain
            # rotated ellipses without a transform on the colorable path.
            angle = np.radians(deg)
            half = np.array([r * np.cos(angle), r * np.sin(angle)])
            origin = np.array([x, y])

            def pt(p):
                return ' '.join((f'{v:.5f}' for v in p))
            arc = f' A {r:.5f} {s:.5f} {deg:.5f} 0 1 '
            d = 'M ' + pt(origin + half) + arc + pt(origin - half) + arc + pt(origin + half) + ' Z'
            return f'<path d="{d}"{style}/>'
        d = 'M ' + xy(self.curves[0][0])
        for j, curve in enumerate(self.curves):
            if self.closed and j == len(self.curves) - 1 and (len(curve) == 2):
                break
            d += {2: ' L ', 4: ' C '}[len(curve)] + xy(curve[1:])
        if self.closed:
            d += ' Z'
        return f'<path d="{d}"{style}/>'

    @property
    def arcs(self):
        return 2 if self.ell is not None else len(self.curves)


def norm(x):
    return np.sqrt(np.sum(x * x, axis=-1))


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-08)


def angle(a, b):
    return np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], np.sum(a * b, axis=-1))


def det(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def cubic_values(t, c):
    u = 1 - t
    b = np.stack((u ** 3, 3 * t * u * u, 3 * t * t * u, t ** 3), axis=1)
    d = np.stack((3 * u * u, 6 * u * t, 3 * t * t), axis=1) @ np.diff(c, axis=0)
    return (b @ c, d, b)


def bezier(p, w, a, b, passes=13):
    """Variable projection: the parameter of every sample is free along its
    tangent. Solve only for the normal component of each handle update."""
    if len(p) < 3:
        return (np.array((a, b)), np.zeros(len(p)))
    sm = p.copy()
    sm[0] = a
    sm[-1] = b
    for _ in range(2):
        sm[1:-1] = 0.25 * sm[:-2] + 0.5 * sm[1:-1] + 0.25 * sm[2:]
    steps = norm(np.diff(sm, axis=0))
    s = np.r_[0.0, steps.cumsum()]
    total = max(0.1, s[-1])
    t0 = s / total
    t = t0.copy()
    c = np.array((a, (2 * a + b) / 3, (2 * b + a) / 3, b))
    damping = 0.008
    for i in range(passes):
        z, der, base = cubic_values(t, c)
        dist = p - z
        g = base[:, 1:3]
        if i == 0:
            delta = np.linalg.lstsq(g * w[:, None], dist * w[:, None], rcond=0.0005)[0]
        else:
            normal = unit(der)[:, ::-1] * [1, -1]
            J = (g[:, :, None] * normal[:, None, :]).reshape(-1, 4)
            residual = (dist * normal).sum(axis=1)
            H = J.T * (w * w)
            try:
                delta = np.linalg.solve(H @ J + np.eye(4) * damping, H @ residual).reshape(2, 2)
            except np.linalg.LinAlgError:
                break
            damping = max(0.0001, damping * 0.65)
            if norm(delta).max() < 0.0004:
                break
        factor = min(1.0, 0.65 * total / (norm(delta).max() + 1e-08))
        c[1:3] += delta * factor
        if max(norm(c[1] - a), norm(c[2] - b)) > 1.9 * total:
            break
        for j in range(2):
            z, der, _ = cubic_values(t, c)
            change = (der * (p - z)).sum(1) / np.maximum((der * der).sum(1), 0.001)
            t = np.clip(t + np.clip(change, -0.12, 0.12), 0, 1)
    z, der, _ = cubic_values(t, c)
    err = norm(p - z)
    e = np.linspace(0.0, 1.0, 33)
    checks, _, _ = cubic_values(e, c)
    tracing = np.sum(norm(np.diff(checks, axis=0)))
    if tracing > total + max(0.8, total * 0.006):
        err = np.maximum(err, 2.0)
    if (np.max(norm(np.diff(c, axis=0))) > total * 2.1
            or np.max(np.diff(t) * total) > max(total * 0.21, 6)
            or np.min(np.diff(t) * total) < -max(total * 0.06, 3.5)):
        err = np.maximum(err, 3.0)
    return (c, err)


def new_buffer(width, height):
    return cairo.ImageSurface(cairo.FORMAT_ARGB32, int(width), int(height))


def draw(layer, s, origin=(0, 0), density=1.0, sharp=False):
    ctx = cairo.Context(layer)
    ctx.translate(-float(origin[0]), -float(origin[1]))
    if sharp:
        ctx.set_antialias(cairo.ANTIALIAS_NONE)
    if density != 1.0:
        ctx.scale(density, density)
    if s.ell is not None:
        x, y, a, b, deg = s.ell
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(np.radians(deg))
        ctx.scale(a, b)
        ctx.arc(0.0, 0.0, 1.0, 0.0, np.pi * 2)
        ctx.restore()
    else:
        ctx.move_to(*s.curves[0][0])
        for c in s.curves:
            if len(c) == 2:
                ctx.line_to(*c[-1])
            elif len(c) == 4:
                ctx.curve_to(*c[1:].ravel())
        if s.closed:
            ctx.close_path()
    if s.color:
        ctx.set_source_rgb(*[u / 255 for u in s.color])
        ctx.fill_preserve()
    if s.width > 0:
        ctx.set_source_rgb(0, 0, 0)
        ctx.set_line_width(s.width)
        ctx.set_miter_limit(4.0)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND if s.join == 'round' else cairo.LINE_JOIN_MITER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.stroke()


def pixels(buf):
    buf.flush()
    return np.frombuffer(buf.get_data(), np.uint8).reshape((buf.get_height(), buf.get_width(), 4))


# The same tessellation is used for every control perturbation.
# Reuse its basis and avoid derivative work in the bounds test.
def _sample_basis():
    t = np.linspace(0., 1., 17)
    v = 1.-t
    return np.stack((v**3, 3*t*v*v, 3*t*t*v, t**3), axis=1)


_BASIS = _sample_basis()


def polys(c):
    return c if len(c) == 2 else _BASIS @ c


def _mean_rgb(data):
    return ((data[..., 0]+data[..., 1])+data[..., 2])/np.float32(3.)


def _gather(data, ids):
    return np.take(data.reshape(-1, data.shape[-1]), ids, axis=0)


def bbox(s):
    if s.ell is not None:
        x, y, a, b, deg = s.ell
        theta = np.radians(deg)
        i, j = (np.cos(theta), np.sin(theta))
        dx, dy = (np.hypot(i * a, j * b), np.hypot(j * a, i * b))
        return np.array([[x - dx, y - dy], [x + dx, y + dy]])
    v = np.vstack([polys(c) for c in s.curves])
    return np.array([v.min(0), v.max(0)])


class LayerObjective:
    """Measure a local edit against the same frozen surroundings."""

    def __init__(self, s, target, lower, upper):
        lo, hi = bbox(s)
        margin = int(max(9, min(max(hi - lo) * 0.16, 35)))
        x, y = np.maximum(0, np.floor(lo).astype(int) - margin)
        u, v = np.minimum(target.shape[:2][::-1], np.ceil(hi).astype(int) + margin)
        self.box = np.array([[x, y], [u, v]])
        self.origin = (x, y)
        self.slice = sl = np.s_[y:v, x:u]
        self.buf = buf = new_buffer(u - x, v - y)
        self.data = pixels(buf)
        self.target = target[sl][:, :, ::-1].astype(np.float32) / 255
        self.bottom = lower.astype(np.float32) / 255
        self.top = upper[sl].astype(np.float32) / 255
        self.weight = 1 - self.top[:, :, 3]
        self.scale = target.shape[0] / 512.0
        self.base = s
        self.start = None
        self.initial = None
        self.eval(s, baseline=True)
        self.small = max(1.0, (self.start[:, :, 3] * self.weight).sum())

    def eval(self, s, baseline=False):
        if not baseline:
            lo, hi = bbox(s)
            if (lo < self.box[0] + 2.0).any() or (hi > self.box[1] - 2.0).any():
                return (1000000000.0, 1000000000.0, 1000000000.0)
        self.data.fill(0)
        self.buf.mark_dirty()
        draw(self.buf, s, self.origin)
        self.buf.flush()
        if baseline:
            self.orig = self.data.copy()
            alpha = self.data[:, :, 3]
            kernel = np.ones((2 * round(self.scale) + 1,) * 2, np.uint8)
            self.deep = cv2.erode(alpha, kernel) > 245
            self.far = cv2.dilate(alpha, kernel) < 10
            rgb = self.data.astype(np.float32) / 255
            self.start = rgb
            mix = self.top[:, :, :3] + self.weight[:, :, None] * (rgb[:, :, :3] + self.bottom[:, :, :3] * (1.0 - rgb[:, :, 3:4]))
            self.initial = _mean_rgb((self.target-mix)**2)
            self.visible = self.weight > .001
            return (0.0, 0.0, 0.0)
        changed = self.data.view(np.uint32)[:, :, 0] != self.orig.view(np.uint32)[:, :, 0]
        # Gather only changed, visible pixels. Keeping a flat index makes
        # the same stencil cheap to apply to all premultiplied channels.
        idx = np.flatnonzero(changed & self.visible)
        if not len(idx):
            return (0., 0., 0.)
        rgb = _gather(self.data, idx).astype(np.float32)/255.
        weight = self.weight.ravel()[idx]
        top = _gather(self.top, idx)
        bottom = _gather(self.bottom, idx)
        mix = top[:, :3]+weight[:, None]*(rgb[:, :3]+bottom[:, :3]*(1.-rgb[:, 3:4]))
        delta = _mean_rgb((_gather(self.target, idx)-mix)**2)-self.initial.ravel()[idx]
        if s.key:
            solid = ((self.deep.ravel()[idx] & (rgb[:, 3] < .7)) |
                     (self.far.ravel()[idx] & (rgb[:, 3] > .3)))
            delta += np.where(solid, weight*.45, 0.)
        alpha = self.start[:, :, 3].ravel()[idx]
        return (float(delta.sum())/self.scale**2,
                float(np.maximum(0., delta-.12).sum())/self.scale**2,
                float(np.abs((rgb[:, 3]-alpha)*weight).sum()))


def render_base(shapes, bg, dim=512):
    b = new_buffer(dim, dim)
    ctx = cairo.Context(b)
    ctx.set_source_rgb(*[u / 255 for u in bg])
    ctx.paint()
    stash = []
    for s in shapes:
        lo, hi = bbox(s)
        margin = int(max(9, min(max(hi - lo) * 0.16, 35)))
        x, y = np.maximum(0, np.floor(lo).astype(int) - margin)
        u, v = np.minimum(dim, np.ceil(hi).astype(int) + margin)
        stash.append(pixels(b)[y:v, x:u].copy())
        draw(b, s)
    return stash


class Params:

    def __init__(self, s):
        self.s = s
        if s.ell is not None:
            x, y, u, v, angle = s.ell
            if abs(u - v) < 1e-05:
                self.initial = np.array([x, y, u], float)
                self.scale = np.ones(3)
            else:
                self.initial = np.array(s.ell, float)
                self.scale = np.array([1.0, 1.0, 1.0, 1.0, 30.0 / max(u, v)])
        else:
            p = [s.curves[0][0]]
            scale = [1.0]
            for j, c in enumerate(s.curves):
                if len(c) == 4:
                    p.extend(c[1:3])
                    scale.extend([2.1] * 2)
                if j != len(s.curves) - 1 or not s.closed:
                    p.append(c[-1])
                    scale.append(1.0)
            self.initial = np.asarray(p).ravel().astype(float)
            self.scale = np.repeat(scale, 2)
        if s.width > 0:
            self.initial = np.r_[self.initial, s.width]
            self.scale = np.r_[self.scale, 0.52]

    def shape(self, vec):
        s = self.s
        if s.width > 0:
            s = replace(s, width=max(0.4, vec[-1]))
            vec = vec[:-1]
        if s.ell is not None:
            if len(vec) == 3:
                x, y, r = vec
                return replace(s, ell=(x, y, max(0.3, r), max(0.3, r), 0.0))
            x, y, a, b, t = vec
            return replace(s, ell=(x, y, max(0.3, a), max(0.3, b), t))
        p = vec.reshape(-1, 2)
        if s.closed:
            p = np.vstack([p, p[0]])
        curves = []
        k = 0
        for c in s.curves:
            curves.append(p[k:k + len(c)])
            k += len(c) - 1
        return replace(s, curves=curves)


def polish(s, test, passes=2):
    params = Params(s)
    if len(params.initial) > 110:
        return s
    # A single grayscale optical derivative determines the local displacement,
    # RGB remains the criterion when accepting or rejecting the proposed edit.
    visible = test.weight
    data = test.data
    now = params.initial.copy()
    best = s
    previous = test.eval(s)
    if previous[0] >= 1.e8:
        # An out-of-box probe is rejected before drawing. We still need
        # its raster when stepping back towards a plausible outline.
        data.fill(0)
        test.buf.mark_dirty()
        draw(test.buf, best, test.origin)
        test.buf.flush()
    for step in range(passes):
        # eval leaves the accepted raster in place. A perturbation only
        # needs derivatives in the halo of an antialiased boundary.
        grid = cv2.extractChannel(data, 3)
        if s.width > 0 and s.color:
            grid //= 5
            for k in range(3):
                np.maximum(grid, data[:, :, k], out=grid)
        halo = cv2.dilate(grid, None)-cv2.erode(grid, None)
        idx = np.flatnonzero((halo > 5) & (visible > .015))
        if len(idx) < 8:
            break
        lo = _mean_rgb(_gather(test.bottom, idx))
        top = _mean_rgb(_gather(test.top, idx))
        v = visible.ravel()[idx]
        tar = _mean_rgb(_gather(test.target, idx))

        def lum():
            px = _gather(data, idx).astype(np.float32)
            return top+v*((px[:, 0]+px[:, 1]+px[:, 2])/765.+lo*(1.-px[:, 3]/255.))

        base = lum()
        residual = tar - base
        if float(np.sum(residual * residual)) < 0.012:
            break
        delta = 0.19 if step == 0 else 0.125
        n = len(now)
        jac = np.empty((n, len(tar)), np.float32)
        for j in range(n):
            q = now.copy()
            q[j] += delta * params.scale[j]
            data.fill(0)
            test.buf.mark_dirty()
            draw(test.buf, params.shape(q), test.origin)
            test.buf.flush()
            jac[j] = (lum() - base) / delta
        weight = 1.0 / np.sqrt(1.0 + (residual / 0.38) ** 2)
        J = jac * weight
        H = (J @ jac.T).astype(float)
        g = J @ residual
        reg = 0.083
        H.flat[::n + 1] += reg + 0.011 * np.diag(H)
        g = g + reg * (params.initial - now) / params.scale
        try:
            shift = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        shift = np.clip(shift, -0.7 * test.scale, 0.7 * test.scale)
        if np.max(np.abs(shift)) < 0.006:
            break
        accepted = False
        for k in (1.0, 0.5):
            q = now + shift * params.scale * k
            u = params.shape(q)
            score = test.eval(u)
            if (score[0] + score[1] * .12 < previous[0] + previous[1] * .12 - .0002
                    and score[1] < max(previous[1] + 1., 3.)
                    and score[2] < max(test.small * .45, previous[2] + 32)):
                best = u
                previous = score
                now = q
                accepted = True
                break
        if not accepted:
            break
    return best


def sample(c):
    length = float(norm(np.diff(c, axis=0)).sum())
    n = min(115, max(4, int(length * 1.3)))
    t = np.linspace(0, 1, n)
    if len(c) == 2:
        return c[0] + t[:, None] * (c[-1] - c[0])
    return cubic_values(t, c)[0]


def point_values(cover, p):
    ids = np.clip(p.astype(int), 0, cover.shape[0] - 1)
    return cover[ids[:, 1], ids[:, 0]] / 255.0


def _extrapolate(a, b):
    """Join two truncated strokes without altering their visible curvature.

    Solve A(t) = reversed(B)(u) just beyond the two endpoints. Reparameterize
    each polynomial over that enlarged interval. Translating the last handle
    together with the knot would change the long, already visible part.
    """
    if len(a) == len(b) == 2:
        return None
    b = b[::-1]

    def evaluate(c, t):
        if len(c) == 2:
            slope = c[1]-c[0]
            return c[0]+t*slope, slope
        v = 1-t
        p = v*v*c[0] + 2*t*v*c[1] + t*t*c[2]
        q = v*v*c[1] + 2*t*v*c[2] + t*t*c[3]
        return v*p + t*q, 3*(q-p)

    t = u = 1.
    for _ in range(7):
        x, da = evaluate(a, t)
        y, db = evaluate(b, u)
        if norm(y-x) < .0001:
            break
        denominator = det(da, db)
        if abs(denominator) < .06*max(1., norm(da)*norm(db)):
            return None
        t += det(y-x, db)/denominator
        u += det(y-x, da)/denominator
        if not (.72 <= t <= 2. and .72 <= u <= 2.):
            return None
    else:
        return None
    corner = (x+y)/2
    if max(norm(corner-a[-1]), norm(corner-b[-1])) > max(12., 1.6*norm(a[-1]-b[-1])):
        return None

    def extend(c, t, tangent):
        if len(c) == 2:
            return np.array([c[0], corner])
        return np.array([c[0], c[0]+t*(c[1]-c[0]), corner-t*tangent/3, corner])

    return extend(a, t, da), extend(b, u, db)[::-1]


def options(s, cover):
    scale = cover.shape[0] / 512.0
    paths = s.curves
    n = len(paths)
    data = [sample(c) for c in paths]
    visibility = [point_values(cover, u) < 0.95 for u in data]
    fraction = np.array([v.mean() for v in visibility])
    p2 = data + data
    v2 = visibility + visibility
    double = paths + paths
    # Rediscover a common vertex on each side of a hidden run or a rounded
    # Voronoi artifact. This is particularly useful for occluded line ends.
    for gap in range(n - 2, 0, -1):
        for j in range(n):
            if gap > 1 and np.mean(np.tile(fraction, 2)[j + 1:j + 1 + gap]) > 0.15:
                continue
            k = j + gap + 1
            c = double[j]
            d = double[k]
            if gap == 1 and len(double[j + 1]) == 2 and (norm(double[j + 1][-1] - double[j + 1][0]) > 10) and (fraction[(j + 1) % n] > 0.3):
                continue
            a, b = (c[-1], d[0])
            u, v = (unit(a - c[-2]), unit(d[1] - b))
            den = det(u, v)
            if abs(den) < 0.12:
                continue
            z = a + u * det(b - a, v) / den
            if max(norm(a - z), norm(b - z)) > max(12, norm(a - b) * 1.4):
                continue
            if min(norm(z - c[0]), norm(z - d[-1])) < 0.4:
                continue
            if (z - c[0]) @ (a - c[0]) < 0 or (z - d[-1]) @ (b - d[-1]) < 0:
                continue
            if gap > 1 or fraction[(j+1) % n] < .50:
                join = _extrapolate(c, d)
                if join:
                    yield replace(s, curves=[*join]+double[k+1:j+n])
            f, g = (c.copy(), d.copy())
            f[-1], g[0] = (z, z)
            if len(f) > 2:
                f[-2] += z - a
            if len(g) > 2:
                g[1] += z - b
            yield replace(s, curves=[f, g] + double[k + 1:j + n])
    for span in range(min(n - 1, 4), 1, -1):
        for j in range(n):
            ix = np.arange(j, j + span) % n
            exposed = np.mean(fraction[ix])
            if span > 2 and exposed > 0.4:
                continue
            left, right = (paths[ix[0]], paths[ix[-1]])
            if span == 2 and exposed > 0.85:
                length = min(norm(left[-1] - left[0]), norm(right[-1] - right[0]))
                turn = abs(angle(left[-1] - left[-2], right[1] - right[0]))
                if length > 7 and turn > 0.56:
                    continue
                if turn > 1.82:
                    continue
            a, b = (left[0], right[-1])
            if norm(a - b) < 1.0:
                continue
            p = np.vstack(p2[j:j + span])
            active = np.concatenate(v2[j:j + span])
            keep = double[j + span:j + n]
            if exposed < 0.8 or (span == 2 and min(len(left), len(right)) == 2):
                # Test direct chords around occluded pockets.
                line = a + (b - a) * np.linspace(0, 1, 15)[:, None]
                t = unit(b - a)
                if np.mean(point_values(cover, line) > 0.8) > 0.8 or np.mean(np.abs(det(p - a, t))) < 0.65:
                    yield replace(s, curves=[np.array([a, b])] + keep)
            if all((len(c) == 2 for c in paths)):
                continue
            weight = np.where(active, 1.0, 0.16)
            c, err = bezier(p, weight, a, b, passes=8)
            if (err * weight).mean() > 0.25 * scale or (err * weight).max() > 1.1 * scale:
                continue
            if not np.all(np.isfinite(c)):
                continue
            yield replace(s, curves=[c] + keep)


def trim(s, test, cover, passes=2):
    """Trade one or more commands for a bounded change in the visible ink.

    The local loss is measured in squared colour errors per unit-scale
    pixel. A saved command earns 2.42 such units, with a stricter limit
    on severe errors, even for mostly hidden contours.
    """
    if s.ell is not None or s.arcs < 3:
        return s
    start = s
    prior = test.eval(s)
    for _ in range(min(5, s.arcs - 2)):
        merit = 0.0
        choice = None
        for q in options(s, cover):
            gain = s.arcs - q.arcs
            if gain <= 0:
                continue
            stats = test.eval(q)
            amount = stats[2] - prior[2]
            delta = stats[0] - prior[0]
            peak = stats[1] - prior[1]
            if delta > 7.0 * gain or peak > 4.0 or amount > max(test.small * 0.18, 17.0):
                continue
            if delta > 0.85 * gain and q.arcs < 10:
                q = polish(q, test, passes=1)
                stats = test.eval(q)
                delta = stats[0] - prior[0]
                peak = stats[1] - prior[1]
            value = delta + 0.36 * max(0, peak) - 2.42 * gain
            if peak > 1.5 * gain or value >= merit:
                continue
            merit = value
            choice = (q, stats)
            if gain > 2:
                break
        if not choice:
            break
        s, prior = choice
    return polish(s, test, passes=passes) if s is not start else s

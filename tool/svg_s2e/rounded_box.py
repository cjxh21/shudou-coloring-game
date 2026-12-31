"""Recognize a closed, axis-aligned frame with four circular corners."""
from __future__ import annotations

import numpy as np

from planar_fit import Segment


def fit_rounded_box(p, scale, tol) -> list[Segment] | None:
    """Fit a common radius, rejecting sharp, beveled and unsupported corners."""
    p = np.asarray(p, dtype=float)
    if len(p) < 32 or not np.isfinite(p).all():
        return None

    # Long flat sides provide robust bounds even with subpixel jitter.
    lo, hi = np.percentile(p, [3, 97], axis=0)
    size = hi - lo
    if min(size) < 12 * scale:
        return None
    d = np.minimum(p - lo, hi - p)
    x, y = d.T
    # On an arc, (r-x)^2 + (r-y)^2 = r^2. Infer r near the
    # diagonal, away from the ill-conditioned tangent points.
    diagonal = abs(x - y) < .75 * (x + y)
    right, bottom = (p > (lo + hi) / 2).T
    radii = []
    for side in (right, ~right):
        for row in (bottom, ~bottom):
            use = side & row & diagonal
            if use.sum() < 4:
                return None
            u, v = x[use], y[use]
            radii.append(np.median(u + v + np.sqrt(2 * u * v)))
    r = float(np.median(radii))
    if not 3 * scale < r < .40 * min(size):
        return None

    # Signed distance to the candidate box. Check every point so a long
    # straight side cannot conceal a single cut-off or pointed corner.
    q = r - d
    outside = np.linalg.norm(np.maximum(q, 0), axis=1)
    error = abs(outside + np.minimum(q.max(axis=1), 0) - r)
    if error.max() > min(tol, .055 * r):
        return None

    # Require the contour to traverse the frame exactly once.
    a = p - lo
    b = np.roll(a, -1, axis=0)
    area = .5 * (a[:, 0] @ b[:, 1] - a[:, 1] @ b[:, 0])
    expected = size.prod() - (4 - np.pi) * r**2
    if abs(abs(area) - expected) > tol * size.sum():
        return None

    left, top = lo
    right, bottom = hi
    vertices = np.array([
        [left + r, top], [right - r, top],
        [right, top + r], [right, bottom - r],
        [right - r, bottom], [left + r, bottom],
        [left, bottom - r], [left, top + r],
    ])
    arc = (r, r, 0, 0, 1)
    parts = [
        Segment(a, b, arc=arc if i % 2 else ())
        for i, (a, b) in enumerate(zip(vertices, np.roll(vertices, -1, axis=0)))
    ]
    return parts if area > 0 else [s.reverse() for s in reversed(parts)]

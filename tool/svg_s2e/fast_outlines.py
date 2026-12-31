"""Batch the same cubic subdivision used by paint_level._outlines."""
import numpy as np

if __package__:
    from .paint_contours import cubics
    from .paint_topology import rings
else:
    from paint_contours import cubics
    from paint_topology import rings


def _split_mask(a, b, c, d):
    # Keep the scalar operation order and double precision until the final
    # OpenCV contours. NumPy and Python can round complex magnitudes a few
    # ulps apart. Resolve borderline decisions with the scalar operation.
    left, right = 3*b - 2*a - d, 3*c - 2*d - a
    error = np.maximum(np.abs(left), np.abs(right))
    limit = 3 * .01
    split = error > limit
    for i in np.flatnonzero(np.abs(error - limit) < 1e-14):
        split[i] = max(abs(complex(left[i])), abs(complex(right[i]))) > limit
    return split


def _flatten(points, stops, indices, controls):
    """Insert midpoints of every non-flat span, preserving ring order."""
    ends = np.asarray(points, np.float64).view(np.complex128).ravel()
    spans = np.asarray(indices, dtype=np.intp)
    curves = np.asarray(controls, np.float64).view(np.complex128).T.copy()
    while len(spans):
        split = _split_mask(*curves)
        spans = spans[split]
        if not len(spans):
            break
        a, b, c, d = curves[:, split]
        ab, bc, cd = (a+b)*.5, (b+c)*.5, (c+d)*.5
        left, right = (ab+bc)*.5, (bc+cd)*.5
        mid = (left+right)*.5

        # Each split adds exactly one new endpoint just before the old one.
        # The sorted span positions also tell us which ring ends to shift.
        stops += np.searchsorted(spans, stops)
        insert = spans + np.arange(len(spans))
        expanded = np.empty(len(ends) + len(spans), np.complex128)
        keep = np.ones(len(expanded), bool)
        keep[insert] = False
        expanded[keep] = ends
        expanded[insert] = mid
        ends = expanded

        spans = np.empty(2 * len(insert), dtype=np.intp)
        spans[::2], spans[1::2] = insert, insert + 1
        curves = np.empty((4, len(spans)), np.complex128)
        curves[:, ::2] = a, ab, left, mid
        curves[:, 1::2] = mid, right, cd, d
    return ends.view(np.float64).reshape(-1, 2).astype(np.float32)


def outlines(fills, drawing=None):
    """Return the original contour list for each fill, including holes."""
    cached = {} if drawing is None else drawing._loops_by_d
    points, indices, controls = [], [], []
    stops, counts = [0], []
    for node in fills:
        d = node.get("d")
        loops = cached.get(d)
        if loops is None:
            loops = rings(d)
        start = len(stops)
        for loop in loops:
            for side in loop:
                for segment in cubics(side):
                    if segment.params:
                        indices.append(len(points))
                        controls.append(segment.a + segment.params + segment.b)
                    points.append(segment.b)
            if len(points) > stops[-1]:
                stops.append(len(points))
        counts.append(len(stops) - start)

    stops = np.asarray(stops, dtype=np.intp)
    if controls:
        coordinates = _flatten(points, stops, indices, controls)
    else:
        coordinates = np.asarray(points, np.float32)
    loops = iter(coordinates[a:b] for a, b in zip(stops, stops[1:]))
    return [[next(loops) for _ in range(n)] for n in counts]

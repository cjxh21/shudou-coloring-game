"""Batch H3 cross-section sampling without joining adjacent edge tangents."""
import cv2
import numpy as np


def _median(values):
    # The remapped luminances and accepted widths are finite. Preserve the
    # average of the two central values without overflowing uint8.
    a, b = (len(values)-1)//2, len(values)//2
    ordered = np.partition(values, (a, b))
    return (float(ordered[a]) + float(ordered[b])) * .5


def _batch(planar, items, gray, scale, steps, offsets):
    edges, points, closed, levels = zip(*items)
    n = np.array(list(map(len, points)))
    ids = np.repeat(np.arange(len(items)), n)
    ends = np.cumsum(n)
    starts = ends - n
    p = np.concatenate(points)
    q = np.concatenate([planar.smooth(x, 1.4*scale, loop) for x, loop in zip(points, closed)])
    k = np.minimum(round(4*scale), np.maximum(1, n//4))[ids]
    start, length = starts[ids], n[ids]
    loop = np.asarray(closed)[ids]
    local = np.arange(len(p)) - start

    def wrap(i):
        return start + np.where(loop, i % length, np.clip(i, 0, length-1))

    normal = planar.unit(q[wrap(local+k)] - q[wrap(local-k)])[:, ::-1] * [-1., 1.]
    coords = p[:, None, :] + normal[:, None, :] * offsets[None, :, None] - .5
    strip = cv2.remap(gray, coords.astype(np.float32), None, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    low = strip[:, steps-2:steps+3].min(axis=1)
    base = np.maximum(1., np.asarray(levels))[ids]
    weights = strip.astype(float)
    split = np.searchsorted(offsets, 0.)
    weights[:, :split] /= base[:, :1]
    weights[:, split:] /= base[:, 1:]
    weights = np.clip(1 - weights, 0., 1.)
    weights[weights < .055] = 0.
    for side in (weights[:, steps+1:], weights[:, steps-1::-1]):
        side *= np.logical_and.accumulate(side > .14, axis=1)
    mass = weights.sum(axis=1)
    widths = mass * (offsets[1]-offsets[0])
    valid = (widths < 5*scale) & (widths > .55*scale)
    denom = np.maximum(mass, 1.e-6)
    for edge, target, loop, level, i, j in zip(edges, points, closed, levels, starts, ends):
        limit = min(min(level)*.70, 128)
        edge.ink = _median(low[i:j]) < limit
        runs = planar._ink_runs(low[i:j] < limit, scale, loop)
        edge._sample_runs = runs
        if not edge.ink and runs is None:
            continue
        keep = valid[i:j]
        if runs is not None:
            keep &= runs
        # Preserve the per-edge BLAS reduction order even for very short rows.
        shift = (weights[i:j] @ offsets) / denom[i:j]
        shift = np.where(keep, np.clip(shift, -1.5*scale, 1.5*scale), 0.)
        if edge.anchored:
            shift[0] = shift[-1] = 0.
        target += normal[i:j] * shift[:, None]
        if loop:
            edge.points[-1] = target[0]
        edge.width = _median(widths[i:j][keep]) if keep.any() else 0.


def _sample_graph(planar, original, edges, gray, colors, scale):
    steps = max(6, round(8*scale))
    offsets = np.linspace(-4*scale, 4*scale, 2*steps+1)
    limit = min(8192, 131072//len(offsets))
    lum = np.array([.299, .587, .114])
    values = [None] + [color @ lum for color in colors[1:]]
    items, count = [], 0
    for edge in edges:
        if not edge.left or not edge.right:
            continue
        level = values[edge.left], values[edge.right]
        if min(level) < 48 and max(level) > 95:
            edge.ink = True
            edge._sample_runs = None
            continue
        loop = not edge.anchored and edge.closed
        points = edge.points[:-1] if loop else edge.points
        if len(points) > limit:
            edge._sample_runs = original(edge, gray, colors, scale, True)
            continue
        if count + len(points) > limit:
            _batch(planar, items, gray, scale, steps, offsets)
            items, count = [], 0
        items.append((edge, points, loop, level))
        count += len(points)
    if items:
        _batch(planar, items, gray, scale, steps, offsets)


def install(planar):
    """Wrap the private H3 engine after installing its graph tracer."""
    trace, original = planar.trace, planar._sample_edge

    def traced(labels):
        graph = trace(labels)
        if graph.edges:
            # prepare() samples each edge once in graph order. Keep the batch
            # local to this graph, without any process-wide image state.
            graph.edges[0]._sample_tail = graph.edges[1:]
        return graph

    def sample(edge, gray, colors, scale, real):
        tail = vars(edge).pop("_sample_tail", None)
        if not real:
            return original(edge, gray, colors, scale, real)
        if tail is not None:
            _sample_graph(planar, original, [edge, *tail], gray, colors, scale)
        if "_sample_runs" in vars(edge):
            return vars(edge).pop("_sample_runs")
        return original(edge, gray, colors, scale, real)

    planar.trace, planar._sample_edge = traced, sample

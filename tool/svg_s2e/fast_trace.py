"""Compressed walks equivalent to the frozen graph builder, for photo jobs."""
from collections import defaultdict
import ctypes as ct
from pathlib import Path
import subprocess
import warnings

import cv2
import numpy as np

if __package__:
    from .fast_fit import _build
else:
    from fast_fit import _build


def _trace(labels, graph, walk):
    h, w = labels.shape
    stride = w+1
    padded = np.pad(labels, 1)
    y, x = np.nonzero(padded[1:, 1:-1] != padded[:-1, 1:-1])
    horizontal = y*stride + x
    y, x = np.nonzero(padded[1:-1, :-1] != padded[1:-1, 1:])
    starts = np.concatenate((horizontal, y*stride + x)).astype(np.int32)
    n = len(starts)
    if not n or n >= 2**30 or stride*(h+1) >= 2**31:
        return graph.trace(labels)
    ids = np.empty(2*n, np.int32)
    offsets = np.empty(n+1, np.int32)
    anchored = np.empty(n, np.uint8)
    junctions = np.empty(n+1, np.int32)
    count = walk(starts.ctypes.data, n, len(horizontal), stride*(h+1), stride,
                 ids.ctypes.data, offsets.ctypes.data, anchored.ctypes.data, junctions.ctypes.data)
    if count <= 0:
        return graph.trace(labels)
    offsets = offsets[:count+1]
    ids = ids[:offsets[-1]]
    # Labels at the two sides of each oriented first step. Padding denotes
    # the unbounded outside face. Pixel corners have integer coordinates.
    a = ids[offsets[:-1]]
    b = ids[offsets[:-1]+1]
    u, v = np.divmod(np.minimum(a, b), stride)
    horizontal = np.abs(a-b) == 1
    right = padded[u+1, v+horizontal]
    left = padded[u + (~horizontal), v+1]
    forward = a < b
    sides = zip(np.where(forward, right, left).tolist(),
                np.where(forward, left, right).tolist())
    points = np.column_stack((ids % stride, ids // stride)).astype(float)
    edges = []
    outgoing = defaultdict(dict)
    starts = offsets.tolist()
    vertices = ids.tolist()
    for i, (r, l) in enumerate(sides):
        lo, hi = starts[i], starts[i+1]
        edges.append(graph.Edge(r, l, points[lo:hi], bool(anchored[i])))
        start, end = vertices[lo], vertices[hi-1]
        outgoing[start][vertices[lo+1]-start] = i+1
        outgoing[end][vertices[hi-2]-end] = -i-1

    # Clockwise successor at each junction, maintaining original ring order.
    successor = {}
    compass = (1, stride, -1, -stride)
    for turns in outgoing.values():
        refs = [turns[d] for d in compass if d in turns]
        for i, ref in enumerate(refs):
            successor[-ref] = refs[i-1]
    rings = []
    for first in list(successor):
        if first not in successor:
            continue
        ref = first
        refs, pieces = [], []
        while True:
            edge = edges[abs(ref)-1]
            right = edge.right if ref > 0 else edge.left
            if refs and face != right:
                raise ValueError("Face changes along a boundary walk")
            face = right
            refs.append(ref)
            pieces.append(edge.points[:-1] if ref > 0 else edge.points[:0:-1])
            ref = successor.pop(ref)
            if ref == first:
                break
        area = cv2.contourArea(np.vstack(pieces).astype(np.float32), oriented=True)
        rings.append(graph.Ring(face, refs, area))
    # Unanchored cycles have seams but no junctions.
    order = junctions[1:1+junctions[0]].tolist()
    return graph.Graph(edges, rings, {a: list(outgoing[a].values()) for a in order})


def install(planar, graph):
    try:
        lib = ct.CDLL(str(_build(Path(__file__).with_suffix(".cpp"))))
        ptr, i = ct.c_void_p, ct.c_int
        lib.walk_grid.argtypes = [ptr, i, i, i, i, ptr, ptr, ptr, ptr]
    except (OSError, subprocess.SubprocessError, AttributeError) as exc:
        warnings.warn(f"Native graph unavailable, using Python: {exc}", RuntimeWarning)
        return False
    planar.trace = lambda labels: _trace(labels, graph, lib.walk_grid)
    return True

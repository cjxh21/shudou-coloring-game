"""Planar subdivision on pixel corners. Each undirected boundary is stored once.

Coordinates are SVG pixels (y down). Signed edge ids are one-based. The face
on the right of a positive id is traversed clockwise around its exterior and
counterclockwise around a hole. Face 0 is the complement of the canvas.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

from planar_fit import Segment


@dataclass
class Edge:
    right: int
    left: int
    points: np.ndarray
    anchored: bool
    ink: bool = False
    width: float = 0.
    segments: list[Segment] = field(default_factory=list)

    @property
    def closed(self):
        return np.array_equal(self.points[0], self.points[-1])

    def oriented(self, ref):
        if ref > 0:
            return self.segments
        return [s.reverse() for s in reversed(self.segments)]


@dataclass
class Ring:
    face: int
    refs: list[int]
    area: float


@dataclass
class Graph:
    edges: list[Edge]
    rings: list[Ring]
    nodes: dict[int, list[int]]

    def edge(self, ref: int):
        return self.edges[abs(ref)-1]

    def segments(self, ring: Ring):
        return [s for ref in ring.refs for s in self.edge(ref).oriented(ref)]


def trace(labels: np.ndarray) -> Graph:
    """Construct twins and next pointers, compressing degree-two paths."""
    h, w = labels.shape
    stride = w+1
    padded = np.pad(labels, 1)
    neighbors = defaultdict(list)
    faces = {}
    for delta, right, left in (
        (1, padded[1:, 1:-1], padded[:-1, 1:-1]),
        (stride, padded[1:-1, :-1], padded[1:-1, 1:]),
    ):
        y, x = np.nonzero(right != left)
        starts = (y*stride+x).tolist()
        for a, r, l in zip(starts, right[y, x].tolist(), left[y, x].tolist()):
            b = a + delta
            neighbors[a].append(b)
            neighbors[b].append(a)
            faces[a, b], faces[b, a] = r, l

    edges = []
    outgoing = defaultdict(dict)
    nodes = [a for a, ns in neighbors.items() if len(ns) != 2]
    # First trace junction-to-junction chains, then isolated cycles.
    visited = set()
    for a in nodes + list(neighbors):
        for b in neighbors[a]:
            if (a, b) in visited:
                continue
            chain = [a, b]
            prev, cur = a, b
            while True:
                visited.add((prev, cur))
                visited.add((cur, prev))
                if cur == a or len(neighbors[cur]) != 2:
                    break
                c, d = neighbors[cur]
                prev, cur = cur, (d if c == prev else c)
                chain.append(cur)
            v = np.array(chain)
            points = np.column_stack((v % stride, v // stride)).astype(float)
            edges.append(Edge(faces[a, b], faces[b, a], points, len(neighbors[a]) != 2))
            outgoing[a][b-a] = len(edges)
            outgoing[cur][prev-cur] = -len(edges)

    compass = (1, stride, -1, -stride)
    successor = {}
    for turns in outgoing.values():
        refs = [turns[d] for d in compass if d in turns]
        for i, ref in enumerate(refs):
            successor[-ref] = refs[i-1]

    rings = []
    for first in list(successor):
        if first not in successor:
            continue
        ref = first
        refs = []
        parts = []
        while True:
            edge = edges[abs(ref)-1]
            right = edge.right if ref > 0 else edge.left
            if not refs:
                face = right
            elif face != right:
                raise ValueError("Face changes along a boundary walk")
            refs.append(ref)
            parts.append(edge.points[:-1] if ref > 0 else edge.points[:0:-1])
            ref = successor.pop(ref)
            if ref == first:
                break
        area = cv2.contourArea(np.vstack(parts).astype(np.float32), oriented=True)
        rings.append(Ring(face, refs, area))
    return Graph(edges, rings, {a: list(outgoing[a].values()) for a in nodes})

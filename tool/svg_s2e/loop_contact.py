"""Release a false point contact between two visibly separated ink rings."""
from __future__ import annotations

import cv2
import numpy as np

from planar_fit import norm, unit
from planar_graph import Graph, Ring


def _circle(points, area, scale):
    """Validate both radial fit and enclosed area, allowing junction outliers."""
    if len(points) < 20:
        return None
    sample = points
    for _ in range(2):
        origin = sample.mean(axis=0)
        u = sample - origin
        x, y, k = np.linalg.lstsq(
            np.c_[2 * u, np.ones(len(u))], norm(u)**2, rcond=None,
        )[0]
        center = origin + [x, y]
        radius = np.sqrt(max(0., k + x*x + y*y))
        error = abs(norm(points - center) - radius)
        sample = points[error <= np.percentile(error, 85)]
    if (radius < 4 * scale or abs(area / (np.pi * radius**2) - 1) > .10
            or np.median(error) > .25 * scale or error.max() > 4 * scale):
        return None
    return center, radius


def _separated(outer, inner, contact, gray, scale):
    """The shortest segment between circles must cross ink, light, ink."""
    c, r = outer
    d, s = inner
    gap = r - norm(d - c) - s
    axis = unit(d - c)
    end = c + r * axis
    if gap < 2 * scale or norm(end - contact) > 6 * scale:
        return False
    strip = end - np.linspace(0, gap, 17)[:, None] * axis
    values = cv2.remap(gray, (strip[:, None] - .5).astype(np.float32), None,
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
    dark = float(max(values[:4].min(), values[-4:].min()))
    return dark < 90 and np.median(values[6:11]) > dark + 40


def release_contacts(graph: Graph, gray: np.ndarray, scale: float) -> None:
    """Split a pinched face walk into an exterior and its own interior hole."""
    owner = {ref: ring for ring in graph.rings for ref in ring.refs}
    for node, refs in list(graph.nodes.items()):
        if len(refs) != 4:
            continue
        # One direction already bounds a complete hole on the opposite face.
        j = next((k for k in refs if -k in refs and owner[-k].refs == [-k]
                  and owner[-k].area < 0), None)
        if j is None or not graph.edge(j).ink:
            continue
        host, opposite = owner[j], owner[-j]
        if not 0 < host.area < -opposite.area:
            continue
        i = host.refs.index(j)
        a, b = host.refs[i-1], host.refs[(i+1) % len(host.refs)]
        child = owner[-a]
        if child is not owner[-b] or child.area <= 0:
            continue
        # An uninked, single-pixel island can connect the two ink rings
        # through a second vertex. Look through it for the inner circle,
        # preserving the island and both of its original half-edge pairs.
        u, v = a, b
        if (child.area <= 2 * scale**2 and len(child.refs) == 2
                and not graph.edge(a).ink and not graph.edge(b).ink):
            u, v = host.refs[i-2], host.refs[(i+2) % len(host.refs)]
            child = owner[-u]
            if child is not owner[-v] or child.area <= 0:
                continue
        if not graph.edge(u).ink or not graph.edge(v).ink:
            continue
        edge = graph.edge(j)
        outer = _circle(edge.points, -opposite.area, scale)
        inner = _circle(np.vstack([graph.edge(k).points for k in child.refs]),
                        child.area, scale)
        contact = edge.points[[0, -1]].mean(axis=0)
        if not outer or not inner or not _separated(outer, inner, contact, gray, scale):
            continue

        # Preserve every signed edge, including the twin on the adjacent face.
        # The old walk now goes around the hole, with unchanged total area.
        host.refs.pop(i)
        host.area += opposite.area
        owner[j] = Ring(host.face, [j], -opposite.area)
        graph.rings.append(owner[j])
        center, radius = outer
        edge.anchored = False
        edge.points = center + radius * unit(edge.points - center)
        edge.points[[0, -1]] = center + radius * unit(contact - center)
        graph.edge(a).points[-1 if a > 0 else 0] = contact
        graph.edge(b).points[0 if b > 0 else -1] = contact
        if a == b:
            graph.edge(a).anchored = False
            del graph.nodes[node]
        else:
            graph.nodes[node] = [-a, b]

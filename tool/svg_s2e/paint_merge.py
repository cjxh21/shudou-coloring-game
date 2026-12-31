"""Post-process fixed shared-plane SVGs. Never feed the result back into tracing."""
from dataclasses import dataclass
from pathlib import Path
import argparse

import cv2
import numpy as np

if __package__:
    from .paint_topology import Drawing
else:
    from paint_topology import Drawing


@dataclass(frozen=True)
class Policy:
    # Distances in CIE Lab, areas and lengths at 390 CSS px image width.
    local: float
    diameter: float
    palette: float
    pen_fraction: float
    fragment_distance: float = 0


MODES = {
    "palette": Policy(0, 0, 8, 0),
    "balanced": Policy(6, 11, 8, .40),
    "smooth": Policy(9, 15, 11, .70),
    "game": Policy(9, 11, 8, .40, 15),
}
FRAGMENT_AREA = 25


def lab_colors(drawing):
    rgb = [list(bytes.fromhex(el.attrib["fill"][1:])) for el in drawing.nodes.values()]
    lab = cv2.cvtColor(np.float32(rgb)[:, None]/255, cv2.COLOR_RGB2Lab)[:, 0]
    return dict(zip(drawing.nodes, lab))


def weak_lines(drawing, rgb, *, pairs=None):
    """Check faint original strokes along shared borders missed by the pen layer."""
    if rgb is None:
        return set()
    h, w = rgb.shape[:2]
    if (w, h) != tuple(int(drawing.root.attrib[k]) for k in ("width", "height")):
        raise ValueError("Redraw dimensions must match the SVG")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    nearby = cv2.erode(gray, np.ones((3, 3), np.uint8))
    tones = np.uint8([list(bytes.fromhex(el.attrib["fill"][1:])) for el in drawing.nodes.values()])
    value = dict(zip(drawing.nodes, cv2.cvtColor(tones[:, None], cv2.COLOR_RGB2GRAY)[:, 0]))
    barriers = set()
    for i, j in (drawing.shared if pairs is None else pairs):
        edges = drawing.shared[i, j]
        length = drawing.neighbors[i][j]
        # On a tiny, nearly enclosed island a junction can darken almost
        # every sample. Defer to its explicit pen and color contrast instead.
        tiny = min(drawing.area[i], drawing.area[j]) < 4
        if length < 5 or (tiny and length > .85*min(drawing.perimeter[i], drawing.perimeter[j])):
            continue
        low = int(min(value[i], value[j]))
        samples = []
        for edge in edges:
            points = edge.samples()
            for (x, y), (u, v) in zip(points, points[1:]):
                n = max(1, round(max(abs(u-x), abs(v-y))))
                for k in range(n):
                    t = (k+.5)/n
                    a, b = int(x+(u-x)*t), int(y+(v-y)*t)
                    if 0 <= a < w and 0 <= b < h:
                        samples.append(low-int(nearby[b, a]))
        # Ignore isolated dark tips at a junction. Require a persistent trough.
        if samples and (np.median(samples) > 55 or np.percentile(samples, 25) > 17):
            barriers.add((i, j))
    return barriers


def group_faces(d, lab, policy, rgb):
    groups = {i: {i} for i in d.nodes}
    if not policy.local:
        return groups
    # Dark-trough sampling is expensive. A pen-protected pair or a pair
    # outside the maximum group diameter cannot ever be joined, even via
    # another face. Keep every other pair, not just direct candidates.
    possible = []
    diameter = max(policy.diameter, policy.fragment_distance)
    forbidden = {i: set() for i in d.nodes}
    candidates = []
    for i, j in d.shared:
        length = d.neighbors[i][j]
        distance = np.linalg.norm(lab[i]-lab[j])
        tiny = min(d.area[i], d.area[j])
        fraction = length / max(length, min(d.perimeter[i], d.perimeter[j]))
        limit = policy.local + 3 * max(0, 1-tiny/50) + 2*max(0, fraction-.45)
        if d.pen[i, j] >= policy.pen_fraction*length or distance > diameter:
            forbidden[i].add(j)
            forbidden[j].add(i)
            continue
        possible.append((i, j))
        if policy.fragment_distance:
            # A narrow fleck against a broad field can tolerate a larger
            # color step. Use its own perimeter, not that of its neighbor.
            # 2A/P estimates thickness at a common 390px display width.
            small, large = (i, j) if d.area[i] <= d.area[j] else (j, i)
            perimeter = d.perimeter[small]
            # Long, low-compactness shapes can be drawn strokes (window
            # bars, stems). Do not give them the small-area bonus.
            if perimeter >= 30 and perimeter**2 > 6 * 4*np.pi*tiny:
                limit = policy.local
            elif (tiny < FRAGMENT_AREA and 2*tiny / perimeter < 2
                  and d.area[large] >= 2*tiny and length >= .2*perimeter):
                limit = policy.fragment_distance
        if distance <= limit and (fraction >= .08 or length >= 3):
            candidates.append((distance / limit - .22*fraction, i, j))

    for i, j in weak_lines(d, rgb, pairs=possible):
        forbidden[i].add(j)
        forbidden[j].add(i)

    # Work in original colors. A common palette entry alone never joins faces.
    # A-B and B-C can each be close while A-C is not. Check the whole union.
    def compatible(u, v):
        # A speck should never bridge two visually distinct large fields.
        limit = policy.diameter
        if policy.fragment_distance and min(d.area[u], d.area[v]) < FRAGMENT_AREA:
            limit = policy.fragment_distance
        return np.linalg.norm(lab[u]-lab[v]) <= limit

    owner = {i: i for i in groups}
    for _, i, j in sorted(candidates):
        a, b = owner[i], owner[j]
        if a == b:
            continue
        if d.area[a] < d.area[b]:
            a, b = b, a
        if any(forbidden[v] & groups[a] for v in groups[b]):
            continue
        if any(not compatible(u, v) for u in groups[a] for v in groups[b]):
            continue
        for u in groups[b]:
            owner[u] = a
        groups[a].update(groups.pop(b))
    return groups


def palette(d, lab, groups, radius):
    """Weighted farthest-first cover, followed by a bounded source-color medoid."""
    ids = sorted(groups)
    areas, centers, sources = [], [], []
    for i in ids:
        members = sorted(groups[i])
        w = np.array([d.area[j] for j in members])
        values = np.array([lab[j] for j in members])
        mean = np.average(values, axis=0, weights=w)
        k = int(np.argmin(np.linalg.norm(values-mean, axis=1)))
        areas.append(w.sum())
        centers.append(values[k])
        sources.append(d.nodes[members[k]].get("fill"))
    values, weights = np.array(centers), np.array(areas)
    selected = []
    nearest = np.full(len(ids), np.inf)
    labels = np.zeros(len(ids), dtype=int)
    k = int(weights.argmax())
    while True:
        dist = np.linalg.norm(values-values[k], axis=1)
        labels[dist < nearest] = len(selected)
        nearest = np.minimum(nearest, dist)
        selected.append(k)
        if nearest.max() <= radius:
            break
        # Very small but chromatically unique accents can still win a slot.
        k = int(np.argmax(np.where(nearest > radius, nearest * np.sqrt(weights+1), 0)))
    result = {}
    for label, seed in enumerate(selected):
        members = np.where(labels == label)[0]
        cluster = values[members]
        mean = np.average(cluster, axis=0, weights=weights[members])
        k = members[np.argmin(np.linalg.norm(cluster-mean, axis=1))]
        if np.max(np.linalg.norm(cluster-values[k], axis=1)) > radius:
            k = seed
        for j in members:
            result[ids[j]] = sources[k]
    return result


def merged_faces(drawing, mode="balanced", rgb=None):
    """Finalize geometry without committing to any particular palette size."""
    policy = MODES[mode]
    if not drawing.nodes:
        return {}, {}
    lab = lab_colors(drawing)
    groups = group_faces(drawing, lab, policy, rgb)
    while len(groups) < len(drawing.nodes):
        colors = {i: drawing.nodes[i].get("fill") for i in groups}
        svg = drawing.export(groups, colors)
        conflicts = drawing.conflicts(groups, svg)
        if not conflicts:
            break
        for i in conflicts:
            for j in groups.pop(i):
                groups[j] = {j}
    return lab, groups


def simplify(drawing, mode="balanced", rgb=None):
    lab, groups = merged_faces(drawing, mode, rgb)
    colors = palette(drawing, lab, groups, MODES[mode].palette) if groups else {}
    return drawing.export(groups, colors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--redraw", type=Path)
    parser.add_argument("--mode", choices=MODES, default="balanced")
    args = parser.parse_args()
    image = None
    if args.redraw:
        from PIL import Image
        with Image.open(args.redraw) as png:
            image = np.asarray(png.convert("RGB"))
    if args.source.resolve() == args.output.resolve() or (
            args.redraw and args.redraw.resolve() == args.output.resolve()):
        parser.error("Use a separate output path")
    args.output.write_text(simplify(Drawing(args.source.read_bytes()), args.mode, image), encoding="utf-8")

"""Offline adjacent-region simplification for already segmented flat artwork."""
from math import dist, sqrt

import cv2
import numpy as np

from . import fidelity_partition as fp, flat_partition as flat, paint_level


def _lab(rgb):
    return cv2.cvtColor(rgb[:, None].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)[:, 0]


def _compact(parent, labels):
    while not np.array_equal(parent, parent[parent]):
        parent = parent[parent]
    roots, index = np.unique(parent, return_inverse=True)
    return index.astype(np.int32)[labels], roots


def _transition(center, a, b):
    """A thin, intermediate tone should be explainable by its two neighbors."""
    delta = b - a
    span = float(delta @ delta)
    if span < 32**2:
        return False
    t = float((center - a) @ delta) / span
    if not .06 < t < .94:
        return False
    residual = center - a - t * delta
    return residual @ residual <= 6**2 + .0064 * span


def local(rgb, labels):
    """Remove weak internal steps relative to the contrast around the smaller face."""
    area = np.bincount(labels.ravel())
    lab = _lab(fp._means(rgb, labels)).astype(np.float64)
    parent = np.arange(len(area), dtype=np.int32)
    links = [{} for _ in area]
    for a, b, side in flat.coedges(labels):
        links[a][b] = links[b][a] = side

    def join(a, b):
        total = area[a] + area[b]
        lab[b] += (lab[a] - lab[b]) * (area[a] / total)
        area[a], area[b] = 0, total
        parent[a] = b
        for c, length in links[a].items():
            del links[c][a]
            if c != b:
                links[c][b] = links[b][c] = length + links[b].get(c, 0)
        links[a].clear()

    # Grow from the smallest faces first. Recompute the shared sides and mean
    # after every join, so a long gradient cannot walk across a hard edge.
    for step in (.72, 1.):
        for a in np.argsort(area, kind="stable").tolist():
            if not links[a]:
                continue
            neighbors = links[a]
            perimeter = sum(neighbors.values())
            radius = 2 * area[a] / perimeter
            # A one-pixel band can be long. Its area alone says very little.
            small = min(1., 4 / sqrt(area[a]), 1.6 / radius)
            distances = {b: dist(lab[a], lab[b]) for b in neighbors}
            # Only contacts long enough to be genuine flanks may set the
            # reference contrast. At most eight sides can qualify.
            flanks = [c for c in neighbors if neighbors[c] >= .12 * perimeter]
            candidates = []
            for b, length in neighbors.items():
                if area[b] < area[a]:
                    continue
                share = length / perimeter
                d = distances[b]
                if (share < .12 and length < 8) or d > 34:
                    continue
                contrast = max((distances[c] for c in flanks if c != b), default=0.)
                tolerance = 3.5 + small * (7 + .20 * min(contrast, 64))
                # A light, low-chroma island can touch both a dark stroke and
                # a bright, more saturated surface. Do not erase the accent.
                # Edge mixing often makes the white *darker* than its other
                # neighbor. Test neutrality on either side, not brightness rank.
                ca, cb = np.hypot(*lab[a, 1:]), np.hypot(*lab[b, 1:])
                accent = ((lab[a, 0] >= 72 and ca <= 14 and cb > ca + 8)
                          or (lab[b, 0] >= 72 and cb <= 14 and ca > cb + 8))
                if accent:
                    tolerance = min(tolerance, 9.)
                elif (radius <= 1.5 and share >= .20 and d > tolerance and
                      any(c != b and neighbors[c] >= .20 * perimeter and
                          _transition(lab[a], lab[b], lab[c]) for c in flanks)):
                    tolerance = min(34., max(tolerance, .75 * contrast))
                if d <= step * tolerance:
                    candidates.append((d - 5 * share, b))
            if candidates:
                join(a, min(candidates)[1])
    merged, _ = _compact(parent, labels)
    return merged, fp._pigments(rgb, merged)


def palette(labels, colors, budget=64):
    """Select shared swatches, then erase only common sides of equal swatches."""
    if type(budget) is not int or not 1 <= budget <= paint_level.GAME_MAX_COLORS:
        raise ValueError("Invalid color budget")
    areas = np.bincount(labels.ravel())[1:]
    # Chroma compression alone can collapse saturated accents with visibly
    # different channel values. Keep a small RGB term in the distance.
    values = np.column_stack((flat.adjust(_lab(colors[1:])), .25 * colors[1:]))
    seeds, mapped = paint_level._quantize(values, areas, budget, 4.5)
    projected = colors.copy()
    # Favor the area-weighted color of each bin, retaining some of the
    # representative swatch so dark and light accents do not wash out.
    weight = np.bincount(mapped, weights=areas)[1:, None]
    means = np.column_stack([np.bincount(mapped, weights=areas * c)[1:]
                             for c in colors[1:].T]) / weight
    swatches = np.rint(.65 * means + .35 * colors[1 + seeds]).astype(np.uint8)
    projected[1:] = swatches[mapped - 1]
    parent = np.arange(len(colors), dtype=np.int32)
    for a, b, _ in flat.coedges(labels):
        if np.array_equal(projected[a], projected[b]):
            while parent[a] != a:
                a = parent[a]
            while parent[b] != b:
                b = parent[b]
            parent[max(a, b)] = min(a, b)
    merged, roots = _compact(parent, labels)
    return merged, projected[roots]

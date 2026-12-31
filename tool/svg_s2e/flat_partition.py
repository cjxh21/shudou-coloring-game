"""Segment flat RGB artwork into edge-connected, numbered paint regions."""

from collections import Counter

import cv2
import numpy as np

from . import flat_native, paint_level as paint


# Bound the temporary Lab buffers, region graph and relaxation work per upload.
MAX_PIXELS = 5_000_000
MAX_CORES = 8192
MAX_VISITS = 160_000_000  # Keep in sync with grow() in flat_kernel.cpp.


def partition(rgb, budget=48):
    """Return positive int32 labels and a uint8 RGB table indexed by label."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected a uint8 RGB image")
    h, w = rgb.shape[:2]
    if not min(h, w) or max(h, w) > 8192 or h*w > MAX_PIXELS:
        raise ValueError("Unsupported flat artwork dimensions")
    if type(budget) is not int or not 1 <= budget <= paint.GAME_MAX_COLORS:
        raise ValueError(f"Expected a palette size between 1 and {paint.GAME_MAX_COLORS}")
    rgb = np.ascontiguousarray(rgb)
    if h*w < 18 and np.all(rgb == rgb[0, 0]):
        return np.ones((h, w), np.int32), np.array([[0, 0, 0], rgb[0, 0]], np.uint8)
    labels, seeds = label_cores(rgb)
    colors = pigments(rgb, labels, seeds)
    return simplify(labels, colors, budget)


def _stable(lab, grad):
    # Both sides of each transition are uncertain. Also test a wider baseline
    # so several small steps cannot readily connect two unrelated plateaus.
    stable = np.ones(lab.shape[:2], bool)
    for a, b in [(np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])]:
        delta = lab[a] - lab[b]
        close = np.sqrt(np.einsum("...k,...k->...", delta, delta)) < grad
        stable[a] &= close
        stable[b] &= close
    blurred = cv2.GaussianBlur(lab, (5, 5), 1.)
    # Preserve the prototype's periodic gradient sample for stable region IDs.
    # The opposite margin can suppress cores within three pixels of the edge.
    # Connectivity and propagation below never wrap across the canvas.
    for axis in (1, 0):
        delta = np.roll(blurred, -3, axis) - np.roll(blurred, 3, axis)
        stable &= np.sqrt(np.einsum("...k,...k->...", delta, delta)) * .55 < grad
    return stable


def _components(mask, minimum):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    keep = np.flatnonzero(stats[1:, -1] >= minimum) + 1
    if len(keep) > MAX_CORES:
        raise ValueError("Too many independent flat color cores")
    return labels, stats, keep


def _plateaus(lab, grad, minimum):
    ids, stats, keep = _components(_stable(lab, grad), minimum)
    count = len(keep)
    rank = np.zeros(len(stats), np.int32)
    rank[keep] = np.arange(1, count + 1)
    seeds = rank[ids]

    # Split large plateaus joined by a soft transition. Choose the channel with
    # the widest central range, keeping substantial cores on either side.
    def split(sub, sample, k, depth):
        nonlocal count
        inside = sub == k
        points = sample[inside]
        lo, hi = np.percentile(points, [4, 96], axis=0)
        axis = int(np.argmax(hi - lo))
        span = hi[axis] - lo[axis]
        if span < 7.25:
            return
        values = ((points[:, axis] - lo[axis]) * 200 / span + 24).clip(0, 255)
        threshold, _ = cv2.threshold(values.astype(np.uint8), 0, 255, cv2.THRESH_OTSU)
        low = sample[:, :, axis] <= ((threshold - 24) * span / 200 + lo[axis])
        sub[inside] = 0
        for half in (low, ~low):
            pieces, boxes, selected = _components(inside & half, minimum)
            for j in selected:
                x, y, w, h, size = boxes[j]
                roi = np.s_[y:y+h, x:x+w]
                count += 1
                if count > MAX_CORES * 4:
                    raise ValueError("Too many flat color subdivisions")
                sub[roi][pieces[roi] == j] = count
                if size >= 280 and depth < 3:
                    split(sub[roi], sample[roi], count, depth + 1)

    for old in keep[stats[keep, -1] >= 280]:
        x, y, w, h, _ = stats[old]
        roi = np.s_[y:y+h, x:x+w]
        split(seeds[roi], lab[roi], rank[old], 0)
    present = np.bincount(seeds.ravel()) > 0
    present[0] = False
    return present.cumsum(dtype=np.int32)[seeds]


def _islands(seeds, light):
    # Glints and dark recesses can be too narrow to have a stable core.
    # Do not bridge distinct cores even when both intersect one island.
    count = int(seeds.max())
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    for bright in (True, False):
        if bright:
            mask = (light > 82) & (cv2.morphologyEx(light, cv2.MORPH_TOPHAT, kernel) > 32)
        else:
            mask = (light < 52) & (cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, kernel) > 29)
        ids, stats, keep = _components(mask, 3 if bright else 7)
        for i in keep:
            x, y, w, h, _ = stats[i]
            roi = np.s_[y:y+h, x:x+w]
            island = ids[roi] == i
            current = seeds[roi][island]
            label = current.max()
            if not label:
                count += 1
                label = count
            elif np.any((current != 0) & (current != label)):
                continue
            seeds[roi][island] = label
    if count > MAX_CORES:
        raise ValueError("Too many independent flat color cores")
    if not count:
        raise ValueError("No stable fill colors")


def label_cores(rgb, grad=1.6, minimum=18):
    smooth = cv2.bilateralFilter(rgb, 11, 16, 4)
    lab = cv2.cvtColor(smooth.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    seeds = _plateaus(lab, grad, minimum)
    _islands(seeds, lab[:, :, 0])
    return _grow(lab, seeds), seeds


def _grow(lab, seeds):
    # Four true sides, with a one-pixel sentinel rim. Keep the same neighbor
    # order for tied paths in both implementations.
    step = seeds.shape[1] + 2
    todo = np.flatnonzero(np.pad(seeds == 0, 1)).astype(np.int32)
    if not len(todo):
        return seeds.copy()
    offsets = np.array((-1, 1, -step, step), np.int32)
    colors = np.pad(lab, ((1, 1), (1, 1), (0, 0)), mode="edge").reshape(-1, 3)
    weight = np.empty((len(todo), 4), np.float32)
    # Bound the scratch space for RGB triples even if most pixels lack cores.
    for start in range(0, len(todo), 8192):
        block = slice(start, start + 8192)
        p = todo[block, None]
        delta = np.take(colors, p, axis=0) - np.take(colors, p + offsets, axis=0)
        weight[block] = .65 + np.einsum("...k,...k->...", delta, delta)**.67
    del colors

    codes = np.pad(seeds, 1).ravel()
    lib = flat_native.kernel()
    if lib is not None:
        status = lib.grow(codes, len(codes), step, todo, weight, len(todo))
        if status == -2:
            raise ValueError("Flat artwork exceeds propagation limit")
        if status:
            codes = np.pad(seeds, 1).ravel()
            lib = None
    if lib is None:
        _grow_numpy(codes, todo, todo[:, None] + offsets, weight)
    labels = codes.reshape(-1, step)[1:-1, 1:-1].copy()
    if labels.min() == 0:
        raise ValueError("Incomplete color propagation")
    return labels


def _grow_numpy(codes, todo, near, weight):
    cost = np.full(len(codes), np.inf, np.float32)
    cost[codes != 0] = 0.
    work = 0
    while len(todo):
        work += len(todo)
        if work > MAX_VISITS:
            raise ValueError("Flat artwork exceeds propagation limit")
        costs = cost[near] + weight
        j = costs.argmin(axis=1)
        rows = np.arange(len(todo))
        best = costs[rows, j]
        take = best < cost[todo]
        if not take.any():
            break
        cost[todo[take]] = best[take]
        codes[todo[take]] = codes[near[rows[take], j[take]]]
        # Positive edge costs let us retire vertices below the next wave.
        remaining = best >= best[take].min()
        if not remaining.all():
            todo, near, weight = todo[remaining], near[remaining], weight[remaining]


def pigments(rgb, labels, seeds):
    # Per-core channel histograms avoid sorting the image. Average the two
    # middle samples and round to even, just like median(...).round().
    result = np.zeros((int(labels.max()) + 1, 3), np.uint8)
    base = seeds.ravel() * 256
    for i, channel in enumerate(rgb.reshape(-1, 3).T):
        counts = np.bincount(base + channel, minlength=256 * len(result)).reshape(-1, 256)
        counts.cumsum(axis=1, out=counts)
        n = counts[:, -1:]
        lo = (counts > (n - 1) // 2).argmax(axis=1)
        hi = (counts > n // 2).argmax(axis=1)
        result[1:, i] = np.rint((lo[1:] + hi[1:]) / 2)
    return result


def coedges(labels):
    n = int(labels.max()) + 1
    edges = []
    for u, v in [(labels[:, 1:], labels[:, :-1]), (labels[1:, :], labels[:-1, :])]:
        m = u != v
        a, b = u[m], v[m]
        edges.append(np.minimum(a, b) * n + np.maximum(a, b))
    pair, length = np.unique(np.concatenate(edges), return_counts=True)
    return list(zip((pair // n).tolist(), (pair % n).tolist(), length.tolist()))


def simplify(labels, colors, budget=48, threshold=4.5, speck=230):
    weights = np.bincount(labels.ravel())
    lab = cv2.cvtColor(colors[:, None].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)[:, 0]
    perceptual = adjust(lab)
    edge = coedges(labels)
    links = [Counter() for _ in weights]
    for a, b, length in edge:
        links[a][b] += length
        links[b][a] += length
    parent = list(range(len(weights)))

    def owner(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def join(a, b):
        parent[a] = b
        weights[b] += weights[a]
        weights[a] = 0
        for j, length in links[a].items():
            del links[j][a]
            if j != b:
                links[b][j] += length
                links[j][b] += length
        links[a].clear()

    # Merge weak flecks only if a similar neighbor shares enough boundary.
    # Small but contrasting marks such as eye highlights remain independent.
    for a in np.argsort(weights).tolist():
        if not links[a] or not weights[a]:
            continue
        w = weights[a]
        candidates = []
        perimeter = sum(links[a].values())
        limit = threshold + (32 if w < speck*.28 else 11 if w < speck else 3 if w < speck*2 else 0)
        for b, length in links[a].items():
            if weights[b] < w:
                continue
            distance = float(np.linalg.norm(perceptual[a] - perceptual[b]))
            fraction = length / perimeter
            if distance < limit and (fraction >= .12 or length > 12):
                candidates.append((distance - fraction*5, b))
        if candidates:
            join(a, min(candidates)[1])

    visible = np.flatnonzero(weights)
    seeds, mapped = paint._quantize(perceptual[visible], weights[visible], budget, threshold)
    palette = np.zeros_like(colors)
    palette[visible] = colors[visible[seeds[mapped - 1]]]
    # Collapse equal swatches only through an actual shared edge.
    for i, j, _ in edge:
        a, b = owner(i), owner(j)
        if a != b and np.array_equal(palette[a], palette[b]):
            if weights[a] > weights[b]:
                a, b = b, a
            join(a, b)
    roots = np.array([owner(i) for i in range(len(parent))], dtype=np.int32)
    ids, compact = np.unique(roots, return_inverse=True)
    return compact.astype(np.int32)[labels], palette[ids]


def adjust(lab):
    # Compress very saturated palettes and preserve differences in highlights
    # and dark fields that share a hue.
    pts = lab.copy()
    light = lab[:, 0]
    pts[:, 0] = light*1.05 + 1.65*np.minimum(light, 13) + .9*np.maximum(light - 84, 0)
    pts[:, 1:] *= np.maximum(.65, 1.2 - .008*np.linalg.norm(lab[:, 1:], axis=1))[:, None]
    return pts

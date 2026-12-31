"""Offline experiment. Simplify quantized flat regions before fitting shared edges."""
from collections import Counter, defaultdict

import cv2
import numpy as np

from . import flat_partition, paint_level


def temperature(heat, shape):
    h, w = shape
    if heat.ndim != 3 or heat.shape[2] != 3 or heat.dtype != np.uint8:
        raise ValueError("Expected a heat map in RGB")
    if abs(heat.shape[1] * h / (heat.shape[0] * w) - 1) > .08:
        raise ValueError("Heat map and artwork are not aligned")
    heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
    hue, sat, val = cv2.split(cv2.cvtColor(heat, cv2.COLOR_RGB2HSV))
    # Normalize the cool-to-warm ramp. Unreadable pixels get protection too.
    temp = np.clip((104. - np.where(hue > 150, 180-hue, hue).astype(np.float32)) / 80, 0., 1.)
    temp[(sat < 65) | (val < 32)] = 1
    return temp


def _importance(temp, labels, weights, scale):
    radius = round(1.5 / scale)
    nearby = cv2.dilate(temp, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2*radius + 1, 2*radius + 1)))
    mean = np.bincount(labels.ravel(), temp.ravel()) / np.maximum(1, weights)
    peak = np.zeros(len(weights), np.float32)
    np.maximum.at(peak, labels, nearby)
    return np.maximum(mean, .85 * peak)


def _neighbors(points, side=48):
    """A centered, fixed screen-size window per provisional interior anchor."""
    buckets = defaultdict(list)
    cell = side / 2
    for i, (x, y) in enumerate(points):
        if i:
            buckets[int(x // cell), int(y // cell)].append(i)
    for i, (x, y) in enumerate(points):
        if not i:
            yield []
            continue
        a, b = int(x // cell), int(y // cell)
        yield [j for u in range(a-1, a+2) for v in range(b-1, b+2)
               for j in buckets.get((u, v), ())
               if abs(points[j, 0] - x) <= cell and abs(points[j, 1] - y) <= cell]


def merge(labels, colors, heat, *, rgb=None, protect_hot=False, texture_only=False):
    """Return positive labels, unchanged swatches and an audit of real joins.

    Sources can only join a larger neighbor. A survivor's pigment is fixed,
    so no chain of weak links can recolor a region beyond its initial limit.
    After palette coalescing, protect_hot freezes entire warm faces, including
    their footprint. Recovery from RGB would break that guarantee.
    """
    if texture_only and not protect_hot:
        raise ValueError("Dense texture merging requires hot protection")
    if protect_hot and (heat is None or rgb is not None):
        raise ValueError("Hot protection requires a heat map and no RGB recovery")
    h, w = labels.shape
    scale = 374 / w
    n = len(colors)
    count = np.bincount(labels.ravel(), minlength=n)
    if count[0] or len(count) != n or not np.all(count[1:]):
        raise ValueError("Expected dense positive flat labels")
    area = count * scale**2
    temp = temperature(heat, labels.shape) if heat is not None else np.zeros(labels.shape, np.float32)
    warmth = _importance(temp, labels, count, scale)
    lab = cv2.cvtColor(colors[:, None].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)[:, 0]
    spots = paint_level._interiors(labels, w, h, n) * scale
    points = spots[:, :2]
    edges = flat_partition.coedges(labels)
    links = [Counter() for _ in count]
    for a, b, length in edges:
        links[a][b] = links[b][a] = length
    perimeter = np.array([sum(row.values()) * scale for row in links])
    swatch = list(map(bytes, colors))
    # A cold ring around a warm island must not turn into the island's
    # color, even by joining an unrelated face on its other side.
    forbidden = defaultdict(set)
    if protect_hot:
        for i in np.flatnonzero(warmth >= .78):
            for j in links[i]:
                if swatch[i] == swatch[j]:
                    raise ValueError("Coalesce adjacent equal swatches before protecting heat")
                forbidden[j].add(swatch[i])
    remaining = Counter(swatch[1:])
    owner = np.arange(n, dtype=np.int32)
    fixed = set()
    audit = Counter()

    def absorb(i, j, kind):
        if i in fixed or remaining[swatch[i]] <= 1 or owner[j] != j:
            return
        if protect_hot and swatch[j] in forbidden[i]:
            return
        owner[i] = j
        fixed.add(j)
        remaining[swatch[i]] -= 1
        audit[kind] += 1

    # Rows of small perforations can have maximal contrast. Require many
    # similar isolated marks inside the same face. Keep a spaced subset.
    host = np.zeros(n, np.int32)
    for i, row in enumerate(links):
        if len(row) == 1 and area[i] < 12 and perimeter[i] <= 20:
            parent = next(iter(row))
            if area[parent] > 50 * area[i]:
                host[i] = parent
    # A spot on a dense cluster's edge sees only half the cluster in its
    # own window. Also consider the densest nearby window containing it.
    windows = list(_neighbors(points))
    counts = np.array(list(map(len, windows)))
    density = counts.copy()
    repeats = {}
    for i, near in enumerate(windows):
        if not near:
            continue
        density[i] = max(counts[i], round(.8 * counts[near].max()))
        if texture_only or not host[i] or density[i] < 10 or warmth[i] >= .72:
            continue
        alike = [j for j in near if host[j] == host[i]
                 and .5 <= area[j] / area[i] <= 2
                 and .65 <= perimeter[j] / perimeter[i] <= 1.55
                 and np.linalg.norm(lab[j] - lab[i]) < 20]
        if len(alike) >= 6:
            repeats[i] = alike
    for i in sorted(repeats, key=lambda a: (-spots[a,2], -area[a], a)):
        # Less thinning towards the warm edge of a subject.
        gap = 14 - 6 * warmth[i]
        if any(j in fixed and np.linalg.norm(points[i]-points[j]) < gap
               for j in repeats[i]):
            absorb(i, int(host[i]), "repetition")
        else:
            fixed.add(i)

    # For ordinary patches, raise the tolerance only with local crowding
    # and only as far as the map permits. Protect long contours and accents.
    for i in np.argsort(-area, kind="stable"):
        if not i or i in fixed or owner[i] != i or warmth[i] >= .78 or density[i] < 8:
            continue
        pressure = min(1., (density[i] - 4) / 14) * (1 - (warmth[i] / .78)**2)
        if area[i] > 18 + 90*pressure or perimeter[i] > 32 + 55*pressure:
            continue
        limit = 7 + 16*pressure + 5*max(0., 1 - area[i]/20)
        if texture_only:
            # In a mesh, crossings break the background into several hosts.
            # Require many small, similarly colored marks in this window,
            # then permit a larger contrast only for short, compact pieces.
            if density[i] < 48 or area[i] > 9 or perimeter[i] > 18:
                continue
            near = windows[i]
            similar = ((area[near] <= 12) & (warmth[near] < .78) &
                       (np.linalg.norm(lab[near] - lab[i], axis=1) <= 18))
            if np.count_nonzero(similar) < 6:
                continue
            limit += 42 * pressure * min(1., (density[i] - 48) / 80)
        choices = []
        for j, length in links[i].items():
            if area[j] < area[i] or owner[j] != j:
                continue
            if protect_hot and swatch[j] in forbidden[i]:
                continue
            fraction = length * scale / perimeter[i]
            distance = float(np.linalg.norm(lab[i] - lab[j]))
            if fraction >= .15 and distance <= limit:
                choices.append((distance - 6*fraction, j))
        if choices:
            absorb(i, min(choices)[1], "texture" if texture_only else "nearColor")

    # A newly recolored patch can touch another patch of the same color.
    # Fuse via physical sides only. Corner contacts stay independent.
    def root(i):
        while owner[i] != i:
            owner[i] = owner[owner[i]]
            i = owner[i]
        return i

    for i, j, _ in edges:
        a, b = root(i), root(j)
        if a != b and swatch[a] == swatch[b]:
            owner[max(a,b)] = min(a,b)
            audit["sameColor"] += 1
    roots = np.array([root(i) for i in range(n)], dtype=np.int32)
    ids, compact = np.unique(roots, return_inverse=True)
    changed = np.any(colors[roots] != colors, axis=1)
    audit["changedPixels"] = int(count[changed].sum())
    merged = compact.astype(np.int32)[labels]
    inks = colors[ids]
    if protect_hot:
        hot = warmth >= .78
        sizes = np.bincount(merged.ravel())
        if np.any(roots[hot] != np.flatnonzero(hot)) or np.any(sizes[compact[hot]] != count[hot]):
            raise ValueError("Protected face changed")
        audit["protected"] = int(hot.sum())
    if rgb is not None:
        merged, inks, details = _recover(rgb, merged, inks, temp, scale)
        audit["recovered"] = details
    return merged, inks, dict(audit)


def _recover(rgb, labels, colors, temp, scale):
    """Check hot faces against the redraw for small bright/dark details
    already lost to the first quantization. Never add a new palette color.
    """
    smooth = cv2.bilateralFilter(rgb, 5, 14, 2)
    source = cv2.cvtColor(smooth.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    lab = cv2.cvtColor(colors[:, None].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)[:, 0]
    diff = source[:, :, 0] - lab[labels, 0]
    candidates = []
    # A highlight abutting a skin or fur edge can disappear into its halo
    # if detected only through the wider contrast residual.
    light = source[:, :, 0]
    neutral = np.linalg.norm(source[:, :, 1:], axis=2) < 20
    glint = (light > 71) & neutral & (light - cv2.erode(light, np.ones((7,7), np.uint8)) > 36)
    for bright, mask in ((True, glint), (False, diff < -15), (False, diff > 15)):
        mask = ((temp >= .78) & mask).astype(np.uint8)
        _, pieces, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for idx in np.flatnonzero((stats[:, -1] >= 6) &
                                  (stats[:, -1] * scale**2 <= (5 if bright else 90))):
            if not idx:
                continue
            x, y, w, h, size = stats[idx]
            if min(w, h) < 2 or size < .2 * w*h:
                continue
            roi = np.s_[y:y+h, x:x+w]
            patch = pieces[roi] == idx
            samples = source[roi][patch]
            old = labels[roi][patch]
            new = 1 + np.linalg.norm(lab[1:] - np.median(samples, axis=0), axis=1).argmin()
            gain = (np.linalg.norm(samples - lab[old], axis=1) -
                    np.linalg.norm(samples - lab[new], axis=1))
            mean = float(gain.mean())
            if bright:
                if samples[:, 0].max() < 85 or mean < 12:
                    continue
            elif mean < 19 or (size*scale**2 < 3 and mean < 38):
                continue
            if np.mean(gain > 0) < .95:
                continue
            # A narrow halo beside an existing silhouette is commonly antialiasing.
            if size < 2 * max(w, h) and mean < 30:
                continue
            candidates.append((mean * size**.3 + 100*bright, x, y, patch, new))

    result = labels.copy()
    ink = list(colors)
    kept = []
    for _, x, y, patch, new in sorted(candidates, key=lambda c: -c[0]):
        h, w = patch.shape
        center = np.array([x+w/2, y+h/2]) * scale
        if sum(np.max(np.abs(p-center)) <= 20 for p in kept) >= 3:
            continue
        roi = np.s_[max(y-1,0):y+h+1, max(x-1,0):x+w+1]
        local = result[roi]
        take = np.zeros_like(local, np.uint8)
        take[int(y>0):int(y>0)+h, int(x>0):int(x>0)+w] = patch
        ring = cv2.dilate(take, cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))) > take
        match = [a for a in np.unique(local[ring]) if np.array_equal(ink[a], colors[new])]
        if len(match) > 1:
            continue
        take = take.astype(bool)
        if np.any(local[take] != labels[roi][take]):
            continue
        # Require the original regions to stay connected through the rim.
        if any(cv2.connectedComponents(np.uint8((local == k) & ~take), connectivity=4)[0] != 2
               for k in np.unique(local[take])):
            continue
        if match:
            local[take] = match[0]
        else:
            local[take] = len(ink)
            ink.append(colors[new])
        kept.append(center)
    return result, np.asarray(ink), len(kept)

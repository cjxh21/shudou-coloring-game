"""Small closed silhouettes and boundaries between similar solid pigments."""
from __future__ import annotations

import cv2
import numpy as np

from planar_fit import Segment, norm


def separate_tones(pixels, mask, scale):
    """Split a connected low-gradient plateau only for two supported colors.

    JPEG and antialiasing scatter point samples. Compare eroded interior
    medians, require a bimodal distribution with low within-mode variance
    and a short, coherent interface. Reject gradients and textured patches.
    """
    if len(pixels) < 240*scale**2 or len(pixels) < 200:
        return None
    sample = pixels[::max(1, len(pixels)//700)]
    low, high = np.percentile(sample, [10, 90], axis=0)
    if max(high-low) < 9:
        return None
    radius = max(1, round(scale))
    inner = cv2.erode(mask.astype(np.uint8), np.ones((2*radius+1,)*2, np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)[mask] > 0
    area = max(64, round(40*scale**2))
    if inner.sum() < 2*area:
        return None
    core = pixels[inner].astype(np.float32)
    sample = core[::max(1, len(core)//1600)]
    low, high = np.percentile(sample, [10, 90], axis=0)
    axis = int(np.argmax(high-low))
    if high[axis]-low[axis] < 9:
        return None
    group = sample[:, axis] >= (low[axis]+high[axis])*.5
    for _ in range(3):
        if min(group.sum(), (~group).sum()) < len(sample)*.075:
            return None
        a = np.median(sample[~group], axis=0)
        b = np.median(sample[group], axis=0)
        vector = b-a
        if np.max(abs(vector)) < 8 or np.linalg.norm(vector) < 12:
            return None
        center = (a+b)*.5
        score = ((sample-center)@vector)/(vector@vector)
        group = score > 0
    if np.mean(abs(abs(score)-.5) > .3) > .08:
        return None
    # Reject random noise islands. Both sides need a connected core.
    zone = np.zeros(mask.shape, np.uint8)
    zone[mask] = ((((pixels-center)@vector) > 0).astype(np.uint8)+1)*inner
    for k in (1, 2):
        tile = cv2.medianBlur((zone == k).astype(np.uint8), 3)
        tile[~mask] = 0
        _, labels, stats, _ = cv2.connectedComponentsWithStats(tile, connectivity=4)
        count = stats[1:, cv2.CC_STAT_AREA]
        if not len(count) or count.max() < area or count.max() < .95*count.sum():
            return None
        zone[zone == k] = 0
        zone[labels == count.argmax()+1] = k
    return zone, a.round().astype(int), b.round().astype(int)


def seed_pockets(rgb, seeds, colors, ink, scale):
    """Recover thin color visible only through antialiasing between black pens."""
    peak = rgb.max(axis=2)
    n, ids, boxes, _ = cv2.connectedComponentsWithStats(np.uint8(peak > 37), connectivity=8)
    occupied = np.bincount(ids[seeds > 0], minlength=n)
    for i in np.flatnonzero((occupied == 0) & (boxes[:, 4] >= round(10*scale**2))):
        x, y, w, h, _ = boxes[i]
        if not i or max(w, h) < 5*scale or min(w, h) < 1.5*scale:
            continue
        roi = np.s_[y:y+h, x:x+w]
        mask = ids[roi] == i
        values = peak[roi][mask]
        if values.max() < 65 or values.sum()/float(values.max()) < 4*scale**2:
            continue
        pixels = rgb[roi][mask]
        color = np.median(pixels[values >= .88*values.max()], axis=0).round().astype(int)
        # A known flat pigment can explain these dim pixels if all three
        # channels attenuate in the same proportion. Require a strong match.
        palette = np.asarray(colors[1:], float)
        alpha = (palette @ color)/np.maximum(1., (palette*palette).sum(1))
        error = np.abs(palette*alpha[:, None]-color).max(1)
        valid = np.flatnonzero((alpha >= .55) & (alpha <= .98) & (error < 1.6))
        if len(valid):
            choice = valid[np.argmin(error[valid])]
            color = colors[choice+1].copy()
        seeds[roi][mask] = len(colors)
        ink[roi][mask] = False
        colors.append(color)


def seed_filaments(rgb, seeds, colors, ink, scale):
    """Use visible mass rather than opaque area for an isolated thin streak.

    A slanted stripe between two thick black outlines can lose every
    unattenuated pixel. Estimate its pigment with the brightest-channel
    response along a single colour ray. Demand elongated support and a
    plausible palette match, even in JPEG images.
    """
    witnesses = []
    peak = rgb.max(2)
    n, cc, boxes, _ = cv2.connectedComponentsWithStats(np.uint8(peak >= 27), connectivity=8)
    used = np.bincount(cc[seeds > 0], minlength=n)
    palette = np.asarray(colors[1:], float)
    bright = palette.max(1)
    for i in np.flatnonzero((used == 0) & (boxes[:, 4] >= 6*scale**2)):
        x, y, w, h, _ = boxes[i]
        if not i or max(w, h) < 7*scale or min(w, h) < 1.5*scale:
            continue
        roi = np.s_[y:y+h, x:x+w]
        mask = cc[roi] == i
        values = peak[roi][mask].astype(float)
        high = values.max()
        if high < 60 or values.sum() < high*4*scale**2:
            continue
        coords = np.argwhere(mask)
        small, large = np.linalg.eigvalsh(np.cov(coords.T))
        if small > (.78*scale)**2 or large < 16*small:
            continue
        pixels = rgb[roi][mask].astype(float)
        ray = pixels.T@values/(values@values)
        error = np.abs(pixels-values[:, None]*ray).max(1).mean()
        if error > 8 or np.ptp(ray) < .19:
            continue
        diff = np.abs(palette-bright[:, None]*ray).max(1)
        valid = ((bright > .9*high) & (bright < 2.8*high) & (diff < max(1.6, 2*error)))
        if not valid.any():
            continue
        choice = np.argmin(np.where(valid, diff, np.inf))
        if values.sum() < bright[choice]*4*scale**2:
            continue
        seeds[roi][mask] = len(colors)
        ink[roi][mask] = False
        colors.append(colors[choice+1].copy())
        dy, dx = coords[values.argmax()]
        witnesses.append((y+dy, x+dx))
    return witnesses


def _supported_paths(rgb, labels, seeds, colors, scale):
    """Reconnect islands only along continuous nonblack input pixels.

    Antialiasing may leave a dim, reddish shard at the end of a red stripe.
    A weak seed may attach to one well supported pigment, never to a second
    competing hue. Nearby dark eyes with their own outline remain separate.
    """
    n = len(colors)
    palette = np.array([[0, 0, 0], *colors[1:]], np.float32)
    sizes = np.bincount(seeds.ravel(), minlength=n)
    value = rgb.max(2)
    count, cc = cv2.connectedComponents(np.uint8(value >= 38), connectivity=4)
    marks = seeds > 0
    pairs, counts = np.unique(cc[marks].astype(np.int64)*n+seeds[marks], return_counts=True)
    owner, index = np.divmod(pairs, n)
    groups = {}
    for comp, k, hits in zip(owner, index, counts):
        if comp:
            groups.setdefault(comp, []).append((int(hits), int(k)))
    decisions = np.zeros(count, np.int32)
    root = np.arange(n)
    for comp, members in groups.items():
        m, k = max(members)
        color = palette[k]
        if m < 12 or color.max() < 50:
            continue
        if len(members) == 1:
            decisions[comp] = -k
            continue
        merge = []
        for hits, j in members:
            if j == k or hits < .6*sizes[j]:
                continue
            other = palette[j]
            diff = np.abs(other-color).max()
            ratio = (other @ color)/(color @ color)
            small = sizes[j] <= 16*scale**2 and m >= 3*hits and .38 < ratio < 1.2
            weak = (small and sizes[j] <= 10*scale**2 and m >= 4*hits
                    and other.max() < .88*color.max()
                    and np.max(np.abs(other-ratio*color)) <= 36)
            same = diff <= (6 if sizes[j] >= 60 else 10)
            if not (weak or same or (small and diff <= 19)):
                continue
            # On bright colors a noise peak alone can bridge a thin pen.
            # Look again at a fraction of the unattenuated signal.
            if not weak:
                y, x = np.nonzero(cc == comp)
                roi = np.s_[y.min():y.max()+1, x.min():x.max()+1]
                support = (cc[roi] == comp) & (value[roi] > .21*color.max())
                pixels = rgb[roi].astype(np.float32)
                alpha = (pixels @ color)/(color @ color)
                support &= np.abs(pixels-alpha[:, :, None]*color).max(2) <= 28
                _, core = cv2.connectedComponents(np.uint8(support), connectivity=4)
                first = np.bincount(core[seeds[roi] == k], minlength=2)[1:].argmax()+1
                if np.count_nonzero((core == first) & (seeds[roi] == j)) < .60*hits:
                    continue
            merge.append(j)
        if len(merge) == len(members)-1:
            decisions[comp] = k
            for j in merge:
                root[root == j] = root[k]

    # A single seed id can also have been extended into two disjoint pieces.
    # Leave its boundary unchanged unless a second substantial piece exists.
    dest = decisions[cc]
    y, x = np.nonzero((seeds == 0) & (dest != 0) & (root[np.abs(dest)] != root[labels]))
    keep = dest[y, x] > 0
    for k in np.unique(-dest[y[~keep], x[~keep]]):
        if sizes[k] < 40*scale**2:
            continue
        contours, _ = cv2.findContours(np.uint8(labels == k), cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        if sum(cv2.contourArea(q) > 8*scale**2 for q in contours) > 1:
            keep |= dest[y, x] == -k
    y, x = y[keep], x[keep]
    target = np.abs(dest[y, x])
    pigment = palette[target]
    src = rgb[y, x].astype(np.float32)
    alpha = (src*pigment).sum(1)/np.maximum(1., (pigment*pigment).sum(1))
    valid = (np.abs(src-alpha[:, None]*pigment).max(1) < 26) & (alpha < 1.18)
    labels[y[valid], x[valid]] = target[valid]
    lut, remap = np.unique(root, return_inverse=True)
    remap = remap.astype(np.int32)
    return remap[labels], remap[seeds], [colors[i] for i in lut]


def recover_channels(rgb, labels, seeds, colors, scale):
    """Reconnect measured pigment across a thin, antialiased channel.

    A nearly pinched band may contain no fully colored pixels along its
    center. Under black outlines the remaining signal is approximately
    proportional to its pigment. Demand a complete four-connected path
    with matching chromaticity between the two real cores. A full row of
    ink, or any third core along the way, must still block the merge.
    """
    labels, seeds, colors = _supported_paths(rgb, labels, seeds, colors, scale)
    n = len(colors)
    palette = np.array([[0, 0, 0], *colors[1:]], np.int16)
    sizes = np.bincount(seeds.ravel(), minlength=n)
    reach = max(2, round(6*scale))
    pairs = []
    for grid in (labels, labels.T):
        # The nearest-label extension can give the whole neck to an
        # unrelated color. Inspect both direct and nearby neighbors.
        for d in (1, reach):
            a, b = grid[d:], grid[:-d]
            diff = a != b
            pairs.append(np.unique(a[diff].astype(np.int64)*n + b[diff]))
    a, b = np.divmod(np.unique(np.concatenate(pairs)), n)
    limit = np.where(np.minimum(sizes[a], sizes[b]) >= 60, 6, 10)
    keep = ((sizes[a] > 0) & (sizes[b] > 0) & (palette[a].max(1) > 52)
            & (np.abs(palette[a]-palette[b]).max(1) <= limit))
    if not keep.any():
        return labels, colors

    candidates = {}
    for i, j in zip(a[keep], b[keep]):
        if sizes[i] < sizes[j] or (sizes[i] == sizes[j] and i > j):
            i, j = j, i
        candidates.setdefault(i, set()).add(j)
    parent = np.arange(n)
    bounds = np.zeros((n, 4), np.int32)
    bounds[:, :2] = labels.shape[1::-1]
    interested = np.zeros(n, bool)
    interested[a[keep]] = interested[b[keep]] = True
    y, x = np.nonzero(interested[seeds])
    ids = seeds[y, x]
    for k, coord in enumerate((x, y)):
        np.minimum.at(bounds[:, k], ids, coord)
        np.maximum.at(bounds[:, k+2], ids, coord)
    markers = np.zeros_like(labels)
    for i, near in candidates.items():
        group = [i, *near]
        x, y = np.maximum(0, bounds[group, :2].min(0)-2*reach)
        x1, y1 = bounds[group, 2:].max(0)+2*reach+1
        roi = np.s_[y:y1, x:x1]
        key = seeds[roi]
        c = palette[i].astype(np.float32)
        pixels = rgb[roi].astype(np.float32)
        weight = np.clip((pixels@c)/(c@c), 0, 1)
        visible = (weight > .295) & (np.abs(pixels-weight[:, :, None]*c).max(axis=2) < 17)
        allowed = np.zeros(n, bool)
        allowed[group] = True
        supported = allowed[key] | ((key == 0) & visible)
        _, cc = cv2.connectedComponents(supported.astype(np.uint8), connectivity=4)
        cid = np.bincount(cc[key == i], minlength=2)[1:].argmax()+1
        for j in near:
            if parent[i] == parent[j] or np.count_nonzero((key == j) & (cc == cid)) < .7*sizes[j]:
                continue
            # Repair the few pixels assigned to another face by distance.
            # Keep the rest of this contour's measured positions untouched.
            take = (cc == cid) & ~allowed[labels[roi]] & (key == 0)
            markers[roi][take] = i
            parent[parent == parent[j]] = parent[i]
    labels[markers > 0] = markers[markers > 0]
    lut, inv = np.unique(parent, return_inverse=True)
    return inv.astype(np.int32)[labels], [colors[i] for i in lut]


def compact_cores(ink, value, scale):
    """Add isolated, solid dark marks smaller than the broad-ink threshold.

    A dot can have no interior contrast at all. Demand support across both
    axes and reject hollow outlines and strokes reaching the line network.
    """
    mask = ink.astype(np.uint8)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cores = np.zeros_like(ink)
    for i, (x, y, w, h, area) in enumerate(boxes[1:], 1):
        if (area < 30*scale**2 or max(w, h) > 40*scale or
                min(w, h) < .5*max(w, h) or area < .62*w*h):
            continue
        if not x or not y or x+w == mask.shape[1] or y+h == mask.shape[0]:
            continue
        roi = np.s_[y:y+h, x:x+w]
        island = labels[roi] == i
        d = distance[roi]
        if d[island].max() < 3.2*scale or not island[h//2, w//2]:
            continue
        if np.percentile(value[roi][island & (d > scale)], 90) > 22:
            continue
        contours, _ = cv2.findContours(island.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) != 1:
            continue
        cores[roi] |= island & (d > 1.1*scale)
    return cores


def solid_oval(edge, rgb, colors, scale, pen):
    """Infer a solid ellipse from pixel coverage, including its subpixel rim.

    Fit the covariance of an isolated uniform disk under affine deformation.
    Unlike a shape prior on a smoothed polygon, the test also checks the
    actual image in the corners, the interior and a band outside the mark.
    """
    if edge.anchored or not edge.closed or not edge.left or not edge.right:
        return None
    pts = edge.points
    if np.ptp(pts, axis=0).max() > 54*scale:
        return None
    forward = cv2.contourArea(pts.astype(np.float32), oriented=True) > 0
    inside, outside = (edge.right, edge.left) if forward else (edge.left, edge.right)
    fg, bg = colors[inside], colors[outside]
    black = fg.max() <= 15
    if edge.ink and not black:
        return None
    delta = fg-bg
    if delta@delta < 75**2:
        return None
    pad = 3*scale
    x, y = np.maximum(0, np.floor(pts.min(axis=0)-pad)).astype(int)
    x1, y1 = np.minimum(rgb.shape[1::-1], np.ceil(pts.max(axis=0)+pad)).astype(int)
    tile = rgb[y:y1, x:x1].astype(float)
    weights = np.clip(((tile-bg)@delta)/(delta@delta), 0., 1.)
    _, cc = cv2.connectedComponents((weights > .5).astype(np.uint8), connectivity=4)
    region = np.zeros_like(cc, np.uint8)
    cv2.fillPoly(region, [np.rint((pts-[x+.5, y+.5])*32).astype(np.int32)], 1, shift=5)
    common = np.bincount(cc[region > 0], minlength=2)
    i = common[1:].argmax()+1
    if common[i] < max(10*scale**2, .48*region.sum()):
        return None
    core = cc == i
    if any(side.any() for side in (core[0], core[-1], core[:, 0], core[:, -1])):
        return None
    weights[cv2.dilate(core.astype(np.uint8), None) == 0] = 0.
    weights[weights < .04] = 0.
    yy, xx = np.indices(cc.shape)
    p = np.stack((xx.ravel()+x+.5, yy.ravel()+y+.5), axis=1)
    w = weights.ravel()
    center = (w@p)/w.sum()
    v = p-center
    cov = (v.T*w)@v/w.sum() - np.eye(2)/12
    vals, axes = np.linalg.eigh(cov)
    if vals[0] < scale**2 or vals[1] > 16*vals[0]:
        return None
    radii = 2*np.sqrt(vals)
    q = v@axes
    dist = (norm(q/radii)-1)/np.maximum(norm(q/radii**2), 1e-7)
    error = np.abs(np.clip(.5-dist, 0., 1.)-w)
    if error.sum() > .16*np.pi*radii.sum() or error.max() > .72:
        return None
    # When the silhouette is indistinguishable from the outline, the
    # neighbouring pen supplies the only evidence for its internal boundary.
    width = min(pen, .8*radii[0]) if black else 0.
    radii -= width/2
    if radii[0] < 1.4*scale:
        return None
    angle = np.degrees(np.arctan2(*axes[:, 0][::-1]))
    start, end = center+axes[:, 0]*radii[0], center-axes[:, 0]*radii[0]
    a = np.floor(norm(np.round(start, 3)-np.round(end, 3))*500.)/1000.
    arc = (a, radii[1], angle, 0, int(forward))
    edge.ink, edge.width = width > 0, width
    return [Segment(start, end, arc=arc), Segment(end, start, arc=arc)]

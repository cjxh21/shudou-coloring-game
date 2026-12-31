"""Recover nested stroked circles where black outlines touch in the PNG.

Nearest-color extension through a black junction can connect the smaller
disk directly to the outside world. Check the *inside* of both colored rims
against the pixels first, then put an isolated cycle and its reverse back
into the subdivision. Do not replace the outer contour at a real junction.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from planar_fit import Segment, norm, unit
from planar_graph import Edge, Ring


@dataclass
class Disk:
    face: int
    parent: int
    center: np.ndarray
    radius: float
    pen: float


def _bounds(labels, count):
    """Bound each color from the ends of horizontal runs."""
    h, w = labels.shape
    y, x = np.nonzero(labels[:, :-1] != labels[:, 1:])
    y = np.r_[y, y, :h, :h]
    x = np.r_[x, x+1, np.zeros(h, int), np.full(h, w-1)]
    ids = labels[y, x]
    low = np.full((count, 2), max(h, w), np.int32)
    high = np.zeros_like(low)
    for k, coord in enumerate((x, y)):
        np.minimum.at(low[:, k], ids, coord)
        np.maximum.at(high[:, k], ids, coord)
    return low, high+1


def _inner_rim(mask, pixels, pigment, scale):
    """Fit the visible color edge, allowing a smaller disk to hide part of it."""
    alpha = (pixels @ pigment)/(pigment @ pigment)
    matched = ((np.abs(pixels-alpha[:, :, None]*pigment).max(2) < 16)
               & (alpha <= 1.18))
    fg = mask & matched & (alpha >= .48)
    _, comps, stats, _ = cv2.connectedComponentsWithStats(np.uint8(fg), connectivity=4)
    if len(stats) <= 1:
        return
    fg = comps == np.argmax(stats[1:, 4])+1
    if fg.sum() < max(4, 3.5*scale**2):
        return
    yy, xx = np.nonzero(fg)
    pts = np.float32(np.column_stack([xx, yy]))
    span = np.ptp(pts, axis=0)
    if max(span) > 1.85*max(1, min(span)):
        return
    center, r = cv2.minEnclosingCircle(pts)
    center = np.array(center)+.5
    r = max(r+.18, np.sqrt(fg.sum()/np.pi))
    if r < .80*scale or r > 30*scale:
        return
    yy, xx = np.indices(mask.shape)
    coords = np.stack([xx+.5, yy+.5], axis=2)
    d = norm(coords-center)
    # Black antialiasing attenuates all channels in proportion. Each partially
    # occupied pixel estimates the signed distance of its center to the rim.
    support = (np.abs(d-r) < 2*scale) & matched & (alpha > .07) & (alpha < .94)
    support &= cv2.dilate(np.uint8(fg), None).astype(bool)
    samples = coords[support]
    val = alpha[support]-.5
    if len(val) < max(3, 1.3*r):
        return
    for _ in range(5):
        a = samples-center
        residual = norm(a)-r+val
        reliable = np.abs(residual) <= .72
        if reliable.sum() < max(3, r):
            return
        matrix = np.column_stack([unit(a), np.ones(len(a))])[reliable]
        step, _, rank, _ = np.linalg.lstsq(matrix, residual[reliable], rcond=.05)
        if rank < 3 or norm(step) > .65:
            return
        center += step[:2]
        r += step[2]
        if norm(step) < .005:
            break
    if not scale <= r <= 30*scale:
        return
    visible = fg.sum()/(np.pi*r**2)
    outside = fg & (norm(coords-center) > r+.27)
    if .44 < visible < 1.30 and outside.sum() <= max(1, .09*r):
        return center, r


def _outline(labels, pixels, palette, k, center, r, scale):
    """Check independent radial profiles. Estimate the host and its ink width."""
    theta = np.linspace(0, np.pi*2, max(48, int(r*5)), endpoint=False)
    directions = np.column_stack([np.cos(theta), np.sin(theta)])
    steps = np.linspace(-.80, 5.5*scale, int(scale*22)+5)
    xy = (center+directions[:, None, :]*(steps[None, :, None]+r)-.5).astype(np.float32)
    rgb = cv2.remap(pixels, xy, None, cv2.INTER_LINEAR)
    fg = palette[k]
    tone = (rgb @ fg)/(fg @ fg)
    rim = np.argmin(abs(steps))
    ink = np.argmin(abs(steps-1.1*scale))
    valid = ((np.abs(tone[:, rim]-.5) < .20)
             & (tone[:, ink] < .30) & (tone[:, 0] > .62))
    if valid.mean() < .65:
        return
    ids = cv2.remap(labels.astype(np.float32), xy, None, cv2.INTER_NEAREST).astype(int)
    ids[ids == k] = 0
    counts = np.bincount(ids[:, steps > 1.9*scale].ravel(), minlength=len(palette))
    host = int(counts[1:].argmax()+1)
    bg = palette[host]
    if bg.max() < 30 or host == k:
        return
    strength = (rgb @ bg)/(bg @ bg)
    matched = ((np.abs(rgb-strength[:, :, None]*bg).max(2) < 20) & (strength <= 1.30))
    parent = (ids == host) & matched & (strength > .50) & (steps > scale)
    where = parent.argmax(1)
    idx = np.flatnonzero((where > 0) & valid)
    if len(idx) < .27*len(valid):
        return
    col = where[idx]
    # White paint on a dark host can look like a black ring if only the
    # brightness relative to the white disk is tested. An outline must dip
    # below the *host* too, before the radial sample reaches that plateau.
    between = (steps >= 0) & (steps <= steps[col, None])
    trough = np.where(between, strength[idx], np.inf).min(1)
    if np.median(trough) > .57:
        return host, 0.
    a, b = strength[idx, col-1], strength[idx, col]
    fraction = np.clip((.5-a)/np.maximum(.0001, b-a), 0., 1.)
    reach = steps[col-1]+fraction*(steps[col]-steps[col-1])
    pen = float(np.median(reach))
    if .78*scale < pen < 4.65*scale and np.percentile(np.abs(reach-pen), 75) < .4*scale:
        return host, pen


def _bare_disk(pixels, palette, face, host, center, radius, scale):
    """Test a bright circle on a dark plateau without an intervening pen."""
    bg = palette[host]
    delta = palette[face]-bg
    if norm(delta) < 70:
        return None
    yy, xx = np.indices(pixels.shape[:2])
    coords = np.stack((xx+.5, yy+.5), axis=2)
    nearby = norm(coords-center) <= radius+1.4*scale
    strength = np.clip((pixels-bg)@delta/(delta@delta), 0., 1.)
    core = np.uint8(nearby & (strength > .46))
    _, ids = cv2.connectedComponents(core, connectivity=4)
    x, y = np.floor(center).astype(int)
    if not (0 <= x < ids.shape[1] and 0 <= y < ids.shape[0]) or not ids[y, x]:
        return None
    region = cv2.dilate(np.uint8(ids == ids[y, x]), None) > 0
    weights = np.where(nearby & region & (strength > .04), strength, 0.)
    area = weights.sum()
    r = np.sqrt(area/np.pi)
    if not .72*radius < r < 1.18*radius:
        return None
    c = np.sum(weights[:, :, None]*coords, axis=(0, 1))/area
    if norm(c-center) > .65*scale:
        return None
    pred = np.clip(.5+r-norm(coords-c), 0., 1.)
    if abs(weights-pred).sum() > .23*2*np.pi*r:
        return None
    return c, r


def _candidates(rgb, labels, colors, scale):
    palette = np.float32([[0, 0, 0], *colors[1:]])
    lo, hi = _bounds(labels, len(colors))
    counts = np.bincount(labels.ravel(), minlength=len(colors))
    possible = ((counts >= 7*scale**2) & (counts <= 3400*scale**2)
                & ((hi-lo).max(1) <= 68*scale) & (palette.max(1) >= 34))
    for k in np.flatnonzero(possible):
        x, y = np.maximum(0, lo[k]-round(8*scale))
        x1, y1 = hi[k]+round(8*scale)
        box = np.s_[y:y1, x:x1]
        local = labels[box]
        pixels = rgb[box].astype(np.float32)
        rim = _inner_rim(local == k, pixels, palette[k], scale)
        if rim is None:
            continue
        center, r = rim
        outline = _outline(local, pixels, palette, k, center, r, scale)
        if outline:
            host, pen = outline
            if not pen:
                disk = _bare_disk(pixels, palette, k, host, center, r, scale)
                if not disk:
                    continue
                center, r = disk
            yield Disk(int(k), host, center+[x, y], r+.5*pen, pen)


def nested_circles(rgb, labels, colors, scale):
    """Temporarily fill verified nested holes for tracing the remaining faces."""
    candidates = {d.face: d for d in _candidates(rgb, labels, colors, scale)}
    family = {}
    for child in candidates.values():
        parent = candidates.get(child.parent)
        if parent is None:
            continue
        if norm(child.center-parent.center)+child.radius > parent.radius-.35*scale:
            continue
        family[child.face] = child
        family[parent.face] = parent
    if not family:
        return labels, []
    lut = np.arange(len(colors), dtype=np.int32)
    nested = []
    for d in sorted(family.values(), key=lambda disk: disk.radius):
        mask = lut[labels] == d.face
        if not mask.any():
            continue
        # Preserve every neighboring core and enclosed hole. A genuine
        # occlusion cuts through the disk and must keep its junctions.
        y, x = np.nonzero(mask)
        x0, y0 = np.maximum(0, np.floor(d.center-d.radius-3*scale)).astype(int)
        x1, y1 = np.ceil(d.center+d.radius+3*scale).astype(int)
        if x.min() < x0 or y.min() < y0 or x.max() >= x1 or y.max() >= y1:
            continue
        box = np.s_[y0:y1, x0:x1]
        tile = mask[box].astype(np.uint8)
        contours, _ = cv2.findContours(tile, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) != 1:
            continue
        rim = cv2.dilate(tile, None) > tile
        other = lut[labels[box][rim]]
        if d.parent not in family:
            if np.any(other != d.parent):
                continue
        else:
            if any(a.parent == d.parent and norm(d.center-a.center) < d.radius+a.radius
                   for a in nested):
                continue
            # A fully inked contact can touch a grandparent in the label
            # grid. Only allow the transfer under dark pixels on this side.
            yy, xx = np.nonzero(rim)
            dist = norm(np.column_stack([xx+x0+.5, yy+y0+.5])-d.center)
            if np.any((other != d.parent) & (dist < d.radius+.5*d.pen-.35)
                      & (rgb[box][rim].max(1) > 35)):
                continue
        lut[lut == d.face] = d.parent
        nested.append(d)
    return lut[labels], nested


def insert_circles(graph, disks):
    """One clockwise edge, one exterior walk, one reversed hole per disk."""
    for d in disks:
        r = d.radius
        theta = np.linspace(0, 2*np.pi, max(16, round(2*np.pi*r))+1)
        points = d.center+np.column_stack([np.cos(theta), np.sin(theta)])*r
        points[-1] = points[0]
        a, b = d.center+[r, 0], d.center-[r, 0]
        arc = (r, r, 0, 0, 1)
        segments = [Segment(a, b, arc=arc), Segment(b, a, arc=arc)]
        graph.edges.append(Edge(d.face, d.parent, points, False, d.pen > 0, d.pen, segments))
        ref = len(graph.edges)
        graph.rings.extend([Ring(d.face, [ref], np.pi*r**2),
                            Ring(d.parent, [-ref], -np.pi*r**2)])

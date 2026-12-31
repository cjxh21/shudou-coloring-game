"""Find flat-color interiors and narrow stroke troughs in H3 illustrations."""
from __future__ import annotations

import cv2
import numpy as np


def _split_patches(mask, image, x=0, y=0, depth=0):
    """Split connected but differently colored plateaus at a histogram valley.

    Unoutlined regions can share a few low-gradient pixels even after the
    boundary removal step. Connected components alone would then merge them.
    """
    if depth < 4 and mask.sum() >= 160:
        pixels = image[mask]
        lo, hi = np.percentile(pixels, [4, 96], axis=0)
        axis = np.argmax(hi-lo)
        if hi[axis] - lo[axis] > 28:
            threshold, _ = cv2.threshold(
                pixels[:, axis], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            side = image[..., axis] > threshold
            for half in (mask & side, mask & ~side):
                _, ids, stats, _ = cv2.connectedComponentsWithStats(half.astype(np.uint8), connectivity=4)
                for i, (u, v, w, h, area) in enumerate(stats[1:], 1):
                    if area < 10:
                        continue
                    region = np.s_[v:v+h, u:u+w]
                    yield from _split_patches(ids[region] == i, image[region], x+u, y+v, depth+1)
            return
    yield x, y, mask


def seed_h3(rgb, scale, minimum, solid_radius):
    """Return face seeds, palette, residual stroke mask and source luminance."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    value = rgb.max(axis=2)
    radius = max(2, round(3*scale))
    nearby = cv2.dilate(gray, np.ones((2*radius+1,)*2, np.uint8))
    dark = (gray < 48) | ((gray < 125) & (gray < .70 * nearby)
                          & (value < gray.astype(float)+45))
    # Preserve a dark area inside wide strokes (e.g. pupils and eyebrows).
    depth = cv2.distanceTransform(dark.astype(np.uint8), cv2.DIST_L2, 5)
    core = depth >= max(1.6, .7 * solid_radius * scale)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    solid = (depth >= 1.75 * scale) & (cv2.dilate(core.astype(np.uint8), cross) > 0)
    ink = dark & ~solid

    smooth = cv2.GaussianBlur(rgb, (3, 3), .7)
    variation = (cv2.dilate(smooth, cross) - cv2.erode(smooth, cross)).max(axis=2)
    stable = (variation < 44) & ~dark
    labels = np.zeros(gray.shape, np.int32)
    colors = [None]

    def add(x, y, mask, bright=False):
        h, w = mask.shape
        roi = np.s_[y:y+h, x:x+w]
        pixels = rgb[roi][mask]
        if bright:
            lum = gray[roi][mask]
            pixels = pixels[lum >= np.percentile(lum, 75)]
        labels[roi][mask] = len(colors)
        colors.append(np.median(pixels, axis=0).round().astype(int))

    for base, area_limit in ((stable, minimum), (solid, max(minimum, round(10*scale**2)))):
        _, ids, stats, _ = cv2.connectedComponentsWithStats(base.astype(np.uint8), connectivity=4)
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if area < area_limit:
                continue
            roi = np.s_[y:y+h, x:x+w]
            mask = ids[roi] == i
            for u, v, patch in _split_patches(mask, smooth[roi], x, y):
                add(u, v, patch)

    # A small light island can have no flat interior at all. Measure the
    # brightest pixels of each such island instead of averaging in its outline.
    radius = max(2, round(2.2*scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    peaks = (gray > 145) & (cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel) > 72)
    near_solid = cv2.dilate(solid.astype(np.uint8), kernel)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(peaks.astype(np.uint8), connectivity=4)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 2 or area > 180*scale**2:
            continue
        roi = np.s_[y:y+h, x:x+w]
        mask = ids[roi] == i
        if labels[roi][mask].any() or gray[roi][mask].max() < 170:
            continue
        if area >= minimum*2 or (near_solid[roi][mask].any() and rgb[roi][mask].min(axis=1).max() > 220):
            add(x, y, mask, bright=True)

    if len(colors) == 1:
        colors.append(np.median(rgb.reshape(-1, 3), axis=0).round().astype(int))
        return np.ones_like(labels), colors, ink, gray
    return labels, colors, ink, gray

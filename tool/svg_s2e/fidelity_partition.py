"""Offline, outline-free shared-edge experiment. No service entry points."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import fast_fit, flat_partition, heat_merge, paint_level


@lru_cache(maxsize=1)
def _native():
    lib = ct.CDLL(str(fast_fit._build(Path(__file__).with_name("fidelity_graph.cpp"))))
    f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.partition_graph.argtypes = [f, ct.c_int, ct.c_int, ct.c_float, i]
    lib.merge_graph.argtypes = [f, ct.c_int, i, ct.c_int, ct.c_float, i]
    return lib


def _space(im):
    # Lightness carries most contour evidence but isoluminant changes matter.
    x = cv2.cvtColor(im.astype(np.float32), cv2.COLOR_RGB2YCrCb)
    x[..., 1:] *= .85
    return x


def _means(rgb, labels):
    ids = labels.ravel()
    area = np.bincount(ids).clip(min=1)
    means = np.column_stack([np.bincount(ids, ch.ravel()) / area for ch in cv2.split(rgb)])
    return np.rint(means).astype(np.uint8)


def _pigments(rgb, labels):
    # The source is already antialiased; rendering adds a second low-pass
    # filter. Compensate part of it in the regional means, never the paths.
    mean = _means(rgb, labels)
    soft = _means(cv2.GaussianBlur(rgb, (5, 5), 1.1), labels)
    tone = mean + .45 * (mean.astype(np.int16) - soft)
    colors = np.rint(np.clip(tone, 0, 255)).astype(np.uint8)
    colors[0] = np.median(rgb.reshape(-1, 3)[::32], axis=0)
    return colors


def _glints(rgb):
    # Require a two-scale positive extremum with a dark surround. This
    # distinguishes pin lights from smooth gradients and ordinary step edges.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ring = cv2.copyMakeBorder(gray, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    h, w = gray.shape
    low = gray.astype(np.int16) - 65
    darker = sum(ring[y:y+h, x:x+w] < low for y in range(3) for x in range(3))
    return (darker >= 5) & (gray == cv2.dilate(gray, None)) & (cv2.medianBlur(gray, 5) < low)


def partition(rgb, limit=14.):
    if rgb.ndim != 3 or rgb.dtype != np.uint8 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB")
    h, w = rgb.shape[:2]
    if not h*w or h*w > flat_partition.MAX_PIXELS or not 10 <= limit <= 100:
        raise ValueError("Invalid image size or tolerance")
    smooth = cv2.bilateralFilter(rgb, 5, 19, 1.35)
    labels = np.empty((h, w), np.int32)
    features = np.dstack((_space(smooth), np.float32(~_glints(rgb))))
    n = _native().partition_graph(features, w, h, limit, labels)
    if n < 1 or n > 32767:
        raise ValueError(f"Unsupported detail count: {n}")
    return labels, _pigments(rgb, labels)


def simplify(rgb, labels, heat):
    """Use the model map as an importance signal, never as geometry."""
    h, w = labels.shape
    if not h*w or rgb.dtype != np.uint8:
        raise ValueError('Expected nonempty RGB image and labels')
    n = int(labels.max()) + 1
    if (rgb.shape != (h, w, 3) or labels.dtype != np.int32
            or not 1 < n <= 32768 or h*w > flat_partition.MAX_PIXELS):
        raise ValueError("Invalid partition")
    area = np.bincount(labels.ravel())
    if area[0] or area[1:].min() == 0:
        raise ValueError("Expected dense positive faces")
    temp = heat_merge.temperature(heat, labels.shape)
    scale = 374 / w
    warmth = heat_merge._importance(temp, labels, area, scale)
    # Match the 48 CSS-pixel inspection window, before fitting. Use one vote
    # per inscribed anchor so that long skinny strokes cannot dominate it.
    anchors = paint_level._interiors(labels, w, h, n)
    x, y = anchors[1:, :2].astype(int).T
    impulses = np.zeros((h, w), np.float32)
    np.add.at(impulses, (y, x), 1.)
    side = 2*round(24/scale) + 1
    counts = cv2.boxFilter(impulses, -1, (side, side), normalize=False,
                           borderType=cv2.BORDER_CONSTANT)
    density = np.r_[0., counts[y, x]]
    crowded = np.clip((density-6) / 55, 0., 1.)
    cold = np.clip(1-warmth/.78, 0., 1.)
    pressure = cold * (17 + 19*crowded)
    # A hot face cannot be absorbed or grow. For other joins the parent
    # keeps the smaller allowance, preventing a chain reaching a focal point.
    links = np.array(flat_partition.coedges(labels), np.int32).reshape(-1, 3)
    means = _space(_means(rgb, labels)[:, None])[:, 0]
    data = np.ascontiguousarray(np.column_stack((area, means, pressure)), np.float32)
    owner = np.zeros(n, np.int32)
    if _native().merge_graph(data, n, links, len(links), 1., owner):
        raise RuntimeError("Failed to simplify region graph")
    _, ids = np.unique(owner, return_inverse=True)
    merged = ids.astype(np.int32)[labels]
    hot = warmth >= .78
    if np.any(owner[hot] != np.flatnonzero(hot)) or np.any(hot[owner[~hot]]):
        raise ValueError("A protected face changed")
    absorbed = owner != np.arange(n)
    return merged, _pigments(rgb, merged), dict(
        hot=int(hot.sum()), absorbed=int(absorbed.sum()),
        absorbedCold=int(np.count_nonzero(absorbed & (warmth < .35))),
        total=n-1, cold=int(np.count_nonzero(warmth[1:] < .35)))

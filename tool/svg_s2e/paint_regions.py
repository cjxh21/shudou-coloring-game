"""Simulate independent taps on visible SVG fills, with the actual pen in place.

Evaluation only. The vectorizer never sees these masks. Units are pixels on
a 512-wide canvas. The reference is the visible 4-connected solid color
partition, so an unpainted enclosed white patch is a real target too.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import cairosvg
import cv2
import numpy as np

from roundtrip_bench import evaluate_roundtrip as ev

SCALE = 2
REVIEW_SCALE = 8
# Below this size subpixel differences alone can change connectivity. Report
# tiny targets but do not require the reconstruction to reproduce every speck.
MIN_AREA_PX = 4
MIN_RADIUS = 1.5


def _raster(root, scale):
    """Use opaque id colors and pixel-center sampling, avoiding blended ids."""
    for el in root.iter():
        el.set("shape-rendering", "crispEdges")
    raw = cairosvg.svg2png(bytestring=ET.tostring(root), output_width=512*scale,
                          output_height=512*scale, background_color="#000000")
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return bgr[:, :, 0].astype(np.int32) + 256 * bgr[:, :, 1].astype(np.int32)


def visible_ids(source, *, scale=SCALE):
    """Replace the color of each editable region, retaining use, holes and ink."""
    root = ET.fromstring(source)
    regions = {}
    for el in root.iter():
        idx = el.get("data-region-idx")
        if idx is not None:
            idx = int(idx)
            if not 0 < idx < 65536 or idx in regions:
                raise ValueError("Expected unique positive region ids")
            regions[idx] = el.get("fill")
            el.set("fill", f"#{idx:06x}")
        elif ev.local_tag(el.tag) == "rect":
            el.set("fill", "black")
        if el.get("stroke", "none") != "none":
            el.set("stroke", "black")
    ids = _raster(root, scale)
    unknown = set(np.flatnonzero(np.bincount(ids.ravel()))) - {0, *regions}
    if unknown:
        raise ValueError(f"Unexpected region codes: {sorted(unknown)[:5]}")
    return ids, regions


def _tiles(ids):
    """Find bounding boxes from scanline endpoints, including the canvas edges.

    At 8x scale sorting every painted pixel is much more costly than reading
    both ends of each horizontal run. Disconnected pieces keep a common id.
    """
    h, w = ids.shape
    y, x = np.nonzero(ids[:, 1:] != ids[:, :-1])
    yy = np.r_[y, y, :h, :h]
    xx = np.r_[x, x+1, np.zeros(h, int), np.full(h, w-1)]
    labels = ids[yy, xx]
    lo = np.full((int(labels.max())+1, 2), max(h, w), np.int32)
    hi = np.zeros_like(lo)
    for k, coord in enumerate((yy, xx)):
        np.minimum.at(lo[:, k], labels, coord)
        np.maximum.at(hi[:, k], labels, coord)
    for key in np.flatnonzero(lo[:, 0] < h):
        if key:
            roi = np.s_[lo[key, 0]:hi[key, 0]+1, lo[key, 1]:hi[key, 1]+1]
            yield int(key), roi, (ids[roi] == key).astype(np.uint8)


def _components(colors):
    # If every color change is stroked, the complement of the ink suffices.
    if not any(np.any((a[:-1] != a[1:]) & (a[:-1] > 0) & (a[1:] > 0))
               for a in (colors, colors.T)):
        return cv2.connectedComponents((colors > 0).astype(np.uint8), connectivity=4)[1]
    parts = np.zeros_like(colors)
    offset = 0
    for _, roi, tile in _tiles(colors):
        count, component = cv2.connectedComponents(tile, connectivity=4)
        active = component > 0
        parts[roi][active] = component[active] + offset
        offset += count - 1
    return parts


def _reference_ids(source, scale):
    """Preserve painter order and connectivity, including same-color dividers."""
    root = ET.fromstring(source)
    palette = {}

    def visit(el, inherited):
        paint = ev.get_effective_paint(el, inherited)
        if ev.local_tag(el.tag) in ev.GEOM_TAGS:
            color = ev.parse_color(paint.get("fill", "black"))
            if color is not None:
                idx = palette.setdefault(color, len(palette)+1)
                el.set("fill", f"#{idx:06x}")
            if ev.parse_color(paint.get("stroke")) is not None:
                el.set("stroke", "black")
            if "style" in el.attrib:
                for key, val in ev.parse_style(el.attrib.pop("style")).items():
                    if key not in ("fill", "stroke") or ev.parse_color(val) is None:
                        el.set(key, val)
        for child in el:
            visit(child, paint)

    visit(root, {})
    ref = _components(_raster(root, scale))
    # Exclude the exterior only. Other white components are paintable.
    frame = np.r_[ref[0], ref[-1], ref[:, 0], ref[:, -1]]
    ref[ref == np.bincount(frame).argmax()] = 0
    return ref


@lru_cache(maxsize=3)
def reference_ids(source):
    return _reference_ids(source, SCALE)


def _tap(roi, mask, scale):
    pad = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    distance = cv2.distanceTransform(pad, cv2.DIST_L2, 5)
    _, radius, _, (x, y) = cv2.minMaxLoc(distance)
    return {
        "x": float(roi[1].start+x-.5)/scale, "y": float(roi[0].start+y-.5)/scale,
        "radius": round(radius/scale, 2), "area": float(mask.sum())/scale**2,
    }


def _target(roi, mask, scale):
    """Keep the primary tap and an additional focus on a disconnected piece."""
    result = _tap(roi, mask, scale)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    areas = stats[:, cv2.CC_STAT_AREA]
    parts = np.flatnonzero(areas[1:] >= MIN_AREA_PX*scale**2) + 1
    if len(parts) > 1:
        small = parts[areas[parts].argmin()]
        result["focus"] = _tap(roi, np.uint8(ids == small), scale)
    result["islands"] = len(parts)
    return result


def compare(ref, out, regions, *, scale=SCALE):
    """Bipartite overlap of visible cores. Count misses, splits and spill separately.

    A link requires at least 25% overlap of the smaller patch and 2 square
    pixels. Thin original details without a topology defect are not errors.
    """
    expected = np.bincount(ref.ravel())
    actual = np.bincount(out.ravel(), minlength=max(regions, default=0)+1)
    minimum = MIN_AREA_PX * scale**2
    valid = np.flatnonzero(expected >= minimum)
    valid = valid[valid != 0]
    counts = np.bincount((ref * len(actual) + out).ravel(),
                         minlength=len(expected)*len(actual)).reshape(-1, len(actual))
    links = (counts >= 2*scale**2) & (4*counts >= np.minimum(expected[:, None], actual))
    links[:, 0] = False
    links[0, :] = False
    links[expected < minimum, :] = False
    splits = set(map(int, np.flatnonzero(links.sum(axis=1) > 1)))
    # A nearly obliterated patch with a few overlapping antialias samples
    # still counts as lost if under a quarter of the reference is paintable.
    missing = set(map(int, valid[(~links[valid].any(axis=1)) |
                                  (4*counts[valid, 1:].sum(axis=1) < expected[valid])]))
    targets = {}
    for idx, roi, tile in _tiles(out):
        item = _target(roi, tile, scale)
        match = np.flatnonzero(links[:, idx])
        if len(match) > 1 and "focus" not in item:
            secondary = match[counts[match, idx].argmin()]
            item["focus"] = _tap(roi, tile & (ref[roi] == secondary), scale)
        targets[idx] = item
    issues, lost = [], []
    if missing:
        for idx, roi, tile in _tiles(ref):
            if idx in missing:
                lost.append({"ref": idx, **_target(roi, tile, scale)})
    for idx in regions:
        match = np.flatnonzero(links[:, idx]).tolist()
        item = targets.get(idx, {"area": 0, "islands": 0, "radius": 0})
        flags = []
        if not item["area"]:
            flags.append("buried")
        else:
            if item["islands"] > 1:
                flags.append("islands")
            if len(match) > 1:
                flags.append("spill")
            if splits.intersection(match):
                flags.append("split")
            if 4*counts[1:, idx].sum() < actual[idx]:
                flags.append("extra")
            if item["radius"] < MIN_RADIUS:
                flags.append("thin")
        if flags:
            issues.append({"id": idx, **item, "flags": flags, "ref": match})
    return {
        "expected": len(valid), "regions": len(regions), "visible": len(targets),
        "missing": len(missing), "split": len(splits), "lost": lost, "issues": issues,
        **{k: sum(k in i["flags"] for i in issues)
           for k in ("buried", "spill", "islands", "extra", "thin")},
    }


def audit(source, prediction):
    """Cross-check suspected topology changes without replacing the 2x result.

    Keep whole pages at both scales. A crop can cut an actual connection
    outside the visible window. Reference component numbers are scale-local,
    whereas reconstructed region ids are stable SVG identifiers.
    """
    result = compare(reference_ids(source), *visible_ids(prediction))
    checks = ("missing", "split", "spill", "islands", "buried", "extra")
    if any(result[k] for k in checks):
        scale = REVIEW_SCALE
        fine = compare(_reference_ids(source, scale),
                       *visible_ids(prediction, scale=scale), scale=scale)
        fine["scale"] = scale
        result["review"] = fine
    return result


def measure(gt: Path, pred: Path):
    return audit(gt.read_bytes(), pred.read_bytes())

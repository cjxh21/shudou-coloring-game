"""Opt-in low-latency game adapter. The frozen baseline remains selectable."""
from collections import defaultdict
import importlib.util
from pathlib import Path
import sys
import threading

import numpy as np
from PIL import Image

from . import fast_fit, fast_samples, fast_trace, paint_level as paint
from .fast_outlines import outlines
from .fast_raster import FastDrawing

_LOCK = threading.Lock()
_ENGINE = None
# Cumulative ink along a pair of regions, at the standard 390px view.
# Longer ink runs often separate legs, ears or two overlapping leaves.
KEEP_INK = 18.


def _private_module(folder, stem):
    # Keep the checked modules in their own namespace: a baseline request in
    # this same interpreter must not pick up the accelerated fit functions.
    spec = importlib.util.spec_from_file_location(f"_paint_{stem}", folder / (stem + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _engine():
    global _ENGINE
    with _LOCK:
        if _ENGINE is None:
            # _frozen_engine checks the complete 74958cb manifest, including
            # all the planar_* sources. Reuse its imports and snapshot lifetime.
            convert, settings, _ = paint._frozen_engine()
            folder = Path(sys.modules[convert.__module__].__file__).parent
            fit = _private_module(folder, "planar_fit")
            native = fast_fit.install(fit)
            planar = _private_module(folder, "planar_svg")
            planar.fit_edge = fit.fit_edge
            planar.smooth = fit.smooth
            if native:
                fast_trace.install(planar, sys.modules["planar_graph"])
            fast_samples.install(planar)
            _ENGINE = planar, settings, native
    return _ENGINE


def _components(d, groups, labels, area, protect):
    """Join only complete, oppositely oriented coedges of numbered faces.

    Do not infer adjacency from color, nearby pixels, bounding boxes or the
    implicit background (which may span multiple disconnected islands).
    """
    owner = {m: k for k, group in groups.items() for m in group}
    borders = defaultdict(float)
    for i, j in d.shared:
        a, b = owner[i], owner[j]
        if a != b and a in labels and labels[a] == labels.get(b):
            borders[min(a, b), max(a, b)] += d.pen[i, j]
    parent = {k: k for k in groups}
    parts = {k: {k} for k in groups}
    keep = defaultdict(set)
    for (a, b), ink in borders.items():
        if protect and ink >= KEEP_INK:
            keep[a].add(b)
            keep[b].add(a)
    for i, j in borders:
        a, b = parent[i], parent[j]
        if a == b:
            continue
        if area[a] < area[b]:
            a, b = b, a
        if any(keep[k] & parts[a] for k in parts[b]):
            continue
        for k in parts[b]:
            parent[k] = a
        parts[a].update(parts.pop(b))
    return {i: keys for i, keys in parts.items() if len(keys) > 1}


def _unite(d, groups, colors, labels, result, raster, area, protect):
    parts = _components(d, groups, labels, area, protect)
    retry = True
    while parts:
        proposed = groups.copy()
        for k, keys in parts.items():
            combined = set()
            for i in keys:
                combined.update(proposed.pop(i))
            proposed[k] = combined
        svg = d.export(proposed, colors)
        # A union may move a face across an intervening path in painter
        # order. Undo only conflicting components, never drop a visible ID.
        touched = set()
        bad = d.conflicts(proposed, svg, touched=touched)
        ids = d.raster_ids(svg, paint.SAMPLE_WIDTH)
        sizes = np.bincount(ids.ravel(), minlength=len(area))
        changed = {i for i in proposed.keys() | {0} if bool(sizes[i]) != bool(area[i])}
        if not bad and not changed:
            return proposed, svg, ids, sizes
        reject = (bad | changed) & parts.keys()
        if not reject:
            break
        affected = set()
        for k in reject:
            affected.update(parts.pop(k))
        if retry:
            # Isolate only the faces touching an actual occlusion. Rebuild
            # connectivity on the rest so removing a bridge cannot create a
            # disconnected click target. A second conflict undoes that union.
            safe = {k: labels[k] for k in affected if groups[k].isdisjoint(touched)}
            parts.update(_components(d, groups, safe, area, protect))
            retry = False
    return groups, result, raster, area


def from_trace(svg, rgb, *, protect=True):
    d = FastDrawing(svg)
    groups, colors, result, raster, area = paint.merged_svg(d, svg, "game", rgb)
    base = d.root.find("./*[@id='fills']")[0].get("fill")
    keys = [i for i in (0, *d.nodes) if area[i]]
    pigments = [(colors[i] if i else base).upper() for i in keys]
    swatches, sequence, info = paint.color_plan(
        pigments, area[keys], paint.GAME_MAX_COLORS, paint.DEFAULT_DISTANCE)
    labels = dict(zip(keys, sequence))
    groups, result, raster, area = _unite(
        d, groups, colors, labels, result, raster, area, protect)
    prepared = paint.prepare_regions(groups, result, raster, area,
                                     outline_builder=lambda fills: outlines(fills, d))
    prepared.source_svg = svg
    info["beforeSameColorMerge"] = len(keys)
    info["sameColorMerged"] = len(keys) - len(prepared.regions)
    final_labels = np.array([labels[r["id"]] for r in prepared.regions])
    return prepared.pack(swatches, final_labels, info, "选色填涂")


def build_level(redraw):
    """PNG -> original SVG -> compact, independently clickable Level v2."""
    planar, settings, native = _engine()
    with Image.open(redraw, formats=["PNG"]) as image:
        rgb = np.asarray(image.convert("RGB"))
        sampled, options = paint._game_input(rgb)
        trace_rgb = sampled
        if sampled is rgb and (image.mode in ("RGBA", "LA") or
                               (image.mode == "P" and "transparency" in image.info)):
            bg = Image.new("RGBA", image.size, "white")
            trace_rgb = np.asarray(Image.alpha_composite(bg, image.convert("RGBA")).convert("RGB"))
    svg, _ = planar.vectorize(trace_rgb, **{**settings, **options})
    level = from_trace(svg, sampled)
    level["meta"].update(engine="svg_s2e.fast_game", nativeFit=native)
    return level

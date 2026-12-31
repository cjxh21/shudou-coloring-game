"""Pluggable vectorization & Level v2 paint-by-number contract compiler.

Pipeline (each stage can be swapped independently via environment variables):

1. Vectorization (``COLOR_EVENT_VECTORIZER``):
   - ``"tool.svg_s2e.fidelity_game:build_level"`` (Seedream uploads): high fidelity.
   - ``"tool.svg_s2e.flat_game:build_level"`` (gallery and offline fallback).
   - ``"tool.svg_s2e.paint_level:build_level"`` (H3 / CLI): up to 64 colors,
     verified label anchors, the original SVG and a complete Level v2 payload.
   - ``"tool.svg_s2e.fast_game:build_level"``: opt-in fast fitter, direct
     Cairo ownership maps and post-palette joins on shared boundaries.
   - ``"74958cb"``: frozen verified photo-workbench engine (H3 preset).
   - ``"package.module:function"``: callable ``fn(image: Path) -> str | dict``.
     Returning an SVG ``str`` feeds into Stage 2 & Stage 3.
     Returning a pre-built Level v2 ``dict`` skips Stage 2 and is strictly
     verified by ``validate_level``.

2. SVG-only post-processing / palette clustering & region merging
   (``COLOR_EVENT_POSTPROCESS``):
   - Unset: defaults to ``"paint_merge:balanced"`` when using ``"74958cb"``,
     or ``"none"`` when using a custom ``COLOR_EVENT_VECTORIZER`` (so custom
     all-in-one algorithms are never double-processed unless requested).
   - ``"none"``: keep the SVG as returned by Stage 1.
   - ``"paint_merge"`` / ``"paint_merge:balanced"`` / ``"paint_merge:smooth"`` /
     ``"paint_merge:palette"``: runs ``tool/svg_s2e/paint_merge.py``.
   - ``"package.module:function"``: callable ``fn(svg: str, image: Path) -> str``.

3. Level v2 packing & contract validation (``pack_level`` / ``validate_level``):
   - Validates SVG safety, solid hex fills, unique ``data-region-idx`` under
     ``#fills`` (``#ink`` is optional).
   - Computes exact visible interior anchors (largest inscribed circle center
     and radius per region) via CairoSVG + OpenCV distance transform.
   - Moves completely occluded (0-pixel) paths to ``autoRegions`` so no level
     can ever soft-lock a player.
   - Builds 1-to-1 numbered ``palette`` (1..K) and ``regions`` metadata.

CLI contract check:
    python -B tool/color_event/vectorizer.py --check path/to/output.svg
    python -B tool/color_event/vectorizer.py --check path/to/redraw.png
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET
from collections import defaultdict
from functools import cache, partial
from pathlib import Path

import cairosvg
import cv2
import numpy as np
from PIL import Image


_LOAD_LOCK = threading.Lock()
_BENCH = Path(__file__).resolve().parents[1] / "svg_s2e"
_DEFAULT_ENGINE = "tool.svg_s2e.paint_level:build_level"
_NS = "{http://www.w3.org/2000/svg}"
_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_ATTRS = {
    "id", "width", "height", "viewBox", "x", "y", "fill", "stroke", "d",
    "stroke-width", "stroke-linejoin", "stroke-linecap", "fill-rule",
    "data-region-idx", "data-color-id", "data-members", "vector-effect",
}
LEVEL_VERSION = 2
SHARED_LEVEL_MAX_BYTES = 6 * 1024 * 1024


def _ensure_on_path(folder: Path) -> None:
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


@cache
def _engine(spec: str):
    if spec != "74958cb":
        # Direct launches of server.py and build_samples.py only put
        # tool/color_event on sys.path. Use the same package in both modes.
        if spec.startswith("tool.svg_s2e."):
            _ensure_on_path(_BENCH.parents[1])
        module, name = spec.split(":")
        fn = getattr(importlib.import_module(module), name)
        return partial(fn, game=True) if spec == _DEFAULT_ENGINE else fn

    _ensure_on_path(_BENCH)
    from export_photo_cases import FREEZE, H3, load_engine, snapshot_from_git

    # Keep TemporaryDirectory alive for deferred imports in the frozen engine.
    temp = None
    folder = FREEZE
    if not folder.exists():
        temp = tempfile.TemporaryDirectory(prefix="color_engine_")
        folder = snapshot_from_git(Path(temp.name))
    convert = load_engine(folder)

    def frozen(image: Path, _snapshot=temp) -> str:
        svg, _ = convert(image, **H3)
        return svg

    return frozen


def _resolve_postprocess_spec(engine_spec: str) -> str:
    env_val = os.getenv("COLOR_EVENT_POSTPROCESS")
    if env_val is not None:
        return env_val.strip()
    return "paint_merge:balanced" if engine_spec == "74958cb" else "none"


def _run_postprocess(spec: str, svg: str, image: Path) -> str:
    if not spec or spec.lower() == "none":
        return svg
    if spec == "paint_merge" or spec.startswith("paint_merge:"):
        mode = spec.split(":", 1)[1] if ":" in spec else "balanced"
        _ensure_on_path(_BENCH)
        import paint_merge
        from paint_topology import Drawing

        if mode not in paint_merge.MODES:
            raise ValueError(f"Unsupported paint_merge mode: {mode!r}")
        rgb = None
        if image and image.is_file():
            with Image.open(image) as im:
                rgb = np.asarray(im.convert("RGB"))
        return paint_merge.simplify(Drawing(svg.encode("utf-8")), mode, rgb)

    module, name = spec.split(":")
    fn = getattr(importlib.import_module(module), name)
    return fn(svg, image)


def _parse_and_validate_svg(svg: str, *, reference=False):
    """Parse and strictly validate a geometry-only SVG; return metadata."""
    if not isinstance(svg, str) or not svg.strip():
        raise ValueError("Expected non-empty SVG string")
    if "<!" in svg or "<?" in svg:
        raise ValueError("Expected a standalone geometry-only SVG")
    root = ET.fromstring(svg)
    if root.tag != _NS + "svg":
        raise ValueError("Expected an SVG root")
    fills = root.find(f"{_NS}g[@id='fills']")
    if fills is None:
        raise ValueError("Missing #fills layer")
    ink = root.find(f"{_NS}g[@id='ink']")
    has_ink = ink is not None and len(list(ink)) > 0

    try:
        width, height = int(root.attrib["width"]), int(root.attrib["height"])
    except (KeyError, ValueError) as exc:
        raise ValueError("Invalid SVG width/height") from exc
    if not (0 < width <= 8192 and 0 < height <= 8192):
        raise ValueError("Invalid SVG dimensions")

    direct_paths = set(fills.findall(_NS + "path"))
    paintable = []
    seen_ids: set[int] = set()
    color_ids_present = 0

    for el in root.iter():
        if el.tag not in {_NS + t for t in ("svg", "g", "path", "rect")} or el.attrib.keys() - _ATTRS:
            raise ValueError("Expected plain SVG paths without external content")
        for key in ("stroke", "fill"):
            color = el.get(key, "none")
            if color != "none" and not _HEX_RE.fullmatch(color):
                raise ValueError(f"Expected solid SVG color for {key}, got {color!r}")
        if el in direct_paths and "data-region-idx" in el.attrib:
            rid = int(el.attrib["data-region-idx"])
            if rid < 0 or rid in seen_ids:
                raise ValueError("Expected unique nonnegative region IDs")
            seen_ids.add(rid)
            fill_hex = el.get("fill", "none")
            if not _HEX_RE.fullmatch(fill_hex):
                raise ValueError(f"Paintable region {rid} must have a solid hex fill")
            raw_cid = el.get("data-color-id")
            explicit_cid = None
            if raw_cid is not None:
                explicit_cid = int(raw_cid)
                if explicit_cid < 1:
                    raise ValueError("data-color-id must be a positive integer")
                color_ids_present += 1
            paintable.append((el, rid, fill_hex.lower(), explicit_cid))
        elif "data-region-idx" in el.attrib:
            raise ValueError("Paintable paths must be direct children of #fills")

    # A one-color trace may consist solely of the canvas rect. Only the
    # playable SVG needs a numbered path for that background.
    if not paintable and not (reference and fills.find(_NS + "rect") is not None):
        raise ValueError("No paintable regions found in #fills")
    if color_ids_present not in (0, len(paintable)):
        raise ValueError("Either all paintable regions or none must declare data-color-id")
    if color_ids_present:
        cid_to_hex: dict[int, str] = {}
        hex_to_cid: dict[str, int] = {}
        for _, rid, fill_hex, cid in paintable:
            prev = cid_to_hex.get(cid)
            if prev is not None and prev != fill_hex:
                raise ValueError(
                    f"data-color-id={cid} maps to multiple colors ({prev} vs {fill_hex} on region {rid})"
                )
            cid_to_hex[cid] = fill_hex
            if hex_to_cid.setdefault(fill_hex, cid) != cid:
                raise ValueError(f"Color {fill_hex} maps to multiple data-color-id values")

    return root, width, height, has_ink, paintable


def _analyze_regions(root: ET.Element, width: int, height: int, paintable: list):
    """Render ID buffer to measure exact visible area and interior label anchor."""
    scale = min(1024.0 / max(width, height), 2.0)
    rw = max(1, round(width * scale))
    rh = max(1, round(height * scale))
    sx = rw / width
    sy = rh / height

    path_to_code = {el: code for code, (el, _, _, _) in enumerate(paintable, 1)}
    for el in root.iter():
        el.set("shape-rendering", "crispEdges")
        code = path_to_code.get(el)
        if code is not None:
            el.set("fill", f"#{code:06x}")
            el.set("stroke", "none")
        else:
            if el.get("fill", "none") != "none":
                el.set("fill", "#000000")
            if el.get("stroke", "none") != "none":
                el.set("stroke", "#000000")
            if el.get("vector-effect") == "non-scaling-stroke":
                el.attrib.pop("vector-effect")
                sw = float(el.get("stroke-width", "1"))
                el.set("stroke-width", str(sw / min(sx, sy)))

    png = cairosvg.svg2png(
        bytestring=ET.tostring(root),
        output_width=rw,
        output_height=rh,
        background_color="black",
    )
    bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR).astype(np.int32)
    raster = bgr[:, :, 0] + 256 * bgr[:, :, 1] + 65536 * bgr[:, :, 2]
    n = len(paintable)
    if raster.max() > n:
        raise ValueError("Unexpected SVG blend during rasterization")

    counts = np.bincount(raster.ravel(), minlength=n + 1)
    codes_f = raster.astype(np.float32)
    interior = (raster != 0) & (
        cv2.erode(codes_f, None, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        == cv2.dilate(codes_f, None)
    )
    depth = cv2.distanceTransform(interior.astype(np.uint8), cv2.DIST_L2, 5)

    max_depth = np.zeros(n + 1, dtype=np.float32)
    np.maximum.at(max_depth, raster, depth)

    # Record one interior peak pixel per region code that has positive depth.
    # For wide plateaus (e.g. rectangles/strips), prefer the plateau centroid
    # if it lies inside the region, otherwise keep a guaranteed peak pixel.
    peak_y = np.full(n + 1, -1, dtype=np.int32)
    peak_x = np.full(n + 1, -1, dtype=np.int32)
    is_peak = (raster != 0) & (max_depth[raster] > 0) & (depth == max_depth[raster])
    py, px = np.nonzero(is_peak)
    peak_codes = raster[py, px]
    peak_y[peak_codes] = py
    peak_x[peak_codes] = px
    if len(peak_codes):
        cnt_p = np.bincount(peak_codes, minlength=n + 1)
        sum_x = np.bincount(peak_codes, weights=px, minlength=n + 1)
        sum_y = np.bincount(peak_codes, weights=py, minlength=n + 1)
        multi = np.flatnonzero(cnt_p > 1)
        for c_val in multi.tolist():
            cx = int(round(sum_x[c_val] / cnt_p[c_val]))
            cy = int(round(sum_y[c_val] / cnt_p[c_val]))
            if 0 <= cy < rh and 0 <= cx < rw and raster[cy, cx] == c_val:
                peak_x[c_val] = cx
                peak_y[c_val] = cy

    # Fallback for thin (1-2px) visible slivers whose 3x3 interior is empty:
    # pick the visible pixel closest to the region's pixel centroid.
    thin_codes = [c for c in range(1, n + 1) if counts[c] > 0 and peak_x[c] < 0]
    if thin_codes:
        thin_set = set(thin_codes)
        # Single pass over nonzero pixels belonging to thin regions.
        thin_mask = np.isin(raster, thin_codes)
        ty, tx = np.nonzero(thin_mask)
        tc = raster[ty, tx]
        grouped: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for c_val, y_val, x_val in zip(tc.tolist(), ty.tolist(), tx.tolist()):
            if c_val in thin_set:
                grouped[c_val].append((x_val, y_val))
        for c_val in thin_codes:
            pts = np.asarray(grouped[c_val], dtype=np.float32)
            mean = pts.mean(axis=0)
            best = int(np.argmin(np.sum((pts - mean) ** 2, axis=1)))
            peak_x[c_val] = int(pts[best, 0])
            peak_y[c_val] = int(pts[best, 1])

    avg_scale = math.sqrt(sx * sy)
    metrics = []
    for code in range(1, n + 1):
        px_count = int(counts[code])
        if px_count == 0:
            metrics.append(None)
            continue
        x_svg = min(max((peak_x[code] + 0.5) / sx, 0.0), float(width))
        y_svg = min(max((peak_y[code] + 0.5) / sy, 0.0), float(height))
        r_px = float(max_depth[code])
        r_svg = max(0.5, r_px) / avg_scale
        area_svg = px_count / (sx * sy)
        metrics.append((round(x_svg, 1), round(y_svg, 1), round(r_svg, 1), round(area_svg, 1)))
    return metrics


def pack_level(svg: str, *, meta: dict | None = None) -> dict:
    """Compile a validated SVG into the standard Level v2 JSON payload."""
    root, width, height, has_ink, paintable = _parse_and_validate_svg(svg)
    metrics = _analyze_regions(root, width, height, paintable)

    visible_items = []
    auto_regions: list[int] = []
    for (_, rid, fill_hex, explicit_cid), metric in zip(paintable, metrics):
        if metric is None:
            auto_regions.append(rid)
        else:
            visible_items.append((rid, fill_hex, explicit_cid, metric))

    if not visible_items:
        raise ValueError("No visible fillable region")

    has_explicit_cid = visible_items[0][2] is not None
    if has_explicit_cid:
        key_hex: dict[int, str] = {}
        key_counts: dict[int, int] = defaultdict(int)
        for _, fill_hex, cid, _ in visible_items:
            key_hex[cid] = fill_hex
            key_counts[cid] += 1
        ordered_keys = sorted(key_hex)
        key_to_cid = {k: idx for idx, k in enumerate(ordered_keys, 1)}
        # Sparse IDs and fully hidden colors can leave gaps. Keep the SVG
        # labels in sync with the compacted visible palette.
        if any(k != cid for k, cid in key_to_cid.items()):
            original = ET.fromstring(svg)
            for path in original.findall(".//*[@data-region-idx]"):
                key = int(path.get("data-color-id"))
                cid = key_to_cid.setdefault(key, len(key_to_cid) + 1)
                path.set("data-color-id", str(cid))
            svg = ET.tostring(original, encoding="unicode")
        palette = [
            {"id": key_to_cid[k], "hex": key_hex[k], "count": key_counts[k]}
            for k in ordered_keys
        ]
        regions = [
            {
                "id": rid,
                "colorId": key_to_cid[cid],
                "x": m[0],
                "y": m[1],
                "r": m[2],
                "area": m[3],
            }
            for rid, _, cid, m in visible_items
        ]
    else:
        hex_area: dict[str, float] = defaultdict(float)
        hex_count: dict[str, int] = defaultdict(int)
        for _, fill_hex, _, m in visible_items:
            hex_area[fill_hex] += m[3]
            hex_count[fill_hex] += 1
        ordered_hex = sorted(hex_area, key=lambda h: (-hex_area[h], h))
        hex_to_cid = {h: idx for idx, h in enumerate(ordered_hex, 1)}
        palette = [
            {"id": hex_to_cid[h], "hex": h, "count": hex_count[h]}
            for h in ordered_hex
        ]
        regions = [
            {
                "id": rid,
                "colorId": hex_to_cid[fill_hex],
                "x": m[0],
                "y": m[1],
                "r": m[2],
                "area": m[3],
            }
            for rid, fill_hex, _, m in visible_items
        ]

    out_meta = dict(meta or {})
    out_meta.update({
        "regionCount": len(regions),
        "autoRegionCount": len(auto_regions),
        "colorCount": len(palette),
    })

    level = {
        "version": LEVEL_VERSION,
        "width": width,
        "height": height,
        "hasInk": has_ink,
        "svg": svg,
        "palette": palette,
        "regions": regions,
        "autoRegions": auto_regions,
        "meta": out_meta,
    }
    return validate_level(level)


def validate_level(level: dict) -> dict:
    """Strictly verify a Level v2 dict satisfies every frontend invariant."""
    if not isinstance(level, dict) or level.get("version") != LEVEL_VERSION:
        raise ValueError(f"Expected Level v{LEVEL_VERSION} payload")
    svg = level.get("svg")
    root, width, height, _, paintable = _parse_and_validate_svg(svg)
    if level.get("width") != width or level.get("height") != height:
        raise ValueError("Level dimensions do not match SVG root")
    if "sourceSvg" in level:
        source, sw, sh, _, _ = _parse_and_validate_svg(level["sourceSvg"], reference=True)
        if (sw, sh) != (width, height) or source.get("viewBox") != root.get("viewBox"):
            raise ValueError("Comparison SVG must use the same canvas")

    svg_fills = {rid: (fill_hex, cid) for _, rid, fill_hex, cid in paintable}
    palette = level.get("palette")
    regions = level.get("regions")
    auto_regions = level.get("autoRegions", [])
    if not isinstance(palette, list) or not palette:
        raise ValueError("Palette must be a non-empty list")
    if not isinstance(regions, list) or not regions:
        raise ValueError("Regions must be a non-empty list")
    if not isinstance(auto_regions, list) or any(type(rid) is not int for rid in auto_regions):
        raise ValueError("autoRegions must be a list of integer IDs")

    palette_map: dict[int, tuple[str, int]] = {}
    palette_colors: set[str] = set()
    for idx, entry in enumerate(palette, 1):
        cid = entry.get("id")
        hex_val = entry.get("hex", "")
        cnt = entry.get("count")
        if (type(cid) is not int or cid != idx or not isinstance(hex_val, str)
                or not _HEX_RE.fullmatch(hex_val)):
            raise ValueError(f"Invalid palette entry at index {idx}: {entry!r}")
        if hex_val.lower() in palette_colors:
            raise ValueError(f"Duplicate palette color {hex_val}")
        palette_colors.add(hex_val.lower())
        if type(cnt) is not int or cnt <= 0:
            raise ValueError(f"Palette color {cid} must have positive count")
        palette_map[cid] = (hex_val.lower(), cnt)

    seen_regions: set[int] = set()
    actual_indices: dict[int, list[int]] = defaultdict(list)
    for index, reg in enumerate(regions):
        rid = reg.get("id")
        cid = reg.get("colorId")
        x, y, r, area = reg.get("x"), reg.get("y"), reg.get("r"), reg.get("area")
        if type(rid) is not int or rid in seen_regions or rid not in svg_fills:
            raise ValueError(f"Invalid or duplicate region id: {rid!r}")
        if type(cid) is not int or cid not in palette_map:
            raise ValueError(f"Region {rid} references unknown colorId {cid!r}")
        fill_hex, svg_cid = svg_fills[rid]
        if svg_cid is not None and svg_cid != cid:
            raise ValueError(f"Region {rid} data-color-id {svg_cid} mismatches colorId {cid}")
        expected_hex = palette_map[cid][0]
        if fill_hex != expected_hex:
            raise ValueError(
                f"Region {rid} fill {fill_hex} mismatches palette #{cid} ({expected_hex})"
            )
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y, r, area)):
            raise ValueError(f"Region {rid} has non-finite geometry")
        if not (0 <= x <= width and 0 <= y <= height and r > 0 and area > 0):
            raise ValueError(f"Region {rid} anchor out of bounds: ({x}, {y}, r={r}, area={area})")
        seen_regions.add(rid)
        actual_indices[cid].append(index)

    for cid, (_, declared_count) in palette_map.items():
        expected = actual_indices[cid]
        if len(expected) != declared_count:
            raise ValueError(
                f"Palette #{cid} declared count {declared_count} != actual {len(expected)}"
            )
        # paint_level supplies zero-based array positions, not SVG region IDs.
        if "indices" in palette[cid - 1]:
            indices = palette[cid - 1]["indices"]
            if (not isinstance(indices, list) or any(type(i) is not int for i in indices)
                    or sorted(indices) != expected):
                raise ValueError(f"Palette #{cid} indices mismatch region ownership")

    auto_set = set(auto_regions)
    if len(auto_set) != len(auto_regions) or (seen_regions & auto_set):
        raise ValueError("autoRegions must contain unique IDs disjoint from regions")
    if (seen_regions | auto_set) != set(svg_fills):
        raise ValueError("regions + autoRegions must partition all SVG #fills paths")

    return level


def vectorize(image: Path) -> dict:
    """Produce a validated Level v2 dict from a redraw PNG."""
    return _convert(image, os.getenv("COLOR_EVENT_VECTORIZER", _DEFAULT_ENGINE))


def vectorize_flat(image: Path) -> dict:
    """Use for matching outline-free artwork, including offline samples."""
    return _convert(image, "tool.svg_s2e.flat_game:build_level")


def _fidelity_level(image: Path) -> dict:
    return _convert(image, "tool.svg_s2e.fidelity_game:build_level")


def vectorize_fidelity(image: Path) -> dict:
    """A fallback is local only. Never regenerate or spend a second quota slot."""
    try:
        level = _fidelity_level(image)
        # The gallery share limit is lower than the upload response limit.
        # Allow for the redrawModel field attached by the upload worker.
        size = len(json.dumps(level, separators=(",", ":"), ensure_ascii=False).encode())
        if size + 128 > SHARED_LEVEL_MAX_BYTES:
            raise ValueError("Level exceeds the community size limit")
        return level
    except Exception as exc:
        logging.getLogger(__name__).warning("Fidelity fallback: %s", type(exc).__name__)
    level = vectorize_flat(image)
    level["meta"]["fallbackFrom"] = "svg_s2e.fidelity"
    return level


def _convert(image: Path, engine_spec: str) -> dict:
    with _LOAD_LOCK:
        convert = _engine(engine_spec)
    raw = convert(image)
    if isinstance(raw, dict):
        return validate_level(raw)
    post_spec = _resolve_postprocess_spec(engine_spec)
    processed = _run_postprocess(post_spec, raw, image)
    return pack_level(
        processed,
        meta={"engine": engine_spec, "postprocess": post_spec},
    )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Validate an SVG or image against the Level v2 contract.")
    parser.add_argument("--check", type=Path, required=True, help="SVG file or redraw image to check")
    parser.add_argument("--out", type=Path, help="Optional path to write packed Level v2 JSON")
    args = parser.parse_args()
    target: Path = args.check
    if target.suffix.lower() == ".svg":
        level = pack_level(target.read_text(encoding="utf-8"), meta={"source": target.name})
    else:
        level = vectorize(target)

    radii = sorted(r["r"] for r in level["regions"])
    scale_390 = 390.0 / level["width"]
    tiny_390 = sum(1 for r in radii if r * scale_390 < 2.0)
    print(
        f"CONTRACT OK v{level['version']} | {level['width']}x{level['height']} | "
        f"ink={'yes' if level['hasInk'] else 'no'} | "
        f"colors={len(level['palette'])} | "
        f"regions={len(level['regions'])} | "
        f"auto={len(level['autoRegions'])} | "
        f"tiny(r<2px@390w)={tiny_390} | "
        f"median_r={radii[len(radii)//2]:.1f}"
    )
    if args.out:
        args.out.write_text(json.dumps(level, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    _cli()

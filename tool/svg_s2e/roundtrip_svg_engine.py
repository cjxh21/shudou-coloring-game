#!/usr/bin/env python3
"""Fit SVG primitives to monochrome ink chains or a shared graph of color regions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import centerline_svg as cl
from planar_fit import fit_edge, fmt, line_equation, path_d


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_rgb(image_path: str | Path) -> np.ndarray:
    img = Image.open(image_path)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        img = img.convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _estimate_sw_cv2(mask: np.ndarray, skel: np.ndarray) -> float:
    if not np.any(skel):
        return 2.0
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    vals = dt[skel]
    vals = vals[vals > 0]
    if vals.size == 0:
        return 2.0
    # Distance to nearest 0-pixel is ~ half-width + 0.5 for integer pixel centers.
    return float(max(0.8, 2.0 * float(np.median(vals)) - 0.85))


def _extract_lineart_mask_cv2(
    gray_u8: np.ndarray,
    supersample: int = 1,
    ink_thresh: float = 180.0,
    min_component_area: int = 6,
    close_holes: bool = False,
) -> Tuple[np.ndarray, float]:
    """Extract clean dark lineart mask with optional supersampling."""
    scale = max(1, int(supersample))
    if scale > 1:
        h, w = gray_u8.shape
        work = cv2.resize(gray_u8, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    else:
        work = gray_u8

    # Combine global threshold with light local contrast protection for noisy/faint lines.
    work_f = work.astype(np.float32)
    otsu_val, _ = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # For sparse lineart on white background, Otsu sits around 120-200.
    eff_thresh = min(max(float(otsu_val), 150.0), float(ink_thresh))

    k_size = max(15, 2 * int(round(12 * scale)) + 1)
    local_mean = cv2.boxFilter(work_f, -1, (k_size, k_size), borderType=cv2.BORDER_REPLICATE)
    mask = ((work_f < eff_thresh) & (work_f < local_mean - 14.0)) | (work_f < 110.0)
    mask_u8 = mask.astype(np.uint8)

    if close_holes:
        k3 = np.ones((3, 3), dtype=np.uint8)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k3)

    if min_component_area > 0:
        min_a = int(round(min_component_area * scale * scale))
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        keep = np.zeros(n_lbl, dtype=bool)
        for lbl in range(1, n_lbl):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_a:
                keep[lbl] = True
        mask_u8 = keep[labels].astype(np.uint8)

    return mask_u8.astype(bool), float(scale)


# ---------------------------------------------------------------------------
# Track A: Pure single-stroke centerline SVG
# ---------------------------------------------------------------------------

def _trace_ink_profile(
    chain: cl.Chain, coverage: np.ndarray, scale: float, width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover a subpixel centre and local width from each ink cross section."""
    p = (np.asarray(chain.points, dtype=float) + .5) / scale
    n = len(p)
    indices = np.arange(n)
    step = min(round(3 * scale), max(1, n // 4))
    prev = indices - step
    following = indices + step
    if chain.closed:
        prev %= n
        following %= n
    else:
        prev = np.maximum(prev, 0)
        following = np.minimum(following, n - 1)
    tangent = p[following] - p[prev]
    normal = tangent[:, ::-1] * [-1, 1]
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)

    # Integrate antialiasing too. Counting skeleton pixels as path length
    # overestimates the width of a diagonal by as much as sqrt(2).
    radius = .5 * width + 1.6
    steps = int(np.ceil(radius * 3))
    offsets = np.linspace(-radius, radius, 2 * steps + 1)
    widths = np.empty(n)
    for start in range(0, n, 16384):
        sl = slice(start, start + 16384)
        sample = p[sl, None, :] - .5 + normal[sl, None, :] * offsets[None, :, None]
        ink = cv2.remap(coverage, sample.astype(np.float32), None, cv2.INTER_LINEAR)
        mass = ink.sum(axis=1)
        widths[sl] = mass * (offsets[1] - offsets[0])
        shift = (ink * offsets).sum(axis=1) / np.maximum(mass, .01)
        p[sl] += normal[sl] * np.clip(shift[:, None], -.9, .9)
    return p, widths


def _align_straight_ends(
    traces: list[tuple[cl.Chain, np.ndarray]], scale: float,
    width: float, straight_tol: float,
) -> dict[int, np.ndarray]:
    """Intersect straight incident arms outside ambiguous junction pixels.

    Thinning a thick X may produce two nearby nodes. The pixels inside the
    crossing cannot distinguish its two lines, so infer the line from the
    exposed arm, then project or intersect it back at the original node.
    """
    incident = {}
    trim = round(max(3., 1.75 * width) * scale)
    for chain, points in traces:
        if chain.closed:
            continue
        reach = min(round((20 + 2 * width) * scale), len(points) // 2)
        if reach - trim < 6:
            continue
        for node, arm in ((chain.start_node, points), (chain.end_node, points[::-1])):
            core = arm[trim:reach]
            normal, rhs = line_equation(core)
            if np.max(np.abs(core @ normal - rhs)) > straight_tol * .35:
                continue
            dist = arm[:trim] @ normal - rhs
            if np.max(np.abs(dist)) > max(1., width):
                continue
            arm[:trim] -= dist[:, None] * normal
            if node is not None:
                incident.setdefault(node, []).append((arm, normal, rhs))

    corners = {}
    for node, group in incident.items():
        if len(group) < 2:
            continue
        arms, normals, rhs = zip(*group)
        point, _, rank, _ = np.linalg.lstsq(normals, rhs, rcond=.1)
        if rank == 2 and all(np.linalg.norm(point - a[0]) < width for a in arms):
            corners[node] = point
            for arm in arms:
                arm[0] = point
    return corners


def vectorize_track_a(
    image_path: str | Path,
    stroke_mode: str = "scaled",
    stroke_width: Optional[float] = None,
    stroke_color: str = "#000000",
    supersample: int = 2,
    ink_thresh: float = 185.0,
    spur_len: int = 6,
    min_component_area: int = 4,
    close_holes: bool = False,
    merge_junctions: bool = True,
    max_merge_angle_deg: float = 42.0,
    corner_window: int = 5,
    corner_angle_deg: float = 36.0,
    straight_tol: float = 0.9,
    bezier_error_tol: float = 1.0,
    background: Optional[str] = "#FFFFFF",
) -> Tuple[str, Dict[str, Any]]:
    rgb = _load_rgb(image_path)
    orig_h, orig_w = rgb.shape[:2]
    gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    mask, scale = _extract_lineart_mask_cv2(
        gray_u8,
        supersample=supersample,
        ink_thresh=ink_thresh,
        min_component_area=min_component_area,
        close_holes=close_holes,
    )

    skel = cl.cleanup_staircases(cl.zhang_suen_thin(mask))
    skel = cl.prune_spurs(
        skel, max_spur_len=round(spur_len * scale),
        min_isolated_len=max(2, round(4 * scale)),
    )
    chains, nodes = cl.build_topology_and_chains(
        skel, merge_junctions=merge_junctions,
        max_merge_angle_deg=max_merge_angle_deg,
    )
    rough_width = _estimate_sw_cv2(mask, skel) / scale
    coverage = (255. - gray_u8.astype(np.float32)) / 255.
    traces = []
    widths = []
    for chain in chains:
        points, local_width = _trace_ink_profile(chain, coverage, scale, rough_width)
        traces.append((chain, points))
        widths.append(local_width)
    estimated = float(np.median(np.concatenate(widths))) if widths else rough_width
    corners = _align_straight_ends(traces, scale, estimated, straight_tol)
    # A stable stroke supports subpixel accuracy. Near crossings, variation
    # of the measured width bounds how precisely we can locate the ridge.
    min_error = max(.30, .08 * estimated)
    max_error = max(.50, .18 * estimated)
    paths = []
    closed_count = 0
    for (chain, points), profile in zip(traces, widths):
        # A miter can leave a short skeleton spur along its angle bisector.
        # Once the arms meet, omit traces contained in that corner's stroke.
        if any(
            node in corners and np.max(np.linalg.norm(points - corners[node], axis=1)) < estimated
            for node in (chain.start_node, chain.end_node)
        ):
            continue
        parts = fit_edge(
            points, closed=chain.closed, scale=scale * max(3, corner_window) / 5.,
            angle=corner_angle_deg, straight=straight_tol,
            tol=bezier_error_tol * min(max_error, min_error + profile.std()),
        )
        if parts:
            paths.append(path_d(parts, chain.closed))
            closed_count += int(chain.closed)

    if stroke_width is None:
        stroke_width = 2. if stroke_mode == "fixed" else max(1., round(estimated, 2))
    ve_attr = ' vector-effect="non-scaling-stroke"' if stroke_mode == "fixed" else ""
    path_lines = [
        f'  <path d="{d}" fill="none" stroke="{stroke_color}" '
        f'stroke-width="{fmt(stroke_width)}" stroke-linecap="round" '
        f'stroke-linejoin="round"{ve_attr} />'
        for d in paths
    ]
    st = {
        "estimated_stroke_width": round(estimated, 2),
        "used_stroke_width": round(stroke_width, 2),
        "num_paths": len(paths),
        "num_closed_loops": closed_count,
        "num_junctions": len(nodes),
        "num_line_cmds": sum(d.count("L ") for d in paths),
        "num_cubic_cmds": sum(d.count("C ") for d in paths),
        "num_arc_cmds": sum(d.count("A ") for d in paths),
        "skeleton_pixels": int(np.count_nonzero(skel)),
    }
    bg_line = ""
    if background:
        bg_line = f'  <rect x="0" y="0" width="{orig_w}" height="{orig_h}" fill="{background}" />\n'

    svg_text = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{orig_w}" height="{orig_h}" viewBox="0 0 {orig_w} {orig_h}">\n'
        f"{bg_line}"
        + "\n".join(path_lines)
        + ("\n" if path_lines else "")
        + "</svg>\n"
    )
    st.update({
        "mode": "track_a", "width": orig_w, "height": orig_h,
        "supersample": int(scale), "svg_bytes": len(svg_text.encode("utf-8")),
    })
    return svg_text, st


# ---------------------------------------------------------------------------
# Track B: shared planar edges for fills and ink
# ---------------------------------------------------------------------------

def _sample_region_color(rgb: np.ndarray, rmask_u8: np.ndarray) -> Tuple[int, int, int]:
    """Sample the interior of a mask for the portrait diagnostic scripts in qa/."""
    dt = cv2.distanceTransform(rmask_u8, cv2.DIST_L2, 5)
    max_d = float(dt.max())
    if max_d >= 3.0:
        core = dt >= max(1.8, max_d * 0.45)
    elif max_d >= 1.5:
        core = dt >= 1.2
    else:
        core = rmask_u8 > 0

    pixels = rgb[core]
    if pixels.shape[0] < 3:
        pixels = rgb[rmask_u8 > 0]
    med = np.median(pixels, axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def prepare_track_b(image_path: str | Path):
    """Expose a single default fit for multi-export jobs."""
    from planar_svg import prepare

    return prepare(_load_rgb(image_path))


def vectorize_track_b(
    image_path: str | Path,
    stroke_mode: str = "scaled",
    stroke_width: Optional[float] = None,
    stroke_color: str = "#000000",
    solid_radius_px: float = 5.5,
    min_region_area: int = 10,
    region_dilate_px: int = 2,
    approx_eps: float = 0.65,
    corner_angle_deg: float = 36.0,
    straight_tol: float = 0.85,
    bezier_error_tol: float = 1.0,
    spur_len: int = 5,
    background: str = "#FFFFFF",
    profile: str = "flat",
) -> Tuple[str, Dict[str, Any]]:
    """Vectorize a color image using a shared planar graph.

    region_dilate_px and approx_eps are accepted for compatibility only.
    Shared edges need neither mask dilation nor per-region approximation.
    """
    from planar_svg import vectorize

    return vectorize(
        _load_rgb(image_path),
        stroke_mode=stroke_mode,
        stroke_width=stroke_width,
        stroke_color=stroke_color,
        solid_radius_px=solid_radius_px,
        min_region_area=min_region_area,
        corner_angle_deg=corner_angle_deg,
        straight_tol=straight_tol,
        bezier_error_tol=bezier_error_tol,
        spur_len=spur_len,
        background=background,
        profile=profile,
    )


# ---------------------------------------------------------------------------
# Auto-detect & CLI
# ---------------------------------------------------------------------------

def detect_track(image_path: str | Path) -> str:
    """Return 'A' for pure lineart, 'B' for colored closed-region art."""
    rgb = _load_rgb(image_path)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    colored_ratio = float(np.count_nonzero(sat > 28)) / float(sat.size)
    return "B" if colored_ratio > 0.015 else "A"


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified SVG roundtrip engine (Track A + Track B).")
    parser.add_argument("input", help="Input PNG path")
    parser.add_argument("-o", "--output", required=True, help="Output SVG path")
    parser.add_argument("--track", choices=("auto", "A", "B"), default="auto")
    parser.add_argument("--stroke-mode", choices=("fixed", "scaled"), default="scaled")
    parser.add_argument("--stroke-width", type=float, default=None)
    parser.add_argument("--supersample", type=int, default=2)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    trk = detect_track(args.input) if args.track == "auto" else args.track
    if trk == "A":
        svg_text, stats = vectorize_track_a(
            args.input,
            stroke_mode=args.stroke_mode,
            stroke_width=args.stroke_width,
            supersample=args.supersample,
        )
    else:
        svg_text, stats = vectorize_track_b(
            args.input,
            stroke_mode=args.stroke_mode,
            stroke_width=args.stroke_width,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_text, encoding="utf-8")

    if args.json:
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    else:
        print(f"[roundtrip_svg_engine] track={trk} {args.input} -> {out_path} ({stats['svg_bytes']} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

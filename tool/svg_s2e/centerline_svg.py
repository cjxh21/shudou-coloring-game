#!/usr/bin/env python3
"""centerline_svg.py - Standalone single-stroke centerline SVG vectorizer.

Converts pure black-line raster PNGs into true single-centerline SVG paths:
  fill="none" stroke="#111113" stroke-linecap="round" stroke-linejoin="round"
with either fixed screen-pixel width (vector-effect="non-scaling-stroke") or
original image-pixel scaled width.

Pipeline:
  1. Adaptive binarization (optional 2x supersampling for anti-aliased edges)
  2. Pure-NumPy Zhang-Suen skeletonization + staircase cleanup + spur pruning
  3. 8-neighbor topology graph (deg=1 endpoints, clustered deg>=3 junctions),
     chain/loop extraction, and X/T junction straight-continuation merging
  4. Sharp corner detection (emits L segments, zero overshoot loops) +
     Philip Schneider least-squares cubic Bezier fitting (C commands)
  5. Clean SVG export (zero filled double-edge strips)

Dependencies: numpy, Pillow (stdlib otherwise). No cv2/skimage/scipy required.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# 1. Adaptive Binarization & Preprocessing
# ---------------------------------------------------------------------------


def _integral_mean(img: np.ndarray, radius: int) -> np.ndarray:
    """Fast box-filter local mean using a 2D integral image (pure NumPy)."""
    h, w = img.shape
    r = max(1, int(radius))
    padded = np.pad(img.astype(np.float64), ((r, r), (r, r)), mode="edge")
    sat = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.float64)
    sat[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    win = 2 * r + 1
    total = (
        sat[win : win + h, win : win + w]
        - sat[:h, win : win + w]
        - sat[win : win + h, :w]
        + sat[:h, :w]
    )
    return total / float(win * win)


def _otsu_threshold(gray: np.ndarray) -> float:
    """Compute Otsu global threshold on uint8-range grayscale array."""
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    sum_total = float(np.dot(np.arange(256, dtype=np.float64), hist))
    sum_bg = 0.0
    w_bg = 0.0
    max_var = -1.0
    threshold = 128.0
    for i in range(256):
        w_bg += hist[i]
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += i * hist[i]
        m_bg = sum_bg / w_bg
        m_fg = (sum_total - sum_bg) / w_fg
        var_between = w_bg * w_fg * (m_bg - m_fg) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = float(i)
    return threshold


def _remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove 8-connected foreground components smaller than min_area pixels."""
    if min_area <= 1:
        return mask
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    out = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        comp: List[Tuple[int, int]] = [(y0, x0)]
        visited[y0, x0] = True
        head = 0
        while head < len(comp):
            cy, cx = comp[head]
            head += 1
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = cx + dx
                    if nx < 0 or nx >= w:
                        continue
                    if mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        comp.append((ny, nx))
        if len(comp) >= min_area:
            for cy, cx in comp:
                out[cy, cx] = True
    return out


def _binary_close_3x3(mask: np.ndarray) -> np.ndarray:
    """Simple 1-pixel 3x3 morphological closing (dilate then erode)."""
    def _dilate(m: np.ndarray) -> np.ndarray:
        p = np.pad(m, 1, mode="constant", constant_values=False)
        out = np.zeros_like(m, dtype=bool)
        for dy in range(3):
            for dx in range(3):
                out |= p[dy : dy + m.shape[0], dx : dx + m.shape[1]]
        return out

    def _erode(m: np.ndarray) -> np.ndarray:
        p = np.pad(m, 1, mode="constant", constant_values=False)
        out = np.ones_like(m, dtype=bool)
        for dy in range(3):
            for dx in range(3):
                out &= p[dy : dy + m.shape[0], dx : dx + m.shape[1]]
        return out

    return _erode(_dilate(mask))


def load_grayscale(image_path: str | Path) -> np.ndarray:
    """Load an image as float64 grayscale in [0, 255], compositing alpha on white."""
    img = Image.open(image_path)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba).convert("L")
    else:
        img = img.convert("L")
    return np.asarray(img, dtype=np.float64)


def extract_black_line_mask(
    gray: np.ndarray,
    supersample: int = 1,
    adaptive_radius: int = 15,
    adaptive_offset: float = 18.0,
    min_component_area: int = 6,
    close_holes: bool = True,
) -> Tuple[np.ndarray, float]:
    """Extract binary mask of dark/black ink lines.

    Returns (binary_mask_bool, scale_factor).
    """
    scale = max(1, int(supersample))
    work = gray
    if scale > 1:
        h, w = gray.shape
        pil = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L")
        pil = pil.resize((w * scale, h * scale), resample=Image.Resampling.BICUBIC)
        work = np.asarray(pil, dtype=np.float64)

    r = adaptive_radius * scale
    local_mean = _integral_mean(work, r)
    otsu = _otsu_threshold(work)
    global_dark_cap = min(max(otsu, 110.0), 210.0)
    mask = (work < (local_mean - adaptive_offset)) & (work < global_dark_cap)

    if close_holes:
        mask = _binary_close_3x3(mask)
    if min_component_area > 0:
        mask = _remove_small_components(mask, min_component_area * scale * scale)
    return mask, float(scale)


def estimate_stroke_width(mask: np.ndarray, skeleton: np.ndarray) -> float:
    """Estimate median stroke width in mask pixels via fast chamfer distance."""
    h, w = mask.shape
    if not np.any(skeleton):
        return 2.0
    inf = 1e6
    dist = np.where(mask, inf, 0.0).astype(np.float32)
    for y in range(h):
        row = dist[y]
        if y > 0:
            prev = dist[y - 1]
            row = np.minimum(row, prev + 1.0)
            if w > 1:
                row[1:] = np.minimum(row[1:], prev[:-1] + 1.4142)
                row[:-1] = np.minimum(row[:-1], prev[1:] + 1.4142)
        for x in range(1, w):
            if row[x - 1] + 1.0 < row[x]:
                row[x] = row[x - 1] + 1.0
        dist[y] = row
    for y in range(h - 1, -1, -1):
        row = dist[y]
        if y < h - 1:
            nxt = dist[y + 1]
            row = np.minimum(row, nxt + 1.0)
            if w > 1:
                row[1:] = np.minimum(row[1:], nxt[:-1] + 1.4142)
                row[:-1] = np.minimum(row[:-1], nxt[1:] + 1.4142)
        for x in range(w - 2, -1, -1):
            if row[x + 1] + 1.0 < row[x]:
                row[x] = row[x + 1] + 1.0
        dist[y] = row

    skel_dists = dist[skeleton]
    valid = skel_dists[skel_dists > 0]
    if valid.size == 0:
        return 2.0
    return float(max(1.0, 2.0 * float(np.median(valid)) - 0.5))


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Zhang-Suen Skeletonization & Spur Pruning
# ---------------------------------------------------------------------------


def zhang_suen_thin(mask: np.ndarray, max_iter: int = 500) -> np.ndarray:
    """Vectorized pure-NumPy Zhang-Suen thinning to 1-pixel centerline."""
    img = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            c = img[1:-1, 1:-1]
            p2 = img[0:-2, 1:-1]
            p3 = img[0:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, 0:-2]
            p8 = img[1:-1, 0:-2]
            p9 = img[0:-2, 0:-2]

            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9

            if step == 0:
                cond = (
                    (c == 1)
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & ((p2 * p4 * p6) == 0)
                    & ((p4 * p6 * p8) == 0)
                )
            else:
                cond = (
                    (c == 1)
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & ((p2 * p4 * p8) == 0)
                    & ((p2 * p6 * p8) == 0)
                )

            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].astype(bool)


def _ring_is_connected(p2: int, p3: int, p4: int, p5: int, p6: int, p7: int, p8: int, p9: int) -> bool:
    """Return True if all foreground pixels in the 3x3 8-ring form 1 8-component."""
    pts = [
        (0, 1) if p2 else None,
        (0, 2) if p3 else None,
        (1, 2) if p4 else None,
        (2, 2) if p5 else None,
        (2, 1) if p6 else None,
        (2, 0) if p7 else None,
        (1, 0) if p8 else None,
        (0, 0) if p9 else None,
    ]
    active = [p for p in pts if p is not None]
    if len(active) <= 1:
        return True
    seen = {active[0]}
    stack = [active[0]]
    active_set = set(active)
    while stack:
        cy, cx = stack.pop()
        for ny, nx in active_set:
            if (ny, nx) not in seen and abs(ny - cy) <= 1 and abs(nx - cx) <= 1:
                seen.add((ny, nx))
                stack.append((ny, nx))
    return len(seen) == len(active_set)


def cleanup_staircases(skel: np.ndarray) -> np.ndarray:
    """Remove redundant 1px L-corner pixels created by diagonal staircases.

    Strictly preserves 8-connectivity in the local 3x3 ring and never erodes endpoints.
    """
    out = np.pad(skel.astype(np.uint8), 1, mode="constant", constant_values=0)
    ys, xs = np.nonzero(out[1:-1, 1:-1])
    for y_off, x_off in zip(ys.tolist(), xs.tolist()):
        y = y_off + 1
        x = x_off + 1
        if out[y, x] == 0:
            continue
        p2, p3, p4 = int(out[y - 1, x]), int(out[y - 1, x + 1]), int(out[y, x + 1])
        p5, p6, p7 = int(out[y + 1, x + 1]), int(out[y + 1, x]), int(out[y + 1, x - 1])
        p8, p9 = int(out[y, x - 1]), int(out[y - 1, x - 1])
        is_elbow = (
            (p2 and p4 and not p6 and not p8)
            or (p4 and p6 and not p8 and not p2)
            or (p6 and p8 and not p2 and not p4)
            or (p8 and p2 and not p4 and not p6)
        )
        if not is_elbow:
            continue
        if _ring_is_connected(p2, p3, p4, p5, p6, p7, p8, p9):
            out[y, x] = 0
    return out[1:-1, 1:-1].astype(bool)


def _neighbor_count(skel: np.ndarray) -> np.ndarray:
    """8-neighbor count for every pixel in boolean skeleton."""
    p = np.pad(skel.astype(np.uint8), 1, mode="constant", constant_values=0)
    return (
        p[0:-2, 0:-2] + p[0:-2, 1:-1] + p[0:-2, 2:]
        + p[1:-1, 0:-2]                 + p[1:-1, 2:]
        + p[2:, 0:-2]   + p[2:, 1:-1]   + p[2:, 2:]
    ) * skel.astype(np.uint8)


_NEIGHBORS_8: Tuple[Tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


def _get_neighbors(skel: np.ndarray, y: int, x: int) -> List[Tuple[int, int]]:
    h, w = skel.shape
    res: List[Tuple[int, int]] = []
    for dy, dx in _NEIGHBORS_8:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w and skel[ny, nx]:
            res.append((ny, nx))
    return res


def prune_spurs(
    skel: np.ndarray,
    max_spur_len: int = 8,
    min_isolated_len: int = 6,
    max_passes: int = 4,
) -> np.ndarray:
    """Prune short dead-end hair spurs attached to junctions (deg>=3)
    and tiny isolated line fragments.
    """
    out = skel.copy()
    if max_spur_len <= 0:
        return out
    for _ in range(max_passes):
        deg = _neighbor_count(out)
        endpoints = list(zip(*np.nonzero(out & (deg == 1))))
        removed_any = False
        for ey, ex in endpoints:
            if not out[ey, ex]:
                continue
            path: List[Tuple[int, int]] = [(ey, ex)]
            prev: Optional[Tuple[int, int]] = None
            cur = (ey, ex)
            hit_junction = False
            hit_endpoint = False
            while len(path) <= max_spur_len + 1:
                nbrs = [n for n in _get_neighbors(out, cur[0], cur[1]) if n != prev]
                if not nbrs:
                    hit_endpoint = True
                    break
                if len(nbrs) >= 2:
                    hit_junction = True
                    break
                nxt = nbrs[0]
                if deg[nxt[0], nxt[1]] >= 3:
                    hit_junction = True
                    break
                path.append(nxt)
                prev = cur
                cur = nxt
                if deg[cur[0], cur[1]] == 1:
                    hit_endpoint = True
                    break
            if hit_junction and len(path) <= max_spur_len:
                for py, px in path:
                    out[py, px] = False
                removed_any = True
            elif hit_endpoint and len(path) < min_isolated_len:
                for py, px in path:
                    out[py, px] = False
                removed_any = True
        if not removed_any:
            break
    return out


# ---------------------------------------------------------------------------
# 3. Topology Graph, Chain Extraction & Junction Straight Continuation
# ---------------------------------------------------------------------------


@dataclass
class Chain:
    points: List[Tuple[float, float]]
    closed: bool = False
    start_node: Optional[int] = None
    end_node: Optional[int] = None


def _cluster_junctions(
    skel: np.ndarray,
    deg: np.ndarray,
) -> Tuple[Dict[Tuple[int, int], int], Dict[int, Tuple[float, float]]]:
    """Group adjacent deg>=3 pixels into single junction node IDs."""
    j_mask = skel & (deg >= 3)
    h, w = skel.shape
    visited = np.zeros((h, w), dtype=bool)
    pixel_to_node: Dict[Tuple[int, int], int] = {}
    node_pos: Dict[int, Tuple[float, float]] = {}
    next_id = 0

    ys, xs = np.nonzero(j_mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        cluster: List[Tuple[int, int]] = []
        q: deque[Tuple[int, int]] = deque([(y0, x0)])
        visited[y0, x0] = True
        while q:
            cy, cx = q.popleft()
            cluster.append((cy, cx))
            for dy, dx in _NEIGHBORS_8:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and j_mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        nid = next_id
        next_id += 1
        mean_y = sum(p[0] for p in cluster) / len(cluster)
        mean_x = sum(p[1] for p in cluster) / len(cluster)
        node_pos[nid] = (mean_x, mean_y)
        for p in cluster:
            pixel_to_node[p] = nid
    return pixel_to_node, node_pos


def _unit_tangent_from_start(pts: Sequence[Tuple[float, float]], k: int = 6) -> Tuple[float, float]:
    """Estimate unit outgoing tangent vector from the start of a polyline."""
    if len(pts) < 2:
        return (1.0, 0.0)
    idx = min(len(pts) - 1, max(1, k))
    dx = pts[idx][0] - pts[0][0]
    dy = pts[idx][1] - pts[0][1]
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        dx = pts[1][0] - pts[0][0]
        dy = pts[1][1] - pts[0][1]
        norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return (1.0, 0.0)
    return (dx / norm, dy / norm)


def build_topology_and_chains(
    skel: np.ndarray,
    merge_junctions: bool = True,
    max_merge_angle_deg: float = 42.0,
) -> Tuple[List[Chain], Dict[int, Tuple[float, float]]]:
    """Extract clean open chains and closed loops, with X/T straight continuation."""
    deg = _neighbor_count(skel)
    pixel_to_node, node_pos = _cluster_junctions(skel, deg)

    ep_ys, ep_xs = np.nonzero(skel & (deg == 1))
    next_id = max(node_pos.keys(), default=-1) + 1
    endpoint_nodes = set()
    for y, x in zip(ep_ys.tolist(), ep_xs.tolist()):
        if (y, x) not in pixel_to_node:
            pixel_to_node[(y, x)] = next_id
            node_pos[next_id] = (float(x), float(y))
            endpoint_nodes.add(next_id)
            next_id += 1

    visited_edge_pixels: set[Tuple[int, int]] = set()
    visited_node_edges: set[Tuple[int, Tuple[int, int]]] = set()
    chains: List[Chain] = []

    def _trace_from_node(nid: int, start_px: Tuple[int, int], first_step: Tuple[int, int]) -> Optional[Chain]:
        if (nid, first_step) in visited_node_edges:
            return None
        if first_step in pixel_to_node and pixel_to_node[first_step] == nid:
            return None
        pts: List[Tuple[float, float]] = [node_pos[nid]]
        visited_node_edges.add((nid, first_step))

        if first_step in pixel_to_node:
            other_nid = pixel_to_node[first_step]
            pts.append(node_pos[other_nid])
            visited_node_edges.add((other_nid, start_px))
            return Chain(points=pts, closed=False, start_node=nid, end_node=other_nid)

        cur = first_step
        prev = start_px
        end_nid: Optional[int] = None
        while True:
            pts.append((float(cur[1]), float(cur[0])))
            visited_edge_pixels.add(cur)
            nbrs = _get_neighbors(skel, cur[0], cur[1])
            node_nbrs = [n for n in nbrs if n in pixel_to_node and n != prev]
            if node_nbrs:
                target = node_nbrs[0]
                end_nid = pixel_to_node[target]
                if not (end_nid == nid and len(pts) <= 2):
                    visited_node_edges.add((end_nid, cur))
                    pts.append(node_pos[end_nid])
                    break
            next_candidates = [n for n in nbrs if n != prev and n not in visited_edge_pixels and n not in pixel_to_node]
            if not next_candidates:
                any_node = [n for n in nbrs if n in pixel_to_node and (n != start_px or len(pts) > 3)]
                if any_node:
                    end_nid = pixel_to_node[any_node[0]]
                    visited_node_edges.add((end_nid, cur))
                    pts.append(node_pos[end_nid])
                break
            prev = cur
            cur = next_candidates[0]
        if len(pts) < 2:
            return None
        return Chain(points=pts, closed=(end_nid == nid and len(pts) >= 4), start_node=nid, end_node=end_nid)

    for (py, px), nid in list(pixel_to_node.items()):
        for ny, nx in _get_neighbors(skel, py, px):
            ch = _trace_from_node(nid, (py, px), (ny, nx))
            if ch is not None:
                chains.append(ch)

    ys, xs = np.nonzero(skel)
    for y, x in zip(ys.tolist(), xs.tolist()):
        p = (y, x)
        if p in pixel_to_node or p in visited_edge_pixels:
            continue
        pts: List[Tuple[float, float]] = [(float(x), float(y))]
        visited_edge_pixels.add(p)
        cur = p
        prev: Optional[Tuple[int, int]] = None
        while True:
            nbrs = [n for n in _get_neighbors(skel, cur[0], cur[1]) if n != prev and n not in pixel_to_node]
            unvisited = [n for n in nbrs if n not in visited_edge_pixels]
            if not unvisited:
                break
            nxt = unvisited[0]
            visited_edge_pixels.add(nxt)
            pts.append((float(nxt[1]), float(nxt[0])))
            prev = cur
            cur = nxt
        if len(pts) >= 4:
            dx = pts[-1][0] - pts[0][0]
            dy = pts[-1][1] - pts[0][1]
            is_closed = math.hypot(dx, dy) <= 2.5
            chains.append(Chain(points=pts, closed=is_closed))
        elif len(pts) >= 2:
            chains.append(Chain(points=pts, closed=False))

    if merge_junctions:
        chains = _merge_collinear_at_junctions(chains, node_pos, endpoint_nodes, max_merge_angle_deg)

    return chains, node_pos


def _merge_collinear_at_junctions(
    chains: List[Chain],
    node_pos: Dict[int, Tuple[float, float]],
    endpoint_nodes: set[int],
    max_merge_angle_deg: float,
) -> List[Chain]:
    """At each junction node (deg>=3), greedily pair most collinear incident
    chains so X-crossings become 2 continuous lines and T-junctions keep the
    crossbar unbroken.
    """
    cos_thresh = -math.cos(math.radians(max_merge_angle_deg))
    alive = [True] * len(chains)

    junction_ids = [nid for nid in node_pos.keys() if nid not in endpoint_nodes]
    for jid in junction_ids:
        while True:
            inc: List[Tuple[int, bool, Tuple[float, float]]] = []
            for idx, ch in enumerate(chains):
                if not alive[idx] or ch.closed:
                    continue
                if ch.start_node == jid:
                    t = _unit_tangent_from_start(ch.points, k=8)
                    inc.append((idx, True, t))
                if ch.end_node == jid:
                    t = _unit_tangent_from_start(list(reversed(ch.points)), k=8)
                    inc.append((idx, False, t))
            if len(inc) < 2:
                break

            best_pair: Optional[Tuple[int, int, float]] = None
            for i in range(len(inc)):
                for j in range(i + 1, len(inc)):
                    ci, _, ti = inc[i]
                    cj, _, tj = inc[j]
                    if ci == cj:
                        continue
                    dot = ti[0] * tj[0] + ti[1] * tj[1]
                    if dot <= cos_thresh:
                        if best_pair is None or dot < best_pair[2]:
                            best_pair = (i, j, dot)
            if best_pair is None:
                break

            i, j, _ = best_pair
            ci, si, _ = inc[i]
            cj, sj, _ = inc[j]
            ch_a = chains[ci]
            ch_b = chains[cj]

            pts_a = list(reversed(ch_a.points)) if si else list(ch_a.points)
            start_a = ch_a.end_node if si else ch_a.start_node

            pts_b = list(ch_b.points) if sj else list(reversed(ch_b.points))
            end_b = ch_b.end_node if sj else ch_b.start_node

            merged_pts = pts_a + pts_b[1:]
            is_closed = (start_a is not None and start_a == end_b and len(merged_pts) >= 4)
            chains[ci] = Chain(points=merged_pts, closed=is_closed, start_node=start_a, end_node=end_b)
            alive[cj] = False

    return [ch for idx, ch in enumerate(chains) if alive[idx]]


# ---------------------------------------------------------------------------
# 4. Geometric Primitive Fitting: RDP + Global TLS Line + Intersection + Bezier
# ---------------------------------------------------------------------------


@dataclass
class _LineModel:
    """Implicit unit-normal line: a*x + b*y = c, with a^2 + b^2 = 1."""
    a: float
    b: float
    c: float
    tx: float
    ty: float
    mx: float
    my: float
    max_dev: float
    rms_dev: float


def _point_to_line_dist_arr(pts: np.ndarray, line: _LineModel) -> np.ndarray:
    return np.abs(pts[:, 0] * line.a + pts[:, 1] * line.b - line.c)


def _fit_line_tls(pts: np.ndarray) -> _LineModel:
    """Total Least Squares (PCA eigenvector) line fit: a*x + b*y = c."""
    n = len(pts)
    if n < 2:
        p = pts[0] if n == 1 else np.array([0.0, 0.0])
        return _LineModel(0.0, 1.0, float(p[1]), 1.0, 0.0, float(p[0]), float(p[1]), 0.0, 0.0)
    mean = np.mean(pts, axis=0)
    centered = pts - mean
    if n == 2:
        d = pts[1] - pts[0]
        norm = float(np.hypot(d[0], d[1]))
        if norm < 1e-9:
            tx, ty = 1.0, 0.0
        else:
            tx, ty = float(d[0] / norm), float(d[1] / norm)
    else:
        cov = centered.T @ centered
        # Closed-form principal eigenvector of 2x2 symmetric covariance matrix
        cxx, cxy, cyy = float(cov[0, 0]), float(cov[0, 1]), float(cov[1, 1])
        theta = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
        tx, ty = math.cos(theta), math.sin(theta)
    # Orient tangent to agree with overall start -> end direction
    chord = pts[-1] - pts[0]
    if tx * float(chord[0]) + ty * float(chord[1]) < 0.0:
        tx, ty = -tx, -ty
    a, b = -ty, tx
    mx, my = float(mean[0]), float(mean[1])
    c = a * mx + b * my
    dists = np.abs(pts[:, 0] * a + pts[:, 1] * b - c)
    max_dev = float(np.max(dists)) if len(dists) else 0.0
    rms_dev = float(np.sqrt(np.mean(dists ** 2))) if len(dists) else 0.0
    return _LineModel(a=a, b=b, c=c, tx=tx, ty=ty, mx=mx, my=my, max_dev=max_dev, rms_dev=rms_dev)


def _trim_interior(pts: np.ndarray, trim_frac: float = 0.14, max_trim: int = 4) -> np.ndarray:
    """Trim junction/corner-pulled endpoints before fitting a global line."""
    n = len(pts)
    if n < 8:
        return pts
    k = max(1, min(max_trim, int(round(n * trim_frac))))
    if n - 2 * k < 4:
        return pts
    return pts[k : n - k]


def _refine_points_along_normal(
    pts: np.ndarray,
    nx: float,
    ny: float,
    gray_ref: np.ndarray,
    half_span: float = 1.6,
    samples: int = 9,
) -> np.ndarray:
    """Subpixel bilinear ink-intensity centroid refinement along fixed normal (nx, ny)."""
    h, w = gray_ref.shape
    ink = np.clip(255.0 - gray_ref.astype(np.float64), 0.0, 255.0)
    offsets = np.linspace(-half_span, half_span, samples)
    out = pts.copy()
    for i in range(len(pts)):
        px, py = float(pts[i, 0]), float(pts[i, 1])
        xs = np.clip(px - 0.5 + offsets * nx, 0.0, float(w - 1))
        ys = np.clip(py - 0.5 + offsets * ny, 0.0, float(h - 1))
        x0 = np.floor(xs).astype(np.int32)
        y0 = np.floor(ys).astype(np.int32)
        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)
        fx = xs - x0
        fy = ys - y0
        vals = (
            ink[y0, x0] * (1.0 - fx) * (1.0 - fy)
            + ink[y0, x1] * fx * (1.0 - fy)
            + ink[y1, x0] * (1.0 - fx) * fy
            + ink[y1, x1] * fx * fy
        )
        wsum = float(np.sum(vals))
        if wsum > 30.0:
            delta = float(np.dot(offsets, vals) / wsum)
            delta = max(-0.9, min(0.9, delta))
            out[i, 0] = px + delta * nx
            out[i, 1] = py + delta * ny
    return out


def _intersect_lines(l1: _LineModel, l2: _LineModel, min_sin_angle: float = 0.2079) -> Optional[np.ndarray]:
    """Analytical intersection of a1*x+b1*y=c1 and a2*x+b2*y=c2.

    min_sin_angle=sin(12 deg)=0.2079 prevents nearly parallel blow-ups.
    """
    det = l1.a * l2.b - l2.a * l1.b
    if abs(det) < min_sin_angle:
        return None
    x = (l1.c * l2.b - l2.c * l1.b) / det
    y = (l1.a * l2.c - l2.a * l1.c) / det
    return np.array([x, y], dtype=np.float64)


def _rdp_indices(pts: np.ndarray, eps: float) -> List[int]:
    """Iterative Ramer-Douglas-Peucker simplification returning sorted vertex indices."""
    n = len(pts)
    if n <= 2:
        return list(range(n))
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: List[Tuple[int, int]] = [(0, n - 1)]
    eps_sq = eps * eps
    while stack:
        lo, hi = stack.pop()
        if hi <= lo + 1:
            continue
        p0 = pts[lo]
        p1 = pts[hi]
        d = p1 - p0
        seg_len_sq = float(d[0] * d[0] + d[1] * d[1])
        interior = pts[lo + 1 : hi]
        if seg_len_sq < 1e-12:
            diff = interior - p0
            dists_sq = diff[:, 0] ** 2 + diff[:, 1] ** 2
        else:
            rel = interior - p0
            cross = rel[:, 0] * d[1] - rel[:, 1] * d[0]
            dists_sq = (cross ** 2) / seg_len_sq
        rel_idx = int(np.argmax(dists_sq))
        max_d_sq = float(dists_sq[rel_idx])
        if max_d_sq > eps_sq:
            split = lo + 1 + rel_idx
            keep[split] = True
            stack.append((lo, split))
            stack.append((split, hi))
    return [int(i) for i in np.nonzero(keep)[0]]


def _signed_turn_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    """Signed turning angle in degrees from vector v1 to v2 in (-180, 180]."""
    n1 = float(np.hypot(v1[0], v1[1]))
    n2 = float(np.hypot(v2[0], v2[1]))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cross = float(v1[0] * v2[1] - v1[1] * v2[0])
    dot = float(v1[0] * v2[0] + v1[1] * v2[1])
    return math.degrees(math.atan2(cross, dot))


def _line_dir_angle_deg(l1: _LineModel, l2: _LineModel) -> float:
    """Acute/oriented angle between two line unit tangents (ignoring sign flip)."""
    dot = max(-1.0, min(1.0, abs(l1.tx * l2.tx + l1.ty * l2.ty)))
    return math.degrees(math.acos(dot))


def _detect_corners(
    pts: np.ndarray,
    closed: bool = False,
    window: int = 5,
    angle_deg: float = 40.0,
) -> List[int]:
    """Detect sharp corner indices along a polyline using windowed turning angle."""
    n = len(pts)
    if n < 2 * window + 1:
        return []
    angles = np.zeros(n, dtype=np.float64)
    w = max(2, min(window, n // 3))

    indices = range(n) if closed else range(w, n - w)
    for i in indices:
        if closed:
            p_prev = pts[(i - w) % n]
            p_curr = pts[i]
            p_next = pts[(i + w) % n]
        else:
            p_prev = pts[i - w]
            p_curr = pts[i]
            p_next = pts[i + w]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        n1 = float(np.hypot(v1[0], v1[1]))
        n2 = float(np.hypot(v2[0], v2[1]))
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles[i] = math.degrees(math.acos(cos_a))

    corners: List[int] = []
    suppression = max(3, w)
    for i in indices:
        if angles[i] < angle_deg:
            continue
        is_max = True
        for d in range(-suppression, suppression + 1):
            if d == 0:
                continue
            j = (i + d) % n if closed else i + d
            if not (0 <= j < n):
                continue
            if angles[j] > angles[i] or (angles[j] == angles[i] and j < i):
                is_max = False
                break
        if is_max:
            corners.append(i)
    return sorted(corners)


def _split_chain_rdp_and_corners(
    raw: np.ndarray,
    closed: bool,
    rdp_eps: float,
    corner_window: int,
    corner_angle_deg: float,
) -> List[np.ndarray]:
    """Split a polyline into clean geometric segment candidates using RDP + corner detection.

    Distinguishes sharp polygon corners (long straight runs or prominent angle jumps)
    from smooth uniform-curvature arcs/circles (short chords with consistent same-sign turns).
    """
    n = len(raw)
    if n < 2:
        return []
    if n == 2:
        return [raw.copy()]

    work = raw
    if closed:
        # Remove duplicate closing point if present
        if n >= 3 and float(np.hypot(raw[-1, 0] - raw[0, 0], raw[-1, 1] - raw[0, 1])) < 1e-3:
            work = raw[:-1]
            n = len(work)
        if n < 3:
            return [raw.copy()]
        # Rotate to start at the point farthest from point 0? Better: rotate to max-turning window point
        w_init = max(3, min(corner_window, n // 4))
        best_i = 0
        best_a = -1.0
        for i in range(n):
            v1 = work[i] - work[(i - w_init) % n]
            v2 = work[(i + w_init) % n] - work[i]
            ang = abs(_signed_turn_deg(v1, v2))
            if ang > best_a:
                best_a = ang
                best_i = i
        work = np.vstack([work[best_i:], work[:best_i]])
        rdp_input = np.vstack([work, work[:1]])
    else:
        rdp_input = work

    # Step 1: RDP simplification on the full chain
    idx_list = _rdp_indices(rdp_input, eps=rdp_eps)
    if closed and len(idx_list) >= 2 and idx_list[-1] == len(work):
        idx_list = idx_list[:-1]

    m = len(idx_list)
    if closed and m < 3:
        mid = n // 2
        return [work[: mid + 1], np.vstack([work[mid:], work[:1]])]
    if not closed and m <= 2:
        # Check if sliding-window finds any hidden sharp corner inside
        fb = _detect_corners(work, closed=False, window=max(3, corner_window), angle_deg=corner_angle_deg)
        if not fb:
            return [work]
        splits = sorted(set(c for c in fb if 0 < c < n - 1))
        segs: List[np.ndarray] = []
        prev = 0
        for si in splits:
            if si > prev:
                segs.append(work[prev : si + 1])
            prev = si
        if n - 1 > prev:
            segs.append(work[prev:])
        return segs

    # Step 2: Compute chord lengths and signed turning angles on RDP polygon
    v_pts = work[idx_list]
    turns = np.zeros(m, dtype=np.float64)
    prev_lens = np.zeros(m, dtype=np.float64)
    next_lens = np.zeros(m, dtype=np.float64)

    for i in range(m):
        if not closed and (i == 0 or i == m - 1):
            continue
        p_prev = v_pts[(i - 1) % m]
        p_curr = v_pts[i]
        p_next = v_pts[(i + 1) % m]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        prev_lens[i] = float(np.hypot(v1[0], v1[1]))
        next_lens[i] = float(np.hypot(v2[0], v2[1]))
        turns[i] = _signed_turn_deg(v1, v2)

    # Identify sharp corners vs smooth uniform-curvature arc vertices
    is_corner = np.zeros(m, dtype=bool)
    eff_corner_deg = max(22.0, min(corner_angle_deg, 38.0))
    for i in range(m):
        if not closed and (i == 0 or i == m - 1):
            continue
        abs_t = abs(turns[i])
        lp, ln = prev_lens[i], next_lens[i]
        if abs_t < eff_corner_deg * 0.65:
            continue

        # Smooth circle/arc guard: adjacent chords with consistent same-sign shallow turns
        # Covers both small circles (lp,ln <= 16) and large smooth circles/petals (lp,ln <= 55, abs_t < 42)
        is_smooth_arc = False
        if lp <= 55.0 and ln <= 55.0 and abs_t < 64.0:
            t_prev = turns[(i - 1) % m] if (closed or i - 1 > 0) else turns[i]
            t_next = turns[(i + 1) % m] if (closed or i + 1 < m - 1) else turns[i]
            same_sign_prev = (t_prev * turns[i] > 0) and (abs(t_prev) >= 8.0)
            same_sign_next = (t_next * turns[i] > 0) and (abs(t_next) >= 8.0)
            if lp <= 16.0 and ln <= 16.0:
                if same_sign_prev and same_sign_next:
                    if abs(abs(t_prev) - abs_t) < 22.0 and abs(abs(t_next) - abs_t) < 22.0:
                        is_smooth_arc = True
                elif (closed and m >= 6) and (same_sign_prev or same_sign_next):
                    neighbor_t = abs(t_prev) if same_sign_prev else abs(t_next)
                    if abs(neighbor_t - abs_t) < 16.0 and max(lp, ln) <= 13.0:
                        is_smooth_arc = True
            elif abs_t < 42.0 and same_sign_prev and same_sign_next:
                if abs(abs(t_prev) - abs_t) < 16.0 and abs(abs(t_next) - abs_t) < 16.0:
                    is_smooth_arc = True

        if is_smooth_arc:
            continue

        # Clear sharp corner
        if abs_t >= eff_corner_deg:
            is_corner[i] = True
        # Long-edge corner at slightly shallower angle (e.g., polygon mosaic obtuse junctions)
        elif abs_t >= eff_corner_deg * 0.72 and min(lp, ln) >= 22.0:
            is_corner[i] = True

    # Catch beveled corners: two adjacent vertices with short connector whose summed same-sign turn >= corner_angle_deg
    if not is_smooth_all(is_corner, m):
        pass
    for i in range(m):
        j = (i + 1) % m
        if not closed and j == 0:
            continue
        if is_corner[i] or is_corner[j]:
            continue
        conn_len = next_lens[i]
        if conn_len <= 10.0 and turns[i] * turns[j] > 0:
            # Verify flanking edges are meaningfully long (not a tiny circle)
            flank_l = prev_lens[i]
            flank_r = next_lens[j]
            if min(flank_l, flank_r) >= 18.0 and (abs(turns[i]) + abs(turns[j])) >= eff_corner_deg:
                # Pick the sharper of the two as the split vertex
                if abs(turns[i]) >= abs(turns[j]):
                    is_corner[i] = True
                else:
                    is_corner[j] = True

    corner_raw_indices = [idx_list[i] for i in range(m) if is_corner[i]]

    # Step 3: Build raw segments between corner splits
    segments: List[np.ndarray] = []
    if closed:
        if not corner_raw_indices:
            mid = n // 2
            segments.append(work[: mid + 1])
            segments.append(np.vstack([work[mid:], work[:1]]))
        else:
            c0 = corner_raw_indices[0]
            rot = np.vstack([work[c0:], work[:c0]])
            rel_splits = sorted(((c - c0) % n) for c in corner_raw_indices if c != c0)
            prev_i = 0
            for si in rel_splits:
                seg = rot[prev_i : si + 1]
                if len(seg) >= 2:
                    segments.append(seg)
                prev_i = si
            closing = np.vstack([rot[prev_i:], rot[:1]])
            if len(closing) >= 2:
                segments.append(closing)
    else:
        splits = sorted(set(c for c in corner_raw_indices if 0 < c < n - 1))
        prev_i = 0
        for si in splits:
            seg = work[prev_i : si + 1]
            if len(seg) >= 2:
                segments.append(seg)
            prev_i = si
        tail = work[prev_i:]
        if len(tail) >= 2:
            segments.append(tail)

    return segments


def is_smooth_all(arr: np.ndarray, m: int) -> bool:
    return m >= 6 and not bool(np.any(arr))


def _max_line_deviation(pts: np.ndarray) -> float:
    """Maximum perpendicular distance of interior points to segment (pts[0], pts[-1])."""
    if len(pts) <= 2:
        return 0.0
    p0 = pts[0]
    p1 = pts[-1]
    d = p1 - p0
    length = float(np.hypot(d[0], d[1]))
    if length < 1e-6:
        diffs = pts - p0
        return float(np.max(np.hypot(diffs[:, 0], diffs[:, 1])))
    rel = pts[1:-1] - p0
    cross = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
    return float(np.max(cross / length))


def _chord_length_parameterize(pts: np.ndarray) -> np.ndarray:
    n = len(pts)
    u = np.zeros(n, dtype=np.float64)
    if n > 1:
        segs = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        u[1:] = np.cumsum(segs)
        total = u[-1]
        if total > 1e-9:
            u /= total
        else:
            u = np.linspace(0.0, 1.0, n)
    return u


def _bezier_eval(bez: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], t: np.ndarray) -> np.ndarray:
    p0, p1, p2, p3 = bez
    mt = 1.0 - t
    return (
        (mt ** 3)[:, None] * p0
        + (3.0 * (mt ** 2) * t)[:, None] * p1
        + (3.0 * mt * (t ** 2))[:, None] * p2
        + (t ** 3)[:, None] * p3
    )


def _bezier_eval_pt(bez: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], t: float) -> np.ndarray:
    p0, p1, p2, p3 = bez
    mt = 1.0 - t
    return (mt ** 3) * p0 + 3 * (mt ** 2) * t * p1 + 3 * mt * (t ** 2) * p2 + (t ** 3) * p3


def _bezier_d1(bez: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], t: float) -> np.ndarray:
    p0, p1, p2, p3 = bez
    mt = 1.0 - t
    return 3 * (mt ** 2) * (p1 - p0) + 6 * mt * t * (p2 - p1) + 3 * (t ** 2) * (p3 - p2)


def _bezier_d2(bez: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], t: float) -> np.ndarray:
    p0, p1, p2, p3 = bez
    mt = 1.0 - t
    return 6 * mt * (p2 - 2 * p1 + p0) + 6 * t * (p3 - 2 * p2 + p1)


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.hypot(v[0], v[1]))
    if norm < 1e-9:
        return np.array([1.0, 0.0], dtype=np.float64)
    return v / norm


def _left_tangent(pts: np.ndarray, span: int = 3) -> np.ndarray:
    k = min(len(pts) - 1, max(1, span))
    return _normalize(pts[k] - pts[0])


def _right_tangent(pts: np.ndarray, span: int = 3) -> np.ndarray:
    k = min(len(pts) - 1, max(1, span))
    return _normalize(pts[-1 - k] - pts[-1])


def _center_tangent(pts: np.ndarray, idx: int) -> np.ndarray:
    v1 = pts[max(0, idx - 1)] - pts[idx]
    v2 = pts[idx] - pts[min(len(pts) - 1, idx + 1)]
    return _normalize((v1 + v2) * 0.5)


def _generate_bezier(
    pts: np.ndarray,
    u: np.ndarray,
    t_hat1: np.ndarray,
    t_hat2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Philip Schneider least-squares cubic Bezier control-point estimation."""
    p0 = pts[0]
    p3 = pts[-1]

    mt = 1.0 - u
    b0 = mt ** 3
    b1 = 3.0 * (mt ** 2) * u
    b2 = 3.0 * mt * (u ** 2)
    b3 = u ** 3

    a0 = t_hat1[None, :] * b1[:, None]
    a1 = t_hat2[None, :] * b2[:, None]

    c00 = float(np.sum(a0 * a0))
    c01 = float(np.sum(a0 * a1))
    c11 = float(np.sum(a1 * a1))

    rhs = pts - (b0 + b1)[:, None] * p0 - (b2 + b3)[:, None] * p3
    x0 = float(np.sum(a0 * rhs))
    x1 = float(np.sum(a1 * rhs))

    det_c = c00 * c11 - c01 * c01
    chord = float(np.hypot(p3[0] - p0[0], p3[1] - p0[1]))
    seg_third = chord / 3.0

    if abs(det_c) < 1e-9:
        alpha_l = seg_third
        alpha_r = seg_third
    else:
        alpha_l = (x0 * c11 - c01 * x1) / det_c
        alpha_r = (c00 * x1 - x0 * c01) / det_c

    eps = 1e-6 * max(chord, 1.0)
    if alpha_l < eps or alpha_r < eps or alpha_l > 2.2 * chord or alpha_r > 2.2 * chord:
        alpha_l = seg_third
        alpha_r = seg_third

    p1 = p0 + t_hat1 * alpha_l
    p2 = p3 + t_hat2 * alpha_r
    return (p0, p1, p2, p3)


def _reparameterize(
    pts: np.ndarray,
    u: np.ndarray,
    bez: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """One Newton-Raphson reparameterization pass."""
    u_prime = u.copy()
    for i in range(1, len(pts) - 1):
        ui = float(u[i])
        q = _bezier_eval_pt(bez, ui)
        q1 = _bezier_d1(bez, ui)
        q2 = _bezier_d2(bez, ui)
        diff = q - pts[i]
        num = float(np.dot(diff, q1))
        den = float(np.dot(q1, q1) + np.dot(diff, q2))
        if abs(den) > 1e-9:
            u_prime[i] = float(np.clip(ui - num / den, 0.0, 1.0))
    return u_prime


def _compute_max_error(
    pts: np.ndarray,
    u: np.ndarray,
    bez: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> Tuple[float, int]:
    q = _bezier_eval(bez, u)
    dists = np.sum((q - pts) ** 2, axis=1)
    idx = int(np.argmax(dists))
    return float(math.sqrt(dists[idx])), idx


def _bezier_is_nearly_straight(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    tol: float,
) -> bool:
    """Return True if both cubic control points and sampled curve lie close to chord (p0, p3)."""
    d = p3 - p0
    length = float(np.hypot(d[0], d[1]))
    if length < 1e-6:
        return True
    d1 = abs(float((p1[0] - p0[0]) * d[1] - (p1[1] - p0[1]) * d[0])) / length
    d2 = abs(float((p2[0] - p0[0]) * d[1] - (p2[1] - p0[1]) * d[0])) / length
    if max(d1, d2) <= tol:
        return True
    # Also check actual sampled curve deviation (catches tangent-aligned handles near corners)
    ts = np.linspace(0.0, 1.0, 9)
    q = _bezier_eval((p0, p1, p2, p3), ts)
    rel = q - p0
    curve_dev = float(np.max(np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]) / length))
    return curve_dev <= tol * 0.85


def _try_split_curve_at_corner(
    pts: np.ndarray,
    straight_tol: float,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """If a curve candidate actually spans a sharp corner between two straighter runs,
    return (left_pts, right_pts) split at the corner vertex; otherwise None.
    """
    n = len(pts)
    if n < 5:
        return None
    p0 = pts[0]
    p1 = pts[-1]
    d = p1 - p0
    chord_len = float(np.hypot(d[0], d[1]))
    if chord_len < 10.0:
        return None
    rel = pts[1:-1] - p0
    dists = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]) / chord_len
    k_rel = int(np.argmax(dists))
    max_d = float(dists[k_rel])
    k = k_rel + 1
    if max_d < max(1.8, straight_tol * 1.35):
        return None
    if k < 2 or k > n - 3:
        return None
    left = pts[: k + 1]
    right = pts[k:]
    len_l = float(np.hypot(left[-1, 0] - left[0, 0], left[-1, 1] - left[0, 1]))
    len_r = float(np.hypot(right[-1, 0] - right[0, 0], right[-1, 1] - right[0, 1]))
    if min(len_l, len_r) < 5.0:
        return None
    # Turning angle between flanking chord vectors
    turn = abs(_signed_turn_deg(left[-1] - left[0], right[-1] - right[0]))
    if turn < 26.0:
        return None
    dev_l = _max_line_deviation(left)
    dev_r = _max_line_deviation(right)
    # Require that splitting genuinely straightens at least both sides relative to the whole span
    if max(dev_l, dev_r) <= max(2.2, straight_tol * 1.9) and max(dev_l, dev_r) < max_d * 0.65:
        return left, right
    return None


def _fit_cubic_recursive(
    pts: np.ndarray,
    t_hat1: np.ndarray,
    t_hat2: np.ndarray,
    error_tol: float,
    straight_tol: float,
    depth: int = 0,
    max_depth: int = 10,
) -> List[Tuple[str, Tuple[float, ...]]]:
    """Recursively fit a genuinely curved segment with L (straight) or C (cubic Bezier)."""
    n = len(pts)
    if n <= 2:
        return [("L", (float(pts[-1, 0]), float(pts[-1, 1])))]

    if _max_line_deviation(pts) <= straight_tol:
        return [("L", (float(pts[-1, 0]), float(pts[-1, 1])))]

    downgrade_tol = max(0.65, straight_tol * 0.65)
    if n == 3 or depth >= max_depth:
        u = _chord_length_parameterize(pts)
        bez = _generate_bezier(pts, u, t_hat1, t_hat2)
        p0, p1, p2, p3 = bez
        if _bezier_is_nearly_straight(p0, p1, p2, p3, downgrade_tol):
            return [("L", (float(p3[0]), float(p3[1])))]
        return [("C", (float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), float(p3[0]), float(p3[1])))]

    u = _chord_length_parameterize(pts)
    bez = _generate_bezier(pts, u, t_hat1, t_hat2)
    max_err, split_idx = _compute_max_error(pts, u, bez)

    if max_err <= error_tol:
        p0, p1, p2, p3 = bez
        if _bezier_is_nearly_straight(p0, p1, p2, p3, downgrade_tol):
            return [("L", (float(p3[0]), float(p3[1])))]
        return [("C", (float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), float(p3[0]), float(p3[1])))]

    if max_err < error_tol * 4.0:
        for _ in range(4):
            u_prime = _reparameterize(pts, u, bez)
            bez_prime = _generate_bezier(pts, u_prime, t_hat1, t_hat2)
            err_prime, split_prime = _compute_max_error(pts, u_prime, bez_prime)
            if err_prime <= error_tol:
                p0, p1, p2, p3 = bez_prime
                if _bezier_is_nearly_straight(p0, p1, p2, p3, downgrade_tol):
                    return [("L", (float(p3[0]), float(p3[1])))]
                return [("C", (float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), float(p3[0]), float(p3[1])))]
            if err_prime >= max_err:
                break
            u, bez, max_err, split_idx = u_prime, bez_prime, err_prime, split_prime

    split_idx = max(1, min(n - 2, split_idx))
    t_center = _center_tangent(pts, split_idx)
    left = _fit_cubic_recursive(pts[: split_idx + 1], t_hat1, t_center, error_tol, straight_tol, depth + 1, max_depth)
    right = _fit_cubic_recursive(pts[split_idx:], -t_center, t_hat2, error_tol, straight_tol, depth + 1, max_depth)
    return left + right


def _smooth_open_interior(pts: np.ndarray, alpha: float = 0.30, iterations: int = 2) -> np.ndarray:
    """Gentle Laplacian smoothing that keeps start/end strictly pinned."""
    if len(pts) <= 4 or iterations <= 0:
        return pts.copy()
    out = pts.copy()
    for _ in range(iterations):
        nxt = out.copy()
        nxt[1:-1] = (1.0 - alpha) * out[1:-1] + 0.5 * alpha * (out[:-2] + out[2:])
        out = nxt
    return out


def _project_pt_to_line(pt: np.ndarray, line: _LineModel) -> np.ndarray:
    """Orthogonal projection of point onto implicit line a*x + b*y = c."""
    signed_d = float(pt[0] * line.a + pt[1] * line.b - line.c)
    return np.array([float(pt[0]) - signed_d * line.a, float(pt[1]) - signed_d * line.b], dtype=np.float64)


def _eval_line_candidate(
    pts: np.ndarray,
    straight_tol: float,
    gray_ref: Optional[np.ndarray] = None,
) -> Tuple[bool, _LineModel, np.ndarray]:
    """Classify a segment as LINE vs CURVE using global TLS on trimmed interior points."""
    n = len(pts)
    if n <= 2:
        return True, _fit_line_tls(pts), pts

    core = _trim_interior(pts, trim_frac=0.12, max_trim=4)
    line = _fit_line_tls(core)

    # Optional subpixel grayscale refinement along the true line normal
    if gray_ref is not None and n >= 6:
        refined_core = _refine_points_along_normal(core, line.a, line.b, gray_ref, half_span=1.6, samples=9)
        line = _fit_line_tls(refined_core)

    # Measure residual against the fitted line on ALL interior points (and chord-end distance)
    dists_core = _point_to_line_dist_arr(core, line)
    max_core = float(np.max(dists_core)) if len(dists_core) else 0.0
    rms_core = float(np.sqrt(np.mean(dists_core ** 2))) if len(dists_core) else 0.0

    seg_len = float(np.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1]))
    # Allow slightly higher max deviation on long straight lines with 1px staircase / T-junction pull
    if seg_len >= 38.0:
        tol_max = max(straight_tol * 2.1, 2.5)
        tol_rms = max(1.05, straight_tol * 1.05)
        tol_soft_max = max(3.2, straight_tol * 2.75)
    elif seg_len >= 18.0:
        tol_max = max(straight_tol * 1.45, 1.85)
        tol_rms = max(0.75, straight_tol * 0.90)
        tol_soft_max = max(2.8, straight_tol * 2.5)
    else:
        tol_max = max(straight_tol * 1.05, 1.05)
        tol_rms = max(0.75, straight_tol * 0.90)
        tol_soft_max = max(2.8, straight_tol * 2.5)

    is_line = (max_core <= tol_max) or (rms_core <= tol_rms and max_core <= tol_soft_max)
    if is_line and seg_len >= 12.0:
        # Also verify the segment doesn't bow consistently to one side (arc guard!)
        signed = core[:, 0] * line.a + core[:, 1] * line.b - line.c
        if len(core) >= 8:
            mid_mean = float(np.mean(signed[len(core) // 3 : 2 * len(core) // 3]))
            end_mean = 0.5 * (float(np.mean(signed[:2])) + float(np.mean(signed[-2:])))
            if abs(mid_mean - end_mean) > max(1.2, straight_tol * 1.25):
                is_line = False
    return is_line, line, pts


def _fmt(v: float) -> str:
    s = f"{v:.2f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


@dataclass
class _FittedSeg:
    kind: str  # "L" or "C"
    pts: np.ndarray
    start: np.ndarray
    end: np.ndarray
    line: Optional[_LineModel] = None


def fit_chain_to_svg_path(
    chain: Chain,
    scale: float = 1.0,
    corner_window: int = 5,
    corner_angle_deg: float = 40.0,
    straight_tol: float = 1.25,
    bezier_error_tol: float = 1.5,
    *,
    gray_ref: Optional[np.ndarray] = None,
) -> Tuple[str, int, int]:
    """Convert a Chain into a clean SVG path `d` string.

    Pipeline:
      1) RDP simplification + sliding-window corner detection (splits sharp corners
         while preserving smooth uniform-curvature arcs/circles).
      2) Global Total Least Squares (ax+by=c) line fit for straight candidates
         (with optional grayscale subpixel refinement along normal).
      3) Iterative collinear adjacent line merging (eliminates split straight edges
         and T-junction inward dents).
      4) Analytical line-line intersection at sharp corners (distance-guarded).
      5) Selective low-order cubic Bezier (C) only for genuinely curved segments.

    Returns (d_str, num_L_cmds, num_C_cmds).
    """
    raw = np.asarray(chain.points, dtype=np.float64) / float(scale)
    if len(raw) < 2:
        return "", 0, 0

    # Step 0: Fast global-straightness check for long open chains with minor crossing/junction wobble
    # (e.g. b03 BL/BR star arms: 116px chord with ~3.9px crossing wobble, ratio ~0.034).
    # Real curves (circles, S-beziers, petals) have sagitta/chord >> 0.05.
    if not chain.closed and len(raw) >= 4:
        p0_all, p1_all = raw[0], raw[-1]
        chord_all = float(np.hypot(p1_all[0] - p0_all[0], p1_all[1] - p0_all[1]))
        if chord_all >= 50.0:
            l_all = _fit_line_tls(raw)
            if (
                l_all.max_dev <= max(4.2, straight_tol * 2.8)
                and (l_all.max_dev / chord_all) <= 0.042
                and l_all.rms_dev <= max(1.85, straight_tol * 1.75)
            ):
                ps = _project_pt_to_line(p0_all, l_all)
                pe = _project_pt_to_line(p1_all, l_all)
                if float(np.hypot(ps[0] - p0_all[0], ps[1] - p0_all[1])) > 3.0:
                    ps = p0_all
                if float(np.hypot(pe[0] - p1_all[0], pe[1] - p1_all[1])) > 3.0:
                    pe = p1_all
                return f"M {_fmt(ps[0])} {_fmt(ps[1])} L {_fmt(pe[0])} {_fmt(pe[1])}", 1, 0

    eff_window = max(3, int(round(corner_window)))
    rdp_eps = max(1.25, min(2.2, straight_tol * 1.65))
    raw_segments = _split_chain_rdp_and_corners(
        raw,
        closed=chain.closed,
        rdp_eps=rdp_eps,
        corner_window=eff_window,
        corner_angle_deg=corner_angle_deg,
    )
    if not raw_segments:
        return "", 0, 0

    # Step 1: Classify each candidate segment as LINE (TLS) or CURVE
    fitted: List[_FittedSeg] = []
    for seg in raw_segments:
        if len(seg) < 2:
            continue
        is_line, line, _ = _eval_line_candidate(seg, straight_tol=straight_tol, gray_ref=gray_ref)
        fitted.append(
            _FittedSeg(
                kind="L" if is_line else "C",
                pts=seg,
                start=seg[0].copy(),
                end=seg[-1].copy(),
                line=line if is_line else None,
            )
        )
    if not fitted:
        return "", 0, 0

    # Step 1.2: Split any C segment that spans a sharp corner between two straighter runs
    # Prevents a single cubic Bezier from swallowing a 90°/sharp corner (e.g. b01 BR corner, b03 #457B9D).
    for _split_pass in range(3):
        split_any = False
        rebuilt: List[_FittedSeg] = []
        for s in fitted:
            if s.kind == "C":
                sp = _try_split_curve_at_corner(s.pts, straight_tol=straight_tol)
                if sp is not None:
                    left_pts, right_pts = sp
                    for sub in (left_pts, right_pts):
                        is_l, ln, _ = _eval_line_candidate(sub, straight_tol=straight_tol, gray_ref=gray_ref)
                        rebuilt.append(
                            _FittedSeg(
                                kind="L" if is_l else "C",
                                pts=sub,
                                start=sub[0].copy(),
                                end=sub[-1].copy(),
                                line=ln if is_l else None,
                            )
                        )
                    split_any = True
                    continue
            rebuilt.append(s)
        fitted = rebuilt
        if not split_any:
            break

    # Step 1.5: Absorb tiny T-junction / staircase jog segments (<= 7.5px) between collinear LINEs
    if len(fitted) >= 3:
        absorbed = True
        while absorbed and len(fitted) >= 3:
            absorbed = False
            n_f = len(fitted)
            for i in range(n_f if chain.closed else n_f - 2):
                i_prev = i
                i_mid = (i + 1) % n_f
                i_next = (i + 2) % n_f
                if i_prev == i_next:
                    continue
                s_p, s_m, s_n = fitted[i_prev], fitted[i_mid], fitted[i_next]
                if s_p.kind != "L" or s_n.kind != "L" or s_p.line is None or s_n.line is None:
                    continue
                len_m = float(np.hypot(s_m.end[0] - s_m.start[0], s_m.end[1] - s_m.start[1]))
                if len_m > 9.0:
                    continue
                ang = _line_dir_angle_deg(s_p.line, s_n.line)
                if ang > 16.0:
                    continue
                # Check perpendicular offset between the two flanking lines at midpoint
                mid_pt = 0.5 * (s_m.start + s_m.end)
                off_p = abs(float(mid_pt[0] * s_p.line.a + mid_pt[1] * s_p.line.b - s_p.line.c))
                off_n = abs(float(mid_pt[0] * s_n.line.a + mid_pt[1] * s_n.line.b - s_n.line.c))
                if max(off_p, off_n) <= max(2.6, straight_tol * 2.5):
                    merged_pts = np.vstack([s_p.pts, s_m.pts[1:], s_n.pts[1:]])
                    m_line = _fit_line_tls(_trim_interior(merged_pts, trim_frac=0.1, max_trim=4))
                    if m_line.rms_dev <= max(1.0, straight_tol * 1.1):
                        if i_mid > i_prev and i_next > i_mid:
                            fitted[i_prev : i_next + 1] = [
                                _FittedSeg(kind="L", pts=merged_pts, start=merged_pts[0].copy(), end=merged_pts[-1].copy(), line=m_line)
                            ]
                        else:
                            # Wrap-around case: rebuild cleanly
                            fitted[i_prev] = _FittedSeg(kind="L", pts=merged_pts, start=merged_pts[0].copy(), end=merged_pts[-1].copy(), line=m_line)
                            for drop_i in sorted({i_mid, i_next}, reverse=True):
                                fitted.pop(drop_i)
                        absorbed = True
                        break

    # Step 2: Merge collinear adjacent LINE segments iteratively (handles T-junction wobble)
    merge_tol = max(1.65, straight_tol * 1.75)
    changed = True
    while changed and len(fitted) >= 2:
        changed = False
        new_fitted: List[_FittedSeg] = []
        i = 0
        while i < len(fitted):
            if i + 1 < len(fitted) and fitted[i].kind == "L" and fitted[i + 1].kind == "L":
                s1, s2 = fitted[i], fitted[i + 1]
                assert s1.line is not None and s2.line is not None
                len1 = float(np.hypot(s1.end[0] - s1.start[0], s1.end[1] - s1.start[1]))
                len2 = float(np.hypot(s2.end[0] - s2.start[0], s2.end[1] - s2.start[1]))
                ang = _line_dir_angle_deg(s1.line, s2.line)
                ang_thresh = 12.0 if min(len1, len2) < 16.0 else 8.0
                if ang <= ang_thresh:
                    merged_pts = np.vstack([s1.pts, s2.pts[1:]])
                    ok_m, m_line, _ = _eval_line_candidate(merged_pts, straight_tol=max(straight_tol, merge_tol), gray_ref=gray_ref)
                    if ok_m and m_line.rms_dev <= max(1.05, straight_tol * 1.15):
                        new_fitted.append(
                            _FittedSeg(
                                kind="L",
                                pts=merged_pts,
                                start=merged_pts[0].copy(),
                                end=merged_pts[-1].copy(),
                                line=m_line,
                            )
                        )
                        i += 2
                        changed = True
                        continue
            new_fitted.append(fitted[i])
            i += 1
        fitted = new_fitted

        # Closed-loop wrap-around collinear merge (last + first)
        if chain.closed and len(fitted) >= 2 and fitted[0].kind == "L" and fitted[-1].kind == "L":
            s_last, s_first = fitted[-1], fitted[0]
            assert s_last.line is not None and s_first.line is not None
            len1 = float(np.hypot(s_last.end[0] - s_last.start[0], s_last.end[1] - s_last.start[1]))
            len2 = float(np.hypot(s_first.end[0] - s_first.start[0], s_first.end[1] - s_first.start[1]))
            ang = _line_dir_angle_deg(s_last.line, s_first.line)
            ang_thresh = 12.0 if min(len1, len2) < 16.0 else 8.0
            if ang <= ang_thresh:
                merged_pts = np.vstack([s_last.pts, s_first.pts[1:]])
                ok_m, m_line, _ = _eval_line_candidate(merged_pts, straight_tol=max(straight_tol, merge_tol), gray_ref=gray_ref)
                if ok_m and m_line.rms_dev <= max(1.05, straight_tol * 1.15):
                    fitted[0] = _FittedSeg(
                        kind="L",
                        pts=merged_pts,
                        start=merged_pts[0].copy(),
                        end=merged_pts[-1].copy(),
                        line=m_line,
                    )
                    fitted.pop()
                    changed = True

    # Step 2.5: Absorb short corner-chamfer / bridge segments between two long intersecting LINEs
    # Covers BOTH interior triples and closed-loop wrap-around boundaries (e.g. b01 BL ~5-7px chamfer,
    # b03 star-tip short chamfers).
    if len(fitted) >= 3:
        chamfer_absorbed = True
        while chamfer_absorbed and len(fitted) >= 3:
            chamfer_absorbed = False
            n_f = len(fitted)
            limit = n_f if chain.closed else n_f - 2
            for i in range(limit):
                i_prev = i
                i_mid = (i + 1) % n_f
                i_next = (i + 2) % n_f
                if i_prev == i_next or i_mid == i_prev or i_mid == i_next:
                    continue
                s_p, s_m, s_n = fitted[i_prev], fitted[i_mid], fitted[i_next]
                if s_p.kind != "L" or s_n.kind != "L" or s_p.line is None or s_n.line is None:
                    continue
                len_m = float(np.hypot(s_m.end[0] - s_m.start[0], s_m.end[1] - s_m.start[1]))
                if len_m > 12.0:
                    continue
                len_p = float(np.hypot(s_p.end[0] - s_p.start[0], s_p.end[1] - s_p.start[1]))
                len_n = float(np.hypot(s_n.end[0] - s_n.start[0], s_n.end[1] - s_n.start[1]))
                if min(len_p, len_n) < max(20.0, len_m * 2.0):
                    continue
                inter = _intersect_lines(s_p.line, s_n.line, min_sin_angle=0.2588)  # sin(15 deg)
                if inter is None:
                    continue
                mid_m = 0.5 * (s_m.start + s_m.end)
                d_inter = float(np.hypot(inter[0] - mid_m[0], inter[1] - mid_m[1]))
                if d_inter <= min(16.0, max(9.0, len_m * 2.2)):
                    s_p.end = inter.copy()
                    s_n.start = inter.copy()
                    fitted.pop(i_mid)
                    chamfer_absorbed = True
                    break

    # Step 3: Analytical line-line intersection at sharp corners (distance-guarded)
    num_segs = len(fitted)
    num_pairs = num_segs if chain.closed else num_segs - 1
    for i in range(num_pairs):
        j = (i + 1) % num_segs
        s1, s2 = fitted[i], fitted[j]
        if s1.kind != "L" or s2.kind != "L" or s1.line is None or s2.line is None:
            continue
        inter = _intersect_lines(s1.line, s2.line, min_sin_angle=0.2079)
        if inter is None:
            continue
        raw_corner = 0.5 * (s1.end + s2.start)
        dist = float(np.hypot(inter[0] - raw_corner[0], inter[1] - raw_corner[1]))
        len1 = float(np.hypot(s1.end[0] - s1.start[0], s1.end[1] - s1.start[1]))
        len2 = float(np.hypot(s2.end[0] - s2.start[0], s2.end[1] - s2.start[1]))
        max_guard = min(14.0, max(5.5, min(len1, len2) * 0.35))
        if dist <= max_guard:
            s1.end = inter.copy()
            s2.start = inter.copy()

    # For open endpoints of a LINE segment, project cleanly onto its TLS line (removes junction pull)
    if not chain.closed:
        if fitted[0].kind == "L" and fitted[0].line is not None:
            proj_s = _project_pt_to_line(fitted[0].start, fitted[0].line)
            if float(np.hypot(proj_s[0] - fitted[0].start[0], proj_s[1] - fitted[0].start[1])) <= 3.0:
                fitted[0].start = proj_s
        if fitted[-1].kind == "L" and fitted[-1].line is not None:
            proj_e = _project_pt_to_line(fitted[-1].end, fitted[-1].line)
            if float(np.hypot(proj_e[0] - fitted[-1].end[0], proj_e[1] - fitted[-1].end[1])) <= 3.0:
                fitted[-1].end = proj_e

    # Step 4: Emit clean SVG commands (L for TLS lines, selective low-order C for true curves)
    cmds: List[Tuple[str, Tuple[float, ...]]] = []
    p_start = fitted[0].start
    for s in fitted:
        if s.kind == "L":
            # Skip degenerate zero-length segment
            if float(np.hypot(s.end[0] - s.start[0], s.end[1] - s.start[1])) < 0.05:
                continue
            cmds.append(("L", (float(s.end[0]), float(s.end[1]))))
        else:
            fit_pts = _smooth_open_interior(s.pts, alpha=0.30, iterations=2)
            fit_pts[0] = s.start
            fit_pts[-1] = s.end
            t1 = _left_tangent(fit_pts, span=min(4, len(fit_pts) - 1))
            t2 = _right_tangent(fit_pts, span=min(4, len(fit_pts) - 1))
            cmds.extend(
                _fit_cubic_recursive(
                    fit_pts,
                    t1,
                    t2,
                    error_tol=max(bezier_error_tol, 1.0),
                    straight_tol=straight_tol,
                )
            )

    if not cmds:
        return "", 0, 0

    # Step 4.9: Downgrade any near-straight emitted C command to L before final collinear merging
    c_downgrade_dev = max(1.05, straight_tol * 0.95)
    cur_c = p_start.copy()
    downgraded_cmds: List[Tuple[str, Tuple[float, ...]]] = []
    for k, v in cmds:
        if k == "C":
            p0 = cur_c
            p1 = np.array([v[0], v[1]], dtype=np.float64)
            p2 = np.array([v[2], v[3]], dtype=np.float64)
            p3 = np.array([v[4], v[5]], dtype=np.float64)
            if _bezier_is_nearly_straight(p0, p1, p2, p3, c_downgrade_dev):
                downgraded_cmds.append(("L", (float(p3[0]), float(p3[1]))))
                cur_c = p3
                continue
            d_ch = p3 - p0
            l_ch = float(np.hypot(d_ch[0], d_ch[1]))
            if l_ch >= 22.0:
                ts_c = np.linspace(0.0, 1.0, 11)
                q_c = _bezier_eval((p0, p1, p2, p3), ts_c)
                rel_c = q_c - p0
                c_dev = float(np.max(np.abs(rel_c[:, 0] * d_ch[1] - rel_c[:, 1] * d_ch[0]) / l_ch))
                if c_dev <= min(3.8, max(c_downgrade_dev, l_ch * 0.042)):
                    downgraded_cmds.append(("L", (float(p3[0]), float(p3[1]))))
                    cur_c = p3
                    continue
            cur_c = p3
        elif k == "L":
            cur_c = np.array([v[0], v[1]], dtype=np.float64)
        downgraded_cmds.append((k, v))
    cmds = downgraded_cmds

    # Step 5: Final post-emission collinear L-command merging (collapses any
    # straight L runs emitted by _fit_cubic_recursive downgrade/split passes, incl. wrap-around)
    post_ang_tol = 7.5
    post_dist_tol = max(1.5, straight_tol * 1.65)
    merged_pass = True
    while merged_pass and len(cmds) >= 2:
        merged_pass = False
        out_cmds: List[Tuple[str, Tuple[float, ...]]] = []
        cur_pt = p_start.copy()
        i = 0
        while i < len(cmds):
            k1, v1 = cmds[i]
            if k1 == "L" and i + 1 < len(cmds) and cmds[i + 1][0] == "L":
                p1 = np.array([v1[0], v1[1]], dtype=np.float64)
                p2 = np.array([cmds[i + 1][1][0], cmds[i + 1][1][1]], dtype=np.float64)
                d1 = p1 - cur_pt
                d2 = p2 - p1
                d_tot = p2 - cur_pt
                l1 = float(np.hypot(d1[0], d1[1]))
                l2 = float(np.hypot(d2[0], d2[1]))
                l_tot = float(np.hypot(d_tot[0], d_tot[1]))
                if l_tot >= 1e-6:
                    perp = abs(float((p1[0] - cur_pt[0]) * d_tot[1] - (p1[1] - cur_pt[1]) * d_tot[0])) / l_tot
                    if l1 < 1e-6 or l2 < 1e-6:
                        out_cmds.append(("L", (float(p2[0]), float(p2[1]))))
                        cur_pt = p2
                        i += 2
                        merged_pass = True
                        continue
                    cos_a = max(-1.0, min(1.0, float(np.dot(d1, d2) / (l1 * l2))))
                    ang = math.degrees(math.acos(cos_a))
                    if ang <= post_ang_tol or (min(l1, l2) <= 10.0 and perp <= post_dist_tol):
                        if perp <= post_dist_tol:
                            out_cmds.append(("L", (float(p2[0]), float(p2[1]))))
                            cur_pt = p2
                            i += 2
                            merged_pass = True
                            continue
            out_cmds.append((k1, v1))
            if k1 == "L":
                cur_pt = np.array([v1[0], v1[1]], dtype=np.float64)
            elif k1 == "C":
                cur_pt = np.array([v1[4], v1[5]], dtype=np.float64)
            i += 1
        cmds = out_cmds

        # Closed-loop wrap-around collinear L merge (last L + first L across p_start)
        if chain.closed and len(cmds) >= 3 and cmds[-1][0] == "L" and cmds[0][0] == "L":
            # Find start point of cmds[-1]
            prev_k, prev_v = cmds[-2]
            prev_pt = np.array([prev_v[0], prev_v[1]] if prev_k == "L" else [prev_v[4], prev_v[5]], dtype=np.float64)
            p_mid = p_start
            p_end = np.array([cmds[0][1][0], cmds[0][1][1]], dtype=np.float64)
            d1 = p_mid - prev_pt
            d2 = p_end - p_mid
            d_tot = p_end - prev_pt
            l1 = float(np.hypot(d1[0], d1[1]))
            l2 = float(np.hypot(d2[0], d2[1]))
            l_tot = float(np.hypot(d_tot[0], d_tot[1]))
            if l1 >= 1e-6 and l2 >= 1e-6 and l_tot >= 1e-6:
                perp = abs(float((p_mid[0] - prev_pt[0]) * d_tot[1] - (p_mid[1] - prev_pt[1]) * d_tot[0])) / l_tot
                cos_a = max(-1.0, min(1.0, float(np.dot(d1, d2) / (l1 * l2))))
                ang = math.degrees(math.acos(cos_a))
                if (ang <= post_ang_tol or (min(l1, l2) <= 10.0 and perp <= post_dist_tol)) and perp <= post_dist_tol:
                    # Shift p_start back to prev_pt, merge last+first L
                    p_start = prev_pt.copy()
                    cmds.pop()  # remove old last L
                    # cmds[0] already ends at p_end, which is now reached directly from new p_start
                    merged_pass = True

    parts = [f"M {_fmt(p_start[0])} {_fmt(p_start[1])}"]
    n_l = 0
    n_c = 0
    for kind, vals in cmds:
        if kind == "L":
            parts.append(f"L {_fmt(vals[0])} {_fmt(vals[1])}")
            n_l += 1
        elif kind == "C":
            parts.append(
                f"C {_fmt(vals[0])} {_fmt(vals[1])} {_fmt(vals[2])} {_fmt(vals[3])} {_fmt(vals[4])} {_fmt(vals[5])}"
            )
            n_c += 1
    if chain.closed:
        parts.append("Z")
    return " ".join(parts), n_l, n_c


# ---------------------------------------------------------------------------
# 5. SVG Generation & Public API
# ---------------------------------------------------------------------------


@dataclass
class VectorizeStats:
    width: int
    height: int
    supersample: int
    estimated_stroke_width: float
    used_stroke_width: float
    stroke_mode: str
    num_paths: int
    num_closed_loops: int
    num_junctions: int
    num_line_cmds: int
    num_cubic_cmds: int
    svg_bytes: int
    skeleton_pixels: int


@dataclass
class VectorizeResult:
    svg_text: str
    stats: VectorizeStats
    skeleton: np.ndarray
    mask: np.ndarray
    chains: List[Chain]
    junction_positions: List[Tuple[float, float]] = field(default_factory=list)


def vectorize_centerline(
    image_path: str | Path,
    stroke_mode: str = "fixed",
    stroke_width: Optional[float] = None,
    stroke_color: str = "#111113",
    supersample: int = 1,
    spur_len: int = 8,
    min_component_area: int = 6,
    merge_junctions: bool = True,
    max_merge_angle_deg: float = 42.0,
    corner_window: int = 5,
    corner_angle_deg: float = 40.0,
    straight_tol: float = 1.25,
    bezier_error_tol: float = 1.5,
    background: Optional[str] = None,
) -> VectorizeResult:
    """Convert a black-line PNG into a single-centerline SVG."""
    if stroke_mode not in ("fixed", "scaled"):
        raise ValueError(f"stroke_mode must be 'fixed' or 'scaled', got {stroke_mode!r}")

    gray = load_grayscale(image_path)
    orig_h, orig_w = gray.shape

    mask, scale = extract_black_line_mask(
        gray,
        supersample=supersample,
        min_component_area=min_component_area,
    )
    skel = zhang_suen_thin(mask)
    skel = cleanup_staircases(skel)
    eff_spur = int(round(spur_len * scale))
    skel = prune_spurs(skel, max_spur_len=eff_spur, min_isolated_len=max(4, int(round(4 * scale))))

    est_sw = estimate_stroke_width(mask, skel) / scale
    if stroke_width is not None:
        used_sw = float(stroke_width)
    elif stroke_mode == "fixed":
        used_sw = 2.0
    else:
        used_sw = round(max(1.0, est_sw), 2)

    chains, node_pos = build_topology_and_chains(
        skel,
        merge_junctions=merge_junctions,
        max_merge_angle_deg=max_merge_angle_deg,
    )

    deg = _neighbor_count(skel)
    ep_ys, ep_xs = np.nonzero(skel & (deg == 1))
    ep_set = {(float(x), float(y)) for y, x in zip(ep_ys.tolist(), ep_xs.tolist())}
    junction_positions = [
        (px / scale, py / scale)
        for (px, py) in node_pos.values()
        if (px, py) not in ep_set
    ]

    path_lines: List[str] = []
    total_l = 0
    total_c = 0
    num_closed = 0
    ve_attr = ' vector-effect="non-scaling-stroke"' if stroke_mode == "fixed" else ""

    for ch in chains:
        d_str, n_l, n_c = fit_chain_to_svg_path(
            ch,
            scale=scale,
            corner_window=int(round(corner_window * scale)),
            corner_angle_deg=corner_angle_deg,
            straight_tol=straight_tol,
            bezier_error_tol=bezier_error_tol,
            gray_ref=gray,
        )
        if not d_str:
            continue
        if ch.closed:
            num_closed += 1
        total_l += n_l
        total_c += n_c
        path_lines.append(
            f'  <path d="{d_str}" fill="none" stroke="{stroke_color}" '
            f'stroke-width="{_fmt(used_sw)}" stroke-linecap="round" '
            f'stroke-linejoin="round"{ve_attr} />'
        )

    bg_line = ""
    if background:
        bg_line = f'  <rect width="100%" height="100%" fill="{background}" />\n'

    svg_text = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{orig_w}" height="{orig_h}" viewBox="0 0 {orig_w} {orig_h}">\n'
        f"{bg_line}"
        + "\n".join(path_lines)
        + ("\n" if path_lines else "")
        + "</svg>\n"
    )

    stats = VectorizeStats(
        width=orig_w,
        height=orig_h,
        supersample=int(scale),
        estimated_stroke_width=round(est_sw, 2),
        used_stroke_width=round(used_sw, 2),
        stroke_mode=stroke_mode,
        num_paths=len(path_lines),
        num_closed_loops=num_closed,
        num_junctions=len(junction_positions),
        num_line_cmds=total_l,
        num_cubic_cmds=total_c,
        svg_bytes=len(svg_text.encode("utf-8")),
        skeleton_pixels=int(np.count_nonzero(skel)),
    )
    return VectorizeResult(
        svg_text=svg_text,
        stats=stats,
        skeleton=skel,
        mask=mask,
        chains=chains,
        junction_positions=junction_positions,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert pure black-line PNG to single-centerline SVG (zero filled double-track)."
    )
    parser.add_argument("input", help="Input black-line PNG path")
    parser.add_argument("-o", "--output", required=True, help="Output SVG path")
    parser.add_argument(
        "--mode",
        choices=("fixed", "scaled"),
        default="fixed",
        help="fixed: vector-effect=non-scaling-stroke; scaled: proportional to image pixel width",
    )
    parser.add_argument("--stroke-width", type=float, default=None, help="Explicit SVG stroke-width")
    parser.add_argument("--stroke-color", default="#111113", help="SVG stroke color (default: #111113)")
    parser.add_argument("--supersample", type=int, default=1, help="Optional supersample factor (1 or 2)")
    parser.add_argument("--spur-len", type=int, default=8, help="Max spur length in px to prune")
    parser.add_argument("--corner-angle", type=float, default=40.0, help="Sharp corner angle threshold (deg)")
    parser.add_argument("--straight-tol", type=float, default=1.25, help="Max deviation (px) for L segments")
    parser.add_argument("--bezier-tol", type=float, default=1.5, help="Max error (px) for cubic Bezier C fit")
    parser.add_argument("--no-merge-junctions", action="store_true", help="Disable X/T straight continuation")
    parser.add_argument("--background", default=None, help="Optional background rect fill color")
    parser.add_argument("--json", action="store_true", help="Print stats JSON to stdout")
    args = parser.parse_args()

    res = vectorize_centerline(
        args.input,
        stroke_mode=args.mode,
        stroke_width=args.stroke_width,
        stroke_color=args.stroke_color,
        supersample=args.supersample,
        spur_len=args.spur_len,
        merge_junctions=not args.no_merge_junctions,
        corner_angle_deg=args.corner_angle,
        straight_tol=args.straight_tol,
        bezier_error_tol=args.bezier_tol,
        background=args.background,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(res.svg_text, encoding="utf-8")

    if args.json:
        print(json.dumps(res.stats.__dict__, indent=2, ensure_ascii=False))
    else:
        s = res.stats
        print(
            f"[centerline_svg] {args.input} -> {out_path} | "
            f"paths={s.num_paths} (loops={s.num_closed_loops}, junctions={s.num_junctions}) | "
            f"L={s.num_line_cmds} C={s.num_cubic_cmds} | "
            f"mode={s.stroke_mode} sw={s.used_stroke_width} (est={s.estimated_stroke_width}) | "
            f"bytes={s.svg_bytes}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Vectorize outlined flat art from a single labelled subdivision."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from xml.sax.saxutils import quoteattr

import cv2
import numpy as np

import centerline_svg as cl
from planar_calibrate import InkPlan, calibrate
from planar_compact import covered_fills, stroke_runs
from planar_contacts import covered_ends, refine_contacts
from planar_crossings import untangle
from planar_disks import insert_circles, nested_circles
from planar_fit import (Segment, curved_junction, fit_edge, fmt, line_equation, norm,
                        path_d, smooth, unit)
from h3_partition import seed_h3
from loop_contact import release_contacts
from planar_graph import Edge, Graph, trace
from planar_open_ink import flat_details
from planar_pack import share_loops as _share_loops, simplify
from planar_passages import preserve_passages, recover_diagonals
from planar_polygon import polygon_pens, refine_polygon_junctions, refresh_polygon_plan
from planar_pigment import (compact_cores, recover_channels, seed_filaments, seed_pockets,
                            separate_tones, solid_oval)
from rounded_box import fit_rounded_box


@dataclass
class _Evidence:
    joined: set[int] = field(default_factory=set)
    filaments: set[int] = field(default_factory=set)


def _partition(rgb, scale, minimum, solid_radius, real, *, evidence=None):
    """Find stable face interiors, then extend them to a common ink watershed.

    Use local contrast as well as absolute darkness. A dark plateau such as
    a pupil is a face. A narrow trough between two plateaus is ink. Removing
    uncertain pixels before labeling also handles adjacent unstroked colors.
    """
    if real:
        return _grow_plateaus(rgb, *seed_h3(rgb, scale, minimum, solid_radius))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    value = rgb.max(axis=2)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    # Gaussian prefiltering spreads the outline across narrow plateaus
    # (e.g. a wheel rim), breaking them into many disconnected fragments.
    variation = (cv2.dilate(rgb, cross) - cv2.erode(rgb, cross)).max(axis=2)
    radius = max(2, round(3*scale))
    nearby = cv2.dilate(gray, np.ones((2*radius+1,)*2, np.uint8))
    ink = (value < 23) | ((gray < 86) & (value < 108) & (gray < .48 * nearby))
    # A tiny dark pupil can sit entirely inside the contrast window of its
    # white surround. Look for a compact, locally bright patch surrounded
    # by darker ink. A single JPEG speck is insufficient evidence for a face.
    support = (value >= 32) & (value > .77*cv2.dilate(value, None))
    neighbours = cv2.boxFilter(support.astype(np.uint8), cv2.CV_32F, (3, 3), normalize=False)
    ink &= ~(support & (neighbours >= 3))
    stable = (variation < 43) & ~ink
    dots = compact_cores(ink, value, scale)
    stable |= dots
    ink &= ~dots
    radius = max(2., solid_radius*scale)
    core = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5) >= radius
    if core.any():
        # Reconstruct broad dark interiors without taking the entire connected
        # line network with them. Preserve dark-on-black boundaries as troughs.
        grow = max(1, round(radius-1.5*scale))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*grow+1,)*2)
        solid = (cv2.dilate(core.astype(np.uint8), kernel) > 0) & ink
        stable |= solid
        ink &= ~solid
    n, seeds, stats, _ = cv2.connectedComponentsWithStats(stable.astype(np.uint8), connectivity=4)
    colors = [None]
    extra_tones = []
    mapping = np.zeros(n, np.int32)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < minimum:
            continue
        roi = np.s_[y:y+h, x:x+w]
        mask = seeds[roi] == i
        if min(w, h) < 2:
            continue
        pixels = rgb[roi][mask]
        mapping[i] = len(colors)
        tones = separate_tones(pixels, mask, scale)
        if tones is None:
            colors.append(np.median(pixels, axis=0).round().astype(int))
        else:
            zone, first, second = tones
            extra_tones.append((roi, zone, len(colors)+1))
            colors.extend((first, second))
    if len(colors) == 1:
        colors.append(np.median(rgb.reshape(-1, 3), axis=0).round().astype(int))
        return np.ones_like(seeds), colors, ink, gray
    seeds = mapping[seeds]
    for roi, zone, idx in extra_tones:
        seeds[roi][(zone == 0) & (seeds[roi] == idx-1)] = 0
        seeds[roi][zone == 2] = idx
    # A long thin band can have a large area but no flat core at all. Test
    # visible islands of the ink complement without an upper area cut-off.
    _, ids, boxes, _ = cv2.connectedComponentsWithStats((~ink).astype(np.uint8), connectivity=4)
    for i, (x, y, w, h, area) in enumerate(boxes[1:], 1):
        if area < max(4, round(minimum*2/3)) or min(w, h) < max(2, round(1.5*scale)):
            continue
        roi = np.s_[y:y+h, x:x+w]
        mask = ids[roi] == i
        if seeds[roi][mask].any():
            continue
        pixels = rgb[roi][mask]
        # Antialiasing against black only reduces the channel values.
        high = np.percentile(pixels.max(axis=1), 75)
        color = np.median(pixels[pixels.max(axis=1) >= high], axis=0).round().astype(int)
        if max(color) < 38:
            continue
        seeds[roi][mask] = len(colors)
        colors.append(color)
    # In a thin channel, the nearest seed can be on the other side of
    # a stroke. Follow the non-ink component if its measured colors agree.
    sources = (seeds != 0) & (ids != 0)
    pairs = np.unique(ids[sources].astype(np.int64)*len(colors) + seeds[sources])
    groups, owners = np.divmod(pairs, len(colors))
    palette = np.array([[0, 0, 0], *colors[1:]], np.int16)
    lookup = np.zeros(len(boxes), np.int32)
    lookup[groups] = owners
    conflict = np.abs(palette[lookup[groups]]-palette[owners]).max(axis=1) > 6
    lookup[groups[conflict]] = 0
    y, x = np.nonzero((seeds == 0) & (lookup[ids] != 0))
    own = lookup[ids[y, x]]
    keep = np.abs(palette[own]-rgb[y, x]).max(axis=1) <= 18
    seeds[y[keep], x[keep]] = own[keep]
    seed_pockets(rgb, seeds, colors, ink, scale)
    filaments = seed_filaments(rgb, seeds, colors, ink, scale)
    labels, colors, ink, gray = _grow_plateaus(rgb, seeds, colors, ink, gray)
    # _grow_plateaus updates seeds only for pixels supported by measured
    # color, before expanding labels into ink. Use those seeds for adjacency.
    remap, colors = _connect_seeds(seeds, colors)
    labels = remap[labels]
    labels, colors = recover_channels(rgb, labels, remap[seeds], colors, scale)
    labels, colors, joined = recover_diagonals(rgb, labels, colors, scale)
    if evidence is not None:
        evidence.joined.update(joined)
        evidence.filaments.update(int(labels[y, x]) for y, x in filaments)
    # The distance transform can assign one diagonal pixel to a remote
    # color. It has no 4-connected route back to its seed. Run this after
    # the final channel edit too, because it can expose a new isolated pixel.
    inner = labels[1:-1, 1:-1]
    top = labels[:-2, 1:-1]
    isolated = ((inner != top) & (seeds[1:-1, 1:-1] == 0)
                & (top == labels[2:, 1:-1]) & (top == labels[1:-1, :-2])
                & (top == labels[1:-1, 2:]))
    inner[isolated] = top[isolated]
    return labels, colors, ink, gray


def _connect_seeds(seeds, colors):
    """Reunite pieces of one solid plateau split by the initial gradient mask.

    Only accept direct 4-neighbour contact of measured colors. A narrow line
    between two identical fills still separates them, even after expansion.
    """
    root = np.arange(len(colors), dtype=np.int32)
    counts = np.bincount(seeds.ravel(), minlength=len(colors))
    for grid in (seeds, seeds.T):
        a, b = grid[:-1], grid[1:]
        mask = (a != b) & (a != 0) & (b != 0)
        for i, j in np.unique(np.column_stack((a[mask], b[mask])), axis=0):
            i, j = root[i], root[j]
            limit = 6 if min(counts[i], counts[j]) >= 60 else 12
            if i != j and np.max(abs(colors[i]-colors[j])) <= limit:
                root[root == j] = i
                counts[i] += counts[j]
    ids, inverse = np.unique(root, return_inverse=True)
    return inverse.astype(np.int32), [colors[i] for i in ids]


def _grow_plateaus(rgb, seeds, colors, ink, gray):
    palette = np.array([[0, 0, 0], *colors[1:]], np.int16)
    for step in range(3):
        known = seeds > 0
        _, owners = cv2.distanceTransformWithLabels(
            (~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(owners.max()+1, np.int32)
        lut[owners[known]] = seeds[known]
        labels = lut[owners]
        if step < 2:
            # Grow a plateau back through low-gradient margins, including
            # thin slivers between adjacent strokes, before splitting the ink.
            y, x = np.nonzero(~known)
            expected = palette[labels[y, x]]
            matches = np.abs(expected - rgb[y, x]).max(axis=1) <= np.minimum(
                18, expected.max(axis=1)*.24)
            y, x = y[matches], x[matches]
            seeds[y, x] = labels[y, x]
            ink[y, x] = False
    # Resolve nearest-distance ties at a corner by the measured color.
    # A scan-order tie can otherwise chip off one pixel on just one side.
    y, x = np.nonzero(~known & ~ink)
    if len(x):
        padded = np.pad(labels, 1, mode="edge")
        error = np.abs(palette[labels[y, x]] - rgb[y, x]).max(axis=1)
        for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
            candidate = padded[y+dy, x+dx]
            exact = (palette[candidate] == rgb[y, x]).all(axis=1) & (error > 0)
            labels[y[exact], x[exact]] = candidate[exact]
            error[exact] = 0
    return labels, colors, ink, gray


def _ink_runs(mask, scale, closed):
    """Return stable stroke transitions, ignoring noise around junctions."""
    k = max(3, round(6*scale))
    if len(mask) < 4*k or min(mask.sum(), (~mask).sum()) < 2*k:
        return None
    pad = np.pad(mask, k, mode="wrap" if closed else "edge")
    ink = np.convolve(pad, np.ones(2*k+1), mode="valid") > k
    transitions = np.flatnonzero(ink[1:] != ink[:-1])+1
    for start, end in zip(np.r_[0, transitions], np.r_[transitions, len(mask)]):
        if end-start < k and not (closed and (start == 0 or end == len(mask))):
            ink[start:end] = ink[start-1 if start else end]
    return ink if ink.any() and not ink.all() else None


def _sample_edge(edge, gray, colors, scale, real):
    """Measure the ink cross-section normal to the local tangent.

    Normalize the two halves against their own region colors so dark/light
    asymmetry does not pull the center toward the darker fill.
    """
    if not edge.left or not edge.right:
        return
    p = edge.points
    closed = edge.closed and not edge.anchored
    if closed:
        p = p[:-1]
    q = smooth(p, 1.4*scale, closed)
    k = min(round(4*scale), max(1, len(p)//4))
    indices = np.arange(len(p))
    wrap = (lambda i: i % len(p)) if closed else (lambda i: i.clip(0, len(p)-1))
    normal = unit(q[wrap(indices+k)] - q[wrap(indices-k)])[:, ::-1] * [-1., 1.]
    steps = max(6, round(8*scale))
    offsets = np.linspace(-4*scale, 4*scale, 2*steps+1)
    coords = p[:, None, :] + normal[:, None, :] * offsets[None, :, None] - .5
    strip = np.concatenate([
        cv2.remap(gray, coords[i:i+16384].astype(np.float32), None, cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE)
        for i in range(0, len(coords), 16384)
    ]).astype(float)
    lum = np.array([.299, .587, .114])
    base = np.where(offsets < 0, colors[edge.left] @ lum, colors[edge.right] @ lum)
    low = strip[:, steps-2:steps+3].min(axis=1)
    limit = min(base.min()*.70, 128 if real else 90)
    if not real and base.min() < 32 and base.max() > 100:
        # At a near-black fill, antialiasing can lift the trough to the
        # plateau level. Use the repeated evidence along the whole side.
        if np.percentile(low, 25) < .75*base.min():
            limit = base.min()
    edge.ink = bool(np.median(low) < limit)
    if real and base.min() < 48 and base.max() > 95:
        edge.ink = True
        return
    runs = _ink_runs(low < limit, scale, closed)
    if not edge.ink and runs is None:
        return
    weights = np.clip(1 - strip / np.maximum(1., base), 0., 1.)
    weights[weights < .055] = 0.
    if real:
        # A narrow highlight can have strokes on both sides. Stop integrating
        # at the first bright plateau so their centroids do not pull together.
        for side in (weights[:, steps+1:], weights[:, steps-1::-1]):
            side *= np.logical_and.accumulate(side > .14, axis=1)
    else:
        # Even a narrow, partly antialiased channel separates two pens.
        # Integrate only to the first valley in the coverage profile. Allow
        # small fluctuations on noisy scans but never jump a bright pixel.
        for side in (weights[:, steps+1:], weights[:, steps-1::-1]):
            valley = np.minimum.accumulate(side, axis=1)
            same_pen = (valley > 0) & ((valley > .55) | (side < valley+.08))
            side *= np.logical_and.accumulate(same_pen, axis=1)
    mass = weights.sum(axis=1)
    width = mass * (offsets[1]-offsets[0])
    shift = (weights @ offsets) / np.maximum(mass, 1e-6)
    valid = (width < 5*scale) & (width > .55*scale)
    if runs is not None:
        valid &= runs
    shift = np.where(valid, np.clip(shift, -1.5*scale, 1.5*scale), 0.)
    if edge.anchored:
        shift[[0, -1]] = 0
    p += normal * shift[:, None]
    if closed:
        edge.points[-1] = p[0]
    edge.width = float(np.median(width[valid])) if valid.any() else 0.
    return runs


def _split_ink_runs(graph, statuses):
    """Split at pen lifts without changing any incident face or junction."""
    if not statuses:
        return
    mapping = {}
    edges = []
    added = {}
    for i, edge in enumerate(graph.edges, 1):
        first = len(edges)+1
        if i in statuses:
            runs = statuses[i]
            cuts = np.unique(np.r_[0, np.flatnonzero(runs[1:] != runs[:-1])+1,
                                   len(edge.points)-1])
            for a, b in zip(cuts, cuts[1:]):
                edges.append(Edge(edge.right, edge.left, edge.points[a:b+1], True,
                                  ink=bool(runs[a]), width=edge.width))
            for j in range(first, len(edges)):
                added[-len(added)-1] = [-j, j+1]
            if not edge.anchored:
                added[-len(added)-1] = [-len(edges), first]
        else:
            edges.append(edge)
        mapping[i] = list(range(first, len(edges)+1))
        mapping[-i] = [-j for j in reversed(mapping[i])]
    graph.edges = edges
    graph.nodes = {n: [mapping[j][0] for j in refs] for n, refs in graph.nodes.items()}
    graph.nodes.update(added)
    for r in graph.rings:
        r.refs = [k for ref in r.refs for k in mapping[ref]]


def _contract(graph, scale, filaments=()):
    """Collapse a short Voronoi bridge between coincident stroke junctions.

    Keep at least one long side per ring and never collapse a complete cycle.
    Work on the signed half-edges so both face walks receive the same edit.
    """
    ends = {ref: a for a, refs in graph.nodes.items() for ref in refs}
    nodes = graph.nodes
    # Spokes can divide a real hub into a cycle of *only* short arcs.
    # Validate the entire contour before contracting any individual bridge.
    protected = set()
    for ring in graph.rings:
        # A thin pigment filament has genuine short end caps. Removing one
        # of them turns it into a triangle and can hide its entire core.
        if ring.face in filaments:
            for ref in ring.refs:
                p = graph.edge(ref).points
                if norm(p[0]-p[-1]) > 2.5*scale:
                    protected.add(abs(ref))
        if ring.area <= 0 or len(ring.refs) < 4:
            continue
        edges = [graph.edge(ref) for ref in ring.refs]
        if not all(e.ink for e in edges) or min(len(e.points) for e in edges) > 15*scale:
            continue
        model = _fit_circle(np.vstack([e.points for e in edges]), scale)
        if model and abs(ring.area / (np.pi*model[1]**2) - 1) < .10:
            protected.update(map(abs, ring.refs))
    removed = set()
    for j, e in sorted(enumerate(graph.edges, 1), key=lambda item: len(item[1].points)):
        if (j in protected or not e.anchored or not e.ink or len(e.points) > 15*scale
                or ends[j] == ends[-j]):
            continue
        a, b = ends[j], ends[-j]
        incident = [ref for ref in nodes[a]+nodes[b] if abs(ref) != j]
        if any(not graph.edge(ref).ink for ref in incident):
            continue
        if norm(e.points[-1] - e.points[0]) > 5*scale:
            lines = []
            for ref in incident:
                q = graph.edge(ref).points[::1 if ref > 0 else -1]
                if len(q) >= 30*scale:
                    lines.append(line_equation(q[round(9*scale):round(27*scale)]))
            if len(lines) < 3:
                continue
            mat, rhs = map(np.array, zip(*lines))
            x = np.linalg.lstsq(mat, rhs, rcond=.08)[0]
            if max(abs(mat @ x - rhs)) > .65*scale or norm(e.points-x).max() > 10*scale:
                continue
        removed.add(j)
        nodes[a] = incident
        del nodes[b]
        for ref in incident:
            ends[ref] = a
    if not removed:
        return
    new_ids = {}
    kept = []
    for j, edge in enumerate(graph.edges, 1):
        if j not in removed:
            kept.append(edge)
            new_ids[j], new_ids[-j] = len(kept), -len(kept)
    graph.edges = kept
    graph.nodes = {n: [new_ids[r] for r in refs] for n, refs in nodes.items()}
    for ring in graph.rings:
        ring.refs = [new_ids[r] for r in ring.refs if r in new_ids]


def _junctions(graph: Graph, scale, real=False):
    """Solve one least-squares intersection for all incident directions."""
    for refs in graph.nodes.values():
        if len(refs) == 2:
            continue
        incoming = []
        equations = []
        for ref in refs:
            e = graph.edge(ref)
            pts = e.points if ref > 0 else e.points[::-1]
            incoming.append(pts)
            if not e.left or not e.right:
                equations.append(line_equation(pts[:2]))
                continue
            stop = min(len(pts)-1, round(12*scale))
            start = min(stop//2, round(4*scale))
            if len(pts) > 32*scale:
                a, b = round(12*scale), round(31*scale)
                n, d = line_equation(pts[a:b])
                if max(abs(pts[a:b] @ n - d)) < .47*scale and abs(pts[0] @ n - d) < 8*scale:
                    start, stop = a, b
            if stop-start >= 4:
                equations.append(line_equation(pts[start:stop+1]))
        anchor = np.mean([p[0] for p in incoming], axis=0)
        if len(equations) >= 2:
            mat, rhs = map(np.array, zip(*equations))
            vertex, _, rank, _ = np.linalg.lstsq(mat, rhs, rcond=.06)
            limit = min(11*scale, .18 * min(map(len, incoming)))
            if rank == 2 and norm(vertex-anchor) < limit:
                anchor = vertex
        if min(map(len, incoming)) < 10*scale or real or any(-r in refs for r in refs):
            anchor = np.mean([p[0] for p in incoming], axis=0)
        elif len(refs) == 3:
            curved = curved_junction(incoming, scale)
            if curved is not None:
                anchor = curved
        # Keep a junction on the canvas frame exactly on that frame.
        for ref in refs:
            e = graph.edge(ref)
            if not e.left or not e.right:
                a, b = e.points[::1 if ref > 0 else -1][:2]
                anchor[a == b] = a[a == b]
        for pts in incoming:
            pts[0] = anchor


def _fit_circle(q, scale):
    """Trim junction outliers in the fit, then validate against *all* points."""
    keep = q
    best = None
    for _ in range(4):
        origin = keep.mean(axis=0)
        m = keep - origin
        x, y, c = np.linalg.lstsq(np.c_[2*m, np.ones(len(m))], norm(m)**2, rcond=None)[0]
        center = origin + [x, y]
        radius = np.sqrt(max(0., c+x*x+y*y))
        if radius < 3*scale or radius > len(q):
            break
        err = abs(norm(q-center)-radius)
        # A close neighbouring stroke biases a short arc. Limit its leverage
        # on the mean, while keeping a separate hard maximum on every point.
        if np.minimum(err, scale).mean() < .29*scale and err.max() <= min(3*scale, .19*radius):
            best = center, radius
        keep = q[err <= max(.125*scale, np.percentile(err, 80))]
    # Graphic circles often lie on whole pixels. Only snap if all three
    # measurements agree to subpixel precision. This stabilizes AA on thin
    # outlines without moving any arbitrary junction independently.
    if best is not None:
        center, radius = best
        params = np.r_[center, radius]
        if np.max(abs(params-np.round(params))) < .15:
            return np.round(center), round(radius)
    return best


def _circular_rings(graph, scale):
    """Recognize a circular boundary even when several edges join it.

    Project incident vertices onto one least-squares circle and split it
    exactly at those vertices. Adjacent faces get inverse sweep flags.
    """
    incident = {ref: refs for refs in graph.nodes.values() for ref in refs}
    locked = set()
    loops = {}
    for ring in graph.rings:
        if ring.area <= 0 or len(ring.refs) < 2:
            continue
        if (any(j not in incident or j in locked for j in ring.refs)
                or not any(graph.edge(j).ink for j in ring.refs)):
            continue
        trim = max(1, round(2*scale))
        samples = [graph.edge(j).points[trim:-trim] for j in ring.refs]
        q = np.vstack(samples)
        if len(q) < 14:
            continue
        model = _fit_circle(q, scale)
        if model is None:
            continue
        center, radius = model
        if abs(ring.area/(np.pi*radius**2)-1) > .30:
            continue
        vertices = [graph.edge(j).points[0 if j > 0 else -1] for j in ring.refs]
        if max(abs(norm(np.array(vertices)-center)-radius)) > 4*scale:
            continue
        for ref, v in zip(ring.refs, vertices):
            pt = center + radius*unit(v-center)
            for k in incident[ref]:
                graph.edge(k).points[0 if k > 0 else -1] = pt
                locked.update([k, -k])
        for ref in ring.refs:
            e = graph.edge(ref)
            a, b = e.points[[0, -1]]
            cross = (a[0]-center[0])*(b[1]-center[1]) - (a[1]-center[1])*(b[0]-center[0])
            arc = (radius, radius, 0, int(cross * ref < 0), int(ref > 0))
            e.segments = [Segment(a, b, arc=arc)]
        loops[id(ring)] = center, radius
    return loops


def _round_loop(e, scale):
    """Fit an isolated circle or a loop sewn into another curve at one point."""
    p = e.points[:-1]
    if len(p) < 18:
        return None
    model = _fit_circle(p, scale)
    if not model:
        return None
    center, r = model
    area = cv2.contourArea(p.astype(np.float32), oriented=True)
    if abs(abs(area)/(np.pi*r*r)-1) > .10:
        return None
    a = p[0] if e.anchored else center + [r, 0.]
    if e.anchored:
        # Preserve the shared vertex. An almost tangent contact can otherwise
        # tug a long circular edge into a kink near its beginning.
        if abs(norm(a-center)-r) > 1.5*scale:
            return None
        center = a + unit(center-a)*r
    b = 2*center-a
    radius = np.floor(norm(np.round(a, 3)-np.round(b, 3))*500.)/1000.
    arc = (radius, radius, 0, 0, int(area > 0))
    return [Segment(a, b, arc=arc), Segment(b, a, arc=arc)]


def _interrupted_circles(graph, scale, colors):
    """Recover a common arc across spokes, occlusions and T junctions.

    Several short chords can all pass a straight-line test individually.
    Group sides with similar adjacent paint, require broad angular coverage
    and test their measured points against one circle before snapping.
    """
    incoming = {j: refs for refs in graph.nodes.values() for j in refs}
    trim = max(2, round(4*scale))
    for ring in graph.rings:
        if not ring.face or len(ring.refs) < 3:
            continue
        groups = []
        for ref in ring.refs:
            edge = graph.edge(ref)
            if (not edge.ink or edge.closed or edge.segments
                    or len(edge.points) < 3*trim or ref not in incoming):
                continue
            color = colors[edge.left if ref > 0 else edge.right]
            for base, refs in groups:
                if max(abs(base-color)) <= 15:
                    refs.append(ref)
                    break
            else:
                groups.append((color, [ref]))
        for _, refs in groups:
            if len(refs) < 3:
                continue
            ends = {*refs, *(-j for j in refs)}
            if any(graph.edge(j).segments for k in ends for j in incoming[k]):
                continue
            sample = np.vstack([graph.edge(j).points[trim:-trim] for j in refs])
            model = _fit_circle(sample, scale)
            if not model:
                continue
            center, radius = model
            angles = np.sort(np.arctan2(*(sample-center).T[::-1]))
            if np.diff(np.r_[angles, angles[0]+2*np.pi]).max() > 1.45*np.pi:
                continue
            points = {j: graph.edge(j).points[0 if j > 0 else -1] for j in ends}
            radial = norm(np.array(list(points.values())) - center)
            if max(abs(radial-radius)) > min(3.5*scale, .12*radius):
                continue
            for ref, vertex in points.items():
                xy = center + radius*unit(vertex-center)
                for j in incoming[ref]:
                    graph.edge(j).points[0 if j > 0 else -1] = xy
            for ref in refs:
                e = graph.edge(ref)
                a, b = e.points[[0, -1]]
                turns = np.unwrap(np.arctan2(*(e.points-center).T[::-1]))
                angle = turns[-1]-turns[0]
                arc = (radius, radius, 0, int(abs(angle) > np.pi), int(angle > 0))
                e.segments = [Segment(a, b, arc=arc)]


def _visible_arcs(graph, scale):
    """Recover a circle from a single exposed arc between two junctions.

    Unlike a multi-edge ring this can be occluded by a different object.
    Prefer the longest evidence, never displace an already locked endpoint,
    and require a broad, accurate *interior* fit before extrapolating to the
    two junctions. A short flat patch is insufficient to constrain curvature.
    """
    incoming = {ref: refs for refs in graph.nodes.values() for ref in refs}
    for j, edge in sorted(enumerate(graph.edges, 1), key=lambda x: -len(x[1].points)):
        if (not edge.ink or edge.closed or edge.segments or j not in incoming
                or -j not in incoming):
            continue
        neighbors = [graph.edge(k) for k in incoming[j]+incoming[-j]]
        if any(e.segments or not (e.left and e.right) for e in neighbors):
            continue
        p = edge.points
        for margin in (4, 8, 12):
            trim = round(margin*scale)
            inner = p[trim:-trim]
            if len(inner) < max(10, 12*scale):
                break
            model = _fit_circle(inner, scale)
            if model is None:
                continue
            center, radius = model
            if (np.mean(abs(norm(inner-center)-radius)) > .16*scale
                    or max(abs(norm(p[[0, -1]]-center)-radius)) > min(3.6*scale, .35*radius)):
                continue
            angles = np.unwrap(np.arctan2(*(p-center).T[::-1]))
            sweep = angles[-1]-angles[0]
            if (not 1.5 <= abs(sweep) < 1.984*np.pi
                    or abs(angles[-trim-1]-angles[trim]) < 1.15
                    or (np.ptp(angles)-abs(sweep))*radius > 4*scale):
                continue
            for ref, vertex in [(j, p[0]), (-j, p[-1])]:
                projected = center + radius*unit(vertex-center)
                for k in incoming[ref]:
                    graph.edge(k).points[0 if k > 0 else -1] = projected
            arc = (radius, radius, 0, int(abs(sweep) > np.pi), int(sweep > 0))
            edge.segments = [Segment(p[0], p[-1], arc=arc)]
            break


def _straight_junctions(graph, scale):
    """Make a near-collinear through edge exact, moving the whole T together."""
    for refs in graph.nodes.values():
        if len(refs) != 3:
            continue
        rays = [graph.edge(j).oriented(j)[0] for j in refs]
        if any(s.controls or s.arc for s in rays):
            continue
        vertex = rays[0].start
        for s, t in combinations(rays, 2):
            a, b = s.end, t.end
            if norm(b-a) < 30*scale or (a-vertex) @ (b-vertex) >= 0:
                continue
            d = unit(b-a)
            projected = a + d * ((vertex-a) @ d)
            if norm(projected-vertex) <= .55*scale:
                for ray in rays:
                    ray.start[:] = projected
                break


def _ink_end(pt, direction, mask, width, scale):
    """Follow the connected cap along a tangent, stopping at the first gap."""
    normal = direction[::-1]*[-1, 1]
    along = np.arange(0., 24*scale, .5)
    offsets = np.arange(-width, width+.25, .5)
    xy = pt + along[:, None, None]*direction + offsets[None, :, None]*normal
    support = cv2.remap(mask, (xy-.5).astype(np.float32), None, cv2.INTER_NEAREST)
    gap = np.flatnonzero(~support.any(axis=1))
    if not len(gap) or gap[0] < 2:
        return pt
    length = gap[0]
    tip = support[max(0, length-round(width)):length]
    side = np.average(offsets, weights=tip.sum(axis=0))
    return pt + direction*max(0., along[length]-.5*width) + normal*side


def _refine_loop(e, mask, scale):
    """Recover the inked apex of a wedge beyond the last visible fill pixel.

    At a taper the two outline strokes merge. Both face walks must extend
    to that cap before searching for unclaimed open strokes.
    """
    p = e.points[:-1]
    k = round(13*scale)
    if len(p) < 5*k:
        return
    q = smooth(p, 1.4*scale, True)
    before = unit(q-np.roll(q, k, 0))
    after = unit(q-np.roll(q, -k, 0))
    cosine = (before*after).sum(axis=1)
    # Suppress isolated cross-section errors where another stroke runs
    # close by. Retain the samples at genuine corners and narrow cusps.
    gentle = cosine < -.86
    median = smooth(p, 4*scale, True)
    for _ in range(2):
        gap = norm(p-median)
        filtered = np.where((gap > .65*scale)[:, None], median, p)
        median = smooth(filtered, 3*scale, True)
    p[gentle] = median[gentle]
    for i in np.flatnonzero(cosine > .81):
        neighbors = (i+np.arange(-k, k+1)) % len(p)
        if i != neighbors[np.argmax(cosine[neighbors])]:
            continue
        direction = unit(before[i]+after[i])
        tip = _ink_end(p[i], direction, mask, e.width, scale)
        if (tip-p[i]) @ direction < 1.5*e.width:
            continue
        for sign in (-1, 1):
            ids = (i+sign*np.arange(k+1)) % len(p)
            p[ids] = np.linspace(tip, p[ids[-1]], k+1)
    e.points[-1] = p[0]


def _center_detail(pts, gray, labels, colors, scale, closed, pen):
    """Recenter a free stroke in its own face and measure its pen separately."""
    idx = pts.astype(int)
    idx[:, 0] = idx[:, 0].clip(0, gray.shape[1]-1)
    idx[:, 1] = idx[:, 1].clip(0, gray.shape[0]-1)
    faces = labels[idx[:, 1], idx[:, 0]]
    owner = int(np.bincount(faces).argmax())
    if (faces == owner).mean() < .85 or len(pts) < 7*scale:
        return pts, pen
    edge = Edge(owner, owner, pts.copy(), False)
    _sample_edge(edge, gray, colors, scale, False)
    if not edge.ink or not edge.width or edge.width > pen*1.4:
        return pts, pen
    pts = edge.points
    width = edge.width
    nominal = round(2*width/scale)*scale/2
    if nominal and abs(nominal-width) < .1*scale:
        width = nominal
    if closed or len(pts) <= 10*scale:
        return pts, width

    # Thinning leaves the end of a round cap on a pixel center. Integrate
    # coverage along five parallel rays and subtract the cap's half-chord.
    # An endpoint is movable only if all rays actually reach the background.
    base = max(1., colors[owner] @ [.299, .587, .114])
    step = .2
    offsets = np.arange(-2*scale, 5*scale, step)
    lateral = width*np.linspace(-.22, .22, 5)
    half = np.sqrt((width*.5)**2-lateral**2)
    for p in (pts, pts[::-1]):
        n = min(round(12*scale), len(p)//3)
        axis = unit(p[0]-p[n])
        normal = axis[::-1]*[-1, 1]
        xy = p[0] + offsets[:, None, None]*axis + lateral[None, :, None]*normal
        scan = cv2.remap(gray, (xy-.5).astype(np.float32), None, cv2.INTER_LINEAR)
        weights = np.clip(1.-scan/base, 0., 1.)
        if weights[-2:].mean() > .17 or weights[:3].mean() < .65:
            continue
        coverage = np.maximum.accumulate(weights[::-1], axis=0)[::-1]
        extent = offsets[0]-step/2 + coverage.sum(axis=0)*step
        correction = np.median(extent-half)
        if abs(correction) < 2.3*scale:
            p[0] += axis*correction
    return pts, width


def _details(ink, graph, scale, width, spur, real, gray, labels, colors):
    """Trace only free ink inside a face (e.g. an eyebrow or open wave)."""
    if not real:
        yield from flat_details(ink, graph, scale, width, spur, gray, labels, colors, _center_detail)
        return
    boundary = np.zeros_like(ink, np.uint8)
    for e in graph.edges:
        if e.right and e.left:
            cv2.polylines(boundary, [np.rint(e.points-.5).astype(np.int32)], False, 1,
                          max(2, round(width+2*scale)))
    residual = (ink & (boundary == 0)).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(residual, connectivity=8)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < max(5, spur*scale**2) or max(w, h) < 4*scale:
            continue
        piece = np.pad(cc[y:y+h, x:x+w] == i, 1)
        skel = cl.cleanup_staircases(cl.zhang_suen_thin(piece))
        chains, _ = cl.build_topology_and_chains(skel)
        for chain in chains:
            if len(chain.points) < max(4, spur*scale):
                continue
            pts = np.asarray(chain.points) + [x-.5, y-.5]
            segs = fit_edge(pts, chain.closed, scale, tol=1.05*scale,
                            straight=.9*scale)
            if segs:
                yield path_d(segs, chain.closed), width


def _hex(color):
    return "#" + "".join(f"{c:02X}" for c in color)


def _region_holes(graph, rings):
    """Assign negative face walks to the smallest containing exterior.

    A game may hit-test or repaint a single path without its children.
    Even if two islands share a label they must not share a hole.
    """
    exteriors, holes = {}, {}
    for i, ring in reversed(list(enumerate(rings))):
        exteriors.setdefault(ring.face, []).append(i)
    for hole in graph.rings:
        if hole.area >= 0 or hole.face not in exteriors:
            continue
        candidates = exteriors[hole.face]
        pt = tuple(graph.edge(hole.refs[0]).points[0])
        for i in candidates:
            if len(candidates) > 1:
                contour = np.vstack([graph.edge(j).points[::1 if j > 0 else -1]
                                     for j in rings[i].refs]).astype(np.float32)
                if cv2.pointPolygonTest(contour, pt, False) < 0:
                    continue
            holes.setdefault(i, []).append(path_d(graph.segments(hole), True))
            break
    return holes


def _serialize(graph, colors, bg, shape, stroke, width, fixed, details, scale, loops,
               background, uniform, calibrated=None, *, rgb=None, polygon=None):
    """Paint exterior rings by containment, then stroke each edge once.

    In scalable previews the child subdivision covers each hole. Sorting by
    enclosed area guarantees parent first. Whole ink loops can supply fills
    via <use>. In game assets each path includes its own explicit holes.
    Shared sides are reserved exactly once, even at multi-way junctions.
    Fixed-width game assets keep explicit paths for the wireframe exporter.
    """
    h, w = shape
    rings = sorted((r for r in graph.rings if r.area > 0 and r.face != bg),
                   key=lambda r: -r.area)
    holes = _region_holes(graph, rings) if fixed else {}
    reusable = {} if fixed else (calibrated.reuse if calibrated else
                                  _share_loops(graph, rings, colors, scale))
    used = {abs(j) for i, chord in reusable.items() for j in rings[i].refs if j != chord}
    shorter, order = {}, range(len(rings))
    if not fixed and not uniform:
        shorter, order = covered_fills(graph, rings, reusable, loops, shape, scale)

    fills, inks, hexes = [], [], []
    effect = ' vector-effect="non-scaling-stroke"' if fixed else ''

    safe, thicker = (covered_ends(graph, calibrated.pens, scale)
                     if calibrated and not uniform else (set(), set()))
    # CairoSVG inherits a round group cap even on children that explicitly
    # request butt caps. Use the SVG default on a group with mixed caps.
    group_cap = '' if thicker else ' stroke-linecap="round"'

    pending = []

    def add_ink(d, sw, name=None, refs=None):
        cap = 'round'
        paint = f'id="{name}"' if name else f'fill="none" stroke={quoteattr(stroke)}'
        if thicker and not d.endswith("Z"):
            tips = {refs[0], -refs[-1]} if refs else set()
            cap = "butt" if tips <= safe and tips & thicker else "round"
            paint += f' stroke-linecap="{cap}"'
        pending.append((paint, d, sw, cap == 'butt'))

    def choose_width(refs):
        if uniform:
            return width
        if calibrated and refs and abs(refs[0]) in calibrated.pens:
            return calibrated.pens[abs(refs[0])]
        # Conserve the measured ink area when several edges share a stroke.
        # Short junction fragments should not determine a long arc's width.
        edges = [graph.edge(j) for j in refs if graph.edge(j).width]
        if not edges:
            return width
        # A near-black fill makes the stroke mass ambiguous. Prefer the
        # well-lit portions of a shared outline when estimating its pen size.
        reliable = [e for e in edges if min(colors[e.left].max(), colors[e.right].max()) > 32]
        edges = reliable or edges
        measured = sum(e.width * len(e.points) for e in edges) / sum(len(e.points) for e in edges)
        nominal = round(measured*2)/2
        return nominal if nominal > 0 and abs(measured-nominal) <= .06 else measured

    for i, r in enumerate(rings):
        color = _hex(colors[r.face])
        hexes.append(color)
        attrs = f'id="r{i+1}" data-region-idx="{i+1}" fill="{color}" stroke="none"'
        chord = reusable.get(i)
        refs = r.refs
        if chord is not None:
            cut = refs.index(chord)
            refs = refs[cut+1:] + refs[:cut]
            d = path_d([seg for j in refs for seg in graph.edge(j).oriented(j)], False)
        elif i in shorter:
            d = path_d(shorter[i], True)
        elif not fixed and id(r) in loops:
            center, radius = loops[id(r)]
            a, b = center - [radius, 0], center + [radius, 0]
            arc = (radius, radius, 0, 0, 1)
            d = path_d([Segment(a, b, arc=arc), Segment(b, a, arc=arc)], True)
        else:
            d = path_d(graph.segments(r), True)
            if i in holes:
                d = " ".join([d, *holes[i]])
        if i in reusable:
            name = f"outline{i+1}"
            fills.append(f'    <use {attrs} xlink:href="#{name}" />')
            add_ink(d, choose_width(refs), name, refs)
        else:
            fills.append(f'    <path {attrs} d="{d}" fill-rule="evenodd" />')
    chains = calibrated.chains if calibrated and not fixed else stroke_runs(graph, used, scale)
    for chain in chains:
        parts = [s for ref in chain for s in graph.edge(ref).oriented(ref)]
        closed = np.array_equal(parts[0].start, parts[-1].end)
        add_ink(path_d(parts, closed), choose_width(chain), refs=chain)
    for d, detail_width in details:
        add_ink(d, width if uniform else detail_width)

    runs = [(d, sw, butt) for _, d, sw, butt in pending]
    styles = polygon_pens(runs, rgb, scale, None if uniform or fixed else polygon)
    mixed = any(miter for _, miter in styles)
    group_join = '' if mixed else ' stroke-linejoin="round"'
    for (paint, d, _, _), (sw, miter) in zip(pending, styles):
        join = (' stroke-linejoin="miter"' if miter else ' stroke-linejoin="round"') if mixed else ''
        inks.append(f'    <path {paint} d="{d}" stroke-width="{fmt(sw)}"{effect}{join} />')

    svg = "\n".join([
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'  <rect id="canvas-bg" x="0" y="0" width="{w}" height="{h}" fill={quoteattr(background)} />',
        '  <g id="fills">',
        f'    <rect x="0" y="0" width="{w}" height="{h}" fill="{_hex(colors[bg])}" />',
        *(fills[i] for i in order), '  </g>',
        f'  <g id="ink" fill="none" stroke={quoteattr(stroke)} stroke-width="{fmt(width)}"'
        f'{group_cap}{group_join}>',
        *inks, '  </g>', '</svg>', '',
    ])
    return svg, hexes, len(inks), len(reusable)


def prepare(rgb, *, solid_radius_px=5.5, min_region_area=10, corner_angle_deg=36.,
            straight_tol=.85, bezier_error_tol=1., spur_len=5, profile="flat",
            calibration_steps=10):
    """Build the signed subdivision once. Only export settings vary later."""
    if profile not in ("flat", "h3"):
        raise ValueError(f"Unknown profile {profile}")
    real = profile == "h3"
    scale = max(.65, min(rgb.shape[:2]) / (832. if real else 512.))
    evidence = _Evidence()
    labels, colors, ink, gray = _partition(
        rgb, scale, max(3, round(min_region_area * scale**2 * .6)), solid_radius_px, real,
        evidence=evidence)
    trace_labels, disks = (labels, []) if real else nested_circles(rgb, labels, colors, scale)
    graph = trace(trace_labels)
    border = np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]
    bg = int(np.argmax(np.bincount(border)))
    widths, statuses = [], {}
    for j, e in enumerate(graph.edges, 1):
        runs = _sample_edge(e, gray, colors, scale, real)
        if runs is not None:
            statuses[j] = runs
        if e.width:
            widths.extend([e.width] * len(e.points))
    _split_ink_runs(graph, statuses)
    if not real:
        # At short bridges both ends fall within a junction. Its ink mass
        # includes neighboring strokes. Bound this overestimate by the
        # length-weighted typical width without thickening any fine pen.
        nominal = float(np.median(widths)) if widths else 2.*scale
        for e in graph.edges:
            if e.ink and e.width > nominal and len(e.points) < 18*scale:
                e.width = nominal
        _contract(graph, scale, evidence.filaments)
        release_contacts(graph, gray, scale)
    _junctions(graph, scale, real)
    loops = {} if real else _circular_rings(graph, scale)
    if not real:
        _interrupted_circles(graph, scale, colors)
        _visible_arcs(graph, scale)
        refine_contacts(graph, scale, loops, gray, _fit_circle)
        insert_circles(graph, disks)
    dark = (gray < 45).astype(np.uint8)
    ink_gap = None if real else cv2.distanceTransform(
        np.uint8(rgb.max(axis=2) > 89), cv2.DIST_L2, 5)
    for e in graph.edges:
        if e.segments:
            continue
        if not e.left or not e.right:
            # The frame is an exact clip boundary, including very short
            # segments between a T-junction and a corner of the image.
            diffs = np.diff(e.points, axis=0)
            bends = np.flatnonzero((diffs[1:] != diffs[:-1]).any(axis=1))+1
            points = e.points[np.r_[0, bends, len(e.points)-1]]
            e.segments = [Segment(a, b) for a, b in zip(points, points[1:])]
            continue
        if e.closed and not real:
            shape = solid_oval(e, rgb, colors, scale, nominal if widths else 0.)
            if not shape:
                shape = _round_loop(e, scale)
            if not e.anchored and not shape:
                shape = fit_rounded_box(e.points[:-1], scale, scale)
            if shape:
                e.segments = shape
                continue
            if not e.anchored and e.ink and e.width:
                _refine_loop(e, dark, scale)
        # H3 junctions often enclose features only a few pixels across.
        # Narrow the tangent window as well as the error budget there.
        detail = real and e.anchored
        e.segments = fit_edge(e.points, e.closed, scale*(.56 if detail else 1.),
                              tol=bezier_error_tol*scale*(.74 if detail else 1.),
                              straight=straight_tol*scale*(.65 if detail else 1.),
                              angle=corner_angle_deg*.9, anchored=e.anchored,
                              ink_gap=ink_gap if e.ink else None)
    _straight_junctions(graph, scale)
    crossings = [] if real else untangle(graph, scale)
    estimate = float(np.median(widths)) if widths else 2.*scale
    calibrated = None
    polygon = None
    clearances = 0
    if not real and calibration_steps > 0:
        calibrated = calibrate(graph, rgb, colors, bg, scale, estimate, _share_loops,
                               steps=calibration_steps, labels=labels)
        crossings = untangle(graph, scale)
        polygon = refine_polygon_junctions(graph, rgb, colors, scale)
        calibrated = refresh_polygon_plan(graph, colors, bg, scale, estimate,
                                          _share_loops, calibrated, polygon)
        calibrated = simplify(graph, rgb, bg, scale, loops, calibrated)
        clearances = preserve_passages(graph, rgb, colors, bg, scale, calibrated, evidence.joined)
    # Use the final, calibrated contact surface for pen lifts and narrow gaps.
    details = list(_details(ink, graph, scale, estimate, spur_len, real, gray, labels, colors))
    # Game geometry before copying each edge into its incident faces. Omit
    # the empty canvas frame and include all unshared detail strokes.
    active = {abs(j) for r in graph.rings if r.face not in (0, bg) for j in r.refs}
    active.update(j for j, edge in enumerate(graph.edges, 1) if edge.ink)
    game_cost = sum(len(graph.edge(j).segments) for j in active)
    for path, _ in details:
        tokens = path.split()
        game_cost += sum(tokens.count(cmd) for cmd in ("L", "C", "A"))
        if tokens[-1] == "Z" and tokens[1:3] != tokens[-3:-1]:
            game_cost += 1
    planar = {
        "reconnected_faces": len(evidence.joined),
        "pigment_filaments": len(evidence.filaments),
        "fitted_passages": clearances,
        "faces": len(colors)-1,
        "edges": len(graph.edges),
        "junctions": len(graph.nodes),
        "oriented_rings": len(graph.rings),
        "ink_edges": sum(e.ink for e in graph.edges),
        "shared_edges": sum(0 not in (e.left, e.right) and bg not in (e.left, e.right)
                            for e in graph.edges),
        "unique_segments": sum(len(e.segments) for e in graph.edges),
        "shared_game_segments": game_cost,
        "crossings": None if real else len(crossings),
        "free_strokes": len(details),
    }
    return Drawing(rgb, graph, colors, bg, scale, estimate, details, loops,
                   calibrated, polygon, planar)


@dataclass
class Drawing:
    """The calibrated boundaries, region walks and independent ink details."""
    rgb: np.ndarray
    graph: Graph
    colors: list
    bg: int
    scale: float
    estimate: float
    details: list
    loops: dict
    calibrated: InkPlan | None
    polygon: dict | None
    stats: dict

    def export(self, *, stroke_mode="scaled", stroke_width=None,
               stroke_color="#000000", background="#FFFFFF"):
        fixed = stroke_mode == "fixed"
        width = stroke_width if stroke_width is not None else (2. if fixed else self.estimate)
        svg, hexes, n_inks, reused = _serialize(
            self.graph, self.colors, self.bg, self.rgb.shape[:2], stroke_color, width, fixed,
            self.details, self.scale, self.loops, background, fixed or stroke_width is not None,
            self.calibrated, rgb=self.rgb, polygon=self.polygon)
        dark = sum(float(c @ [.299, .587, .114]) < 65 for c in self.colors[1:])
        info = {
            "mode": "track_b", "width": self.rgb.shape[1], "height": self.rgb.shape[0],
            "num_regions": len(hexes), "n_fills": len(hexes), "n_inks": n_inks,
            "num_solid_dark_regions": dark, "fill_hexes": hexes,
            "planar": dict(self.stats, reused_loops=reused), "svg_bytes": len(svg.encode()),
            "ink_stats": {"num_paths": n_inks, "estimated_stroke_width": round(self.estimate, 3),
                          "used_stroke_width": round(width, 3)},
        }
        # Only an unmodified black pen on flat art is comparable to the
        # input pixels. Custom pens and fixed hit paths must stay literal.
        h, w = self.rgb.shape[:2]
        if (stroke_mode == "scaled" and stroke_width is None and stroke_color == "#000000"
                and self.calibrated is not None and self.stats["crossings"] == 0
                and h == w and np.isclose(self.scale, h/512.) and hexes):
            from planar_layers import scaled_export
            return scaled_export(self, (svg, info), background)
        return svg, info


def clear_paint(root):
    """Clear the paint of an exported XML tree while retaining all visible ink.

    A layer can carry both its own pen and opaque paint over earlier pens.
    Two-group SVGs only need the foreground ink group. Return whether the
    geometry left on the canvas contains opaque masks.
    """
    fills = root.find("./*[@id='fills']")
    if fills is None:
        return False
    if not any(el.get("stroke", "none") != "none" for el in fills):
        root.remove(fills)
        return False
    for el in fills:
        el.set("fill", "white")
    return True


def vectorize(rgb, *, stroke_mode="scaled", stroke_width=None,
              stroke_color="#000000", solid_radius_px=5.5, min_region_area=10,
              corner_angle_deg=36., straight_tol=.85, bezier_error_tol=1.,
              spur_len=5, background="#FFFFFF", profile="flat", calibration_steps=10):
    drawing = prepare(
        rgb, solid_radius_px=solid_radius_px, min_region_area=min_region_area,
        straight_tol=straight_tol, bezier_error_tol=bezier_error_tol,
        corner_angle_deg=corner_angle_deg, spur_len=spur_len, profile=profile,
        calibration_steps=calibration_steps)
    return drawing.export(stroke_mode=stroke_mode, stroke_width=stroke_width,
                          stroke_color=stroke_color, background=background)

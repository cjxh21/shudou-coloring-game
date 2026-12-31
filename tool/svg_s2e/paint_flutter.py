"""Adapt a merged paint level to Flutter's existing decodePicture format.

Use the floating-point codec so that SVG controls and tiny targets survive.
The renderer draws one contour per block, then covers holes with later blocks.
The hit tester uses a separate polygon and picks the smallest enclosing area.
"""
from collections import defaultdict
from math import hypot
import xml.etree.ElementTree as ET

if __package__:
    from .paint_contours import cubics, flatten
    from .paint_topology import rings
else:
    from paint_contours import cubics, flatten
    from paint_topology import rings


def _block(source, contour, tolerance):
    points = [contour[0].a]
    curves = []
    for side in contour:
        if side.params:
            c1, c2 = side.params[:2], side.params[2:]
            points.extend(flatten(complex(*side.a), complex(*c1), complex(*c2),
                                  complex(*side.b), tolerance))
            curves.append(["cubic", c1, c2, side.b])
        else:
            points.append(side.b)
            curves.append(["line", side.b])
    points.pop()  # implicit polygon closure
    block = dict(regionId=source["id"], label=source["colorId"], polygon=points)
    if any(s.params for s in contour):
        block["curves"] = curves
    return block


def _straight_seams(edges):
    """Cancel split lines at shared vertices, allowing SVG's 0.001 rounding."""
    if any(e.params for e in edges):
        return False
    vertices = {e.a for e in edges} | {e.b for e in edges}
    counts = defaultdict(int)
    for side in edges:
        x, y = side.a
        dx, dy = side.b[0]-x, side.b[1]-y
        length = hypot(dx, dy)
        marks = []
        for u, v in vertices:
            along = (u-x)*dx + (v-y)*dy
            if 0 < along < dx*dx+dy*dy and abs((u-x)*dy-(v-y)*dx) <= .001*length:
                marks.append((along, (u, v)))
        chain = [side.a, *(p for _, p in sorted(marks)), side.b]
        for a, b in zip(chain, chain[1:]):
            counts[a, b] += 1
            counts[b, a] -= 1
    return not any(counts.values())


def _covered(hole, owners):
    pending = set(hole)
    used = set()
    while pending:
        adjacent = (owners.get(edge.reverse()) for edge in pending)
        child = next((loop for loop in adjacent if loop and loop not in used), None)
        if child is None:
            return bool(used) and _straight_seams(pending)
        used.add(child)
        for edge in child:
            if edge.reverse() in pending:
                pending.remove(edge.reverse())
            else:
                pending.add(edge)
    return True


def _area(loop):
    # Splicing adjacent faces can put an inner boundary before the outside.
    # Use sampled curves, since a lens can have just two distinct endpoints.
    points = [p for side in loop for part in cubics(side) for p in part.samples()[:-1]]
    return abs(sum(x*b-y*a for (x, y), (a, b) in zip(points, points[1:]+points[:1])))


def _contours(level):
    root = ET.fromstring(level["svg"])
    fills = root.find("./*[@id='fills']")
    if root.find("./*[@id='ink']/*") is not None:
        raise ValueError("Expected merged fills without an independent SVG stroke layer")
    if fills is None:
        raise ValueError("Missing SVG fills")
    cells = [el for el in fills if "data-region-idx" in el.attrib]
    if [int(el.get("data-region-idx")) for el in cells] != [r["id"] for r in level["regions"]]:
        raise ValueError("SVG and playable regions disagree on IDs or paint order")
    contours = []
    for region, node in zip(level["regions"], cells):
        idx = region["id"]
        if node.get("data-color-id") != str(region["colorId"]):
            raise ValueError(f"Label mismatch in region {idx}")
        loops = list(rings(node.attrib["d"]))
        if not loops or not all(loops):
            raise ValueError(f"Region {idx}: missing contour")
        if len(loops) > 1:
            loops.sort(key=_area, reverse=True)
        contours.append(loops)

    # Prove that each hole is tiled by later outer contours. Cancel opposite
    # shared sides, expanding across internal seams until the boundary is empty.
    owners = {}
    for region, loops in reversed(list(zip(level["regions"], contours))):
        idx = region["id"]
        for hole in loops[1:]:
            if not _covered(hole, owners):
                raise ValueError(f"Region {idx}: extra ring not covered by later blocks")
        outer = tuple(loops[0])
        for edge in outer:
            owners[edge] = outer
    return [[part for side in loops[0] for part in cubics(side)] for loops in contours]


def _unreachable(sources, blocks):
    """Require agreement between the topmost polygon and Flutter's smallest hit."""
    shapes = []
    for block in blocks:
        p = block["polygon"]
        xs, ys = zip(*p)
        edges = list(zip(p, p[1:]+p[:1]))
        area = abs(sum(x*b-y*a for (x, y), (a, b) in edges))
        shapes.append((min(xs), min(ys), max(xs), max(ys), edges, area))
    for index, source in enumerate(sources):
        x, y = source["x"], source["y"]
        best, topmost, smallest = None, None, float("inf")
        for i, (left, top, right, bottom, edges, area) in enumerate(shapes):
            if not (left <= x < right and top <= y < bottom):
                continue
            if sum((v > y) != (b > y) and x < (a-u)*(y-v)/(b-v)+u
                   for (u, v), (a, b) in edges) % 2:
                topmost = i
                if area < smallest:
                    best, smallest = i, area
        if best != index or topmost != index:
            yield source["id"]


def to_flutter_picture(level: dict) -> dict:
    """Preserve level order, labels and source-space coordinates, including the base."""
    sources = level["regions"]
    if len({r["id"] for r in sources}) != len(sources):
        raise ValueError("Duplicate playable region IDs")
    indices = defaultdict(list)
    for i, region in enumerate(sources):
        indices[region["colorId"]].append(i)
    palette = {}
    for color in level["palette"]:
        label = color["id"]
        if (str(label) in palette or sorted(color["indices"]) != indices[label]
                or color["count"] != len(indices[label])):
            raise ValueError(f"Palette mismatch for label {label}")
        palette[str(label)] = 0xff000000 | int(color["hex"][1:], 16)
    if len(palette) != len(indices):
        raise ValueError("Missing palette label")
    contours = _contours(level)
    for tolerance in (.25, .05, .01):
        blocks = [_block(b, c, tolerance) for b, c in zip(sources, contours)]
        misses = list(_unreachable(sources, blocks))
        if not misses:
            break
    else:
        raise ValueError(f"Flutter tap would miss regions {misses}")
    width, height = level["width"], level["height"]
    return dict(id=level["id"], name=level["name"], sourceWidth=width, sourceHeight=height,
                canvasLogicalWidth=width, canvasLogicalHeight=height, palette=palette,
                blocks=blocks)

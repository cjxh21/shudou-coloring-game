"""Exact shared-side operations on the fixed-width SVG exporter dialect.

Keep the actual Bezier controls. Coordinates are compared as emitted. No
raster trace or coordinate snapping is involved in removing a shared side.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import dist
import xml.etree.ElementTree as ET

NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)


@dataclass(frozen=True)
class Side:
    a: tuple
    b: tuple
    params: tuple = ()

    def reverse(self):
        p = self.params
        if len(p) == 4:
            p = p[2:] + p[:2]
        elif len(p) == 5:
            p = p[:4] + (1-p[4],)
        return Side(self.b, self.a, p)

    def command(self):
        cmd = {0: "L", 4: "C", 5: "A"}[len(self.params)]
        return cmd + " " + coords(self.params + self.b)

    def samples(self):
        # Only used for scale/area heuristics. Preserve arcs exactly on output.
        if len(self.params) != 4:
            return [self.a, self.b]
        x, y, u, v = self.params
        def point(t):
            s = 1-t
            return (self.a[0]*s**3 + 3*t*s*s*x + 3*s*t*t*u + self.b[0]*t**3,
                    self.a[1]*s**3 + 3*t*s*s*y + 3*s*t*t*v + self.b[1]*t**3)
        return [self.a, *(point(i/8) for i in range(1, 8)), self.b]


def coords(values):
    return " ".join(str(int(v)) if v == int(v) else str(v) for v in values)


def rings(d, *, closed=True):
    """The frozen fixed exporter uses explicit absolute M/L/C/A/Z commands."""
    tokens = iter(d.split())
    edges = []
    start = None
    for cmd in tokens:
        if cmd == "M":
            if start is not None:
                if closed:
                    raise ValueError("Unclosed fill")
                yield edges
            start = last = (float(next(tokens)), float(next(tokens)))
            edges = []
        elif cmd == "Z":
            if last != start:
                edges.append(Side(last, start))
            yield edges
            start, edges = None, []
        elif cmd in ("L", "C", "A"):
            args = tuple(float(next(tokens)) for _ in range({"L": 2, "C": 6, "A": 7}[cmd]))
            edges.append(Side(last, args[-2:], args[:-2]))
            last = args[-2:]
        else:
            raise ValueError(f"Unsupported path command {cmd!r}")
    if start is not None:
        if closed:
            raise ValueError("Unclosed fill")
        yield edges


def join(drawing, members):
    """Splice oriented cycles at each pair of opposite half-edges.

    Walk through the twin's successor to leave the merged face on the same
    side. In particular a vertex shared by several rings cannot swap holes.
    """
    edges, successor = [], []
    for idx in sorted(members):
        for loop in drawing.loops[idx]:
            if not loop:
                continue
            first = len(edges)
            edges.extend(loop)
            successor.extend(range(first+1, len(edges)))
            successor.append(first)
    internal = {}
    pending = defaultdict(list)
    for i, side in enumerate(edges):
        twin = side.reverse()
        if pending.get(twin):
            j = pending[twin].pop()
            internal[i], internal[j] = j, i
        else:
            pending[side].append(i)
    parts = []
    visited = set(internal)
    for start in range(len(edges)):
        if start in visited:
            continue
        ring, i = [], start
        while i not in visited:
            visited.add(i)
            ring.append(edges[i])
            i = successor[i]
            while i in internal:
                i = successor[internal[i]]
        if start != i or ring[-1].b != ring[0].a:
            raise ValueError("Broken boundary after splice")
        parts.append("M " + coords(ring[0].a))
        if not ring[-1].params:
            ring.pop()  # implicit closing line
        parts.extend(side.command() for side in ring)
        parts.append("Z")
    if not parts:
        raise ValueError("Empty merged region")
    return " ".join(parts)


class Drawing:
    def __init__(self, svg):
        self.root = ET.fromstring(svg)
        fills = self.root.find("./*[@id='fills']")
        self.ink = self.root.find("./*[@id='ink']")
        self.nodes = {int(el.attrib["data-region-idx"]): el for el in fills if "data-region-idx" in el.attrib}
        if (len(self.nodes) != len(fills)-1 or not fills[0].tag.endswith("rect")
                or any(i < 1 or i > 0xffffff for i in self.nodes)):
            raise ValueError("Expected one base and uniquely numbered fixed paths")
        self.loops = {}
        self.buffers = {}
        self.order = {key: rank for rank, key in enumerate(self.nodes)}
        self.area, self.perimeter = {}, {}
        self.neighbors = defaultdict(lambda: defaultdict(float))
        self.pen = defaultdict(float)
        self.shared = defaultdict(list)
        inky = set()
        if self.ink is not None:
            for el in self.ink:
                for line in rings(el.attrib["d"], closed=False):
                    inky.update(line)
        owners = defaultdict(list)
        self.scale = 390 / float(self.root.attrib["width"])
        for i, el in self.nodes.items():
            if el.tag != f"{{{NS}}}path" or "transform" in el.attrib:
                raise ValueError("Expected plain fixed paths")
            self.loops[i] = list(rings(el.attrib["d"]))
            area = perimeter = 0.
            for k, loop in enumerate(self.loops[i]):
                cross = 0.
                for side in loop:
                    points = side.samples()
                    length = sum(dist(a, b) for a, b in zip(points, points[1:])) * self.scale
                    cross += sum(x*v-y*u for (x,y),(u,v) in zip(points, points[1:]))
                    perimeter += length
                    owners[side].append((i, length))
                area += abs(cross) * (.5 if not k else -.5)
            self.area[i] = max(.01, area * self.scale**2)
            self.perimeter[i] = perimeter
        for side, entries in owners.items():
            twin = side.reverse()
            if len(entries) != 1 or len(owners.get(twin, ())) != 1:
                continue
            i, length = entries[0]
            j = owners[twin][0][0]
            if i == j or not length:
                continue
            self.neighbors[i][j] += length
            if i < j:
                self.shared[i, j].append(side)
            if side in inky or twin in inky:
                self.pen[i, j] += length

    def raster_ids(self, svg, width):
        """Off-screen ownership buffer for checking the SVG's own paint order."""
        import cairosvg
        import cv2
        import numpy as np

        root = ET.fromstring(svg)
        ink = root.find("./*[@id='ink']")
        if ink is not None:
            root.remove(ink)
        for el in root.iter():
            if el.tag.endswith("rect"):
                el.set("fill", "#000000")
            if "data-region-idx" in el.attrib:
                el.set("shape-rendering", "crispEdges")
                el.set("fill", f"#{int(el.attrib['data-region-idx']):06x}")
        h = round(width*float(root.get("height"))/float(root.get("width")))
        data = cairosvg.svg2png(bytestring=ET.tostring(root), output_width=width, output_height=h)
        b, g, r = cv2.split(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR))
        return b + 256*g.astype(np.int32) + 65536*r.astype(np.int32)

    def conflicts(self, groups, svg, *, touched=None):
        """A fitted outline may overlap a third face near a sharp tip.

        Reject unions that change ownership at source or supersampled phone
        scale. Allow a one-sample difference only on a shared raster boundary.
        This uses the input SVG alone, never any reference image or test data.
        """
        import numpy as np

        owner = np.arange(max(self.nodes)+1, dtype=np.int32)
        for group, members in groups.items():
            owner[list(members)] = group
        reject = set()
        for width in sorted({int(self.root.get("width")), 390*4}):
            if width not in self.buffers:
                self.buffers[width] = self.raster_ids(ET.tostring(self.root), width)
            expected = owner[self.buffers[width]]
            actual = self.raster_ids(svg, width)
            y, x = np.nonzero(expected != actual)
            for row, col in zip(y, x):
                patch = np.s_[max(row-1, 0):row+2, max(col-1, 0):col+2]
                a, b = int(expected[row, col]), int(actual[row, col])
                if a not in actual[patch] or b not in expected[patch]:
                    reject.update((a, b))
                    if touched is not None:
                        touched.update(self.buffers[width][patch].ravel().tolist())
        return {i for i in reject if i in groups and len(groups[i]) > 1}

    def export(self, groups, colors):
        root = ET.fromstring(ET.tostring(self.root))
        ink = root.find("./*[@id='ink']")
        if ink is not None:
            root.remove(ink)
        fills = root.find("./*[@id='fills']")
        del fills[1:]
        for i in sorted(groups, key=self.order.get):
            members = sorted(groups[i])
            d = self.nodes[i].attrib["d"] if len(members) == 1 else join(self, members)
            ET.SubElement(fills, f"{{{NS}}}path", {
                "id": "r"+str(i), "data-region-idx": str(i), "fill": colors[i],
                "data-members": " ".join(map(str, members)), "fill-rule": "evenodd",
                "stroke": "none", "d": d})
        return ET.tostring(root, encoding="unicode")

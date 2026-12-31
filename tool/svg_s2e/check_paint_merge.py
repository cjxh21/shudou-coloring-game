"""Check a flat paint SVG against a merged, ink-free export. Usage: before.svg after.svg."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cairosvg
import cv2
import numpy as np
from PIL import ImageColor


PHONE_WIDTH = 390
SCALE = 4  # each mobile pixel has 16 independent coverage samples


def _load(path, merged):
    root = ET.parse(path).getroot()
    for parent in list(root.iter()):
        for child in list(parent):
            if child.get("id") == "ink":
                if merged:
                    raise ValueError("unexpected #ink")
                parent.remove(child)
    fills = root.find(".//*[@id='fills']")
    if fills is None:
        raise ValueError("missing #fills")
    box = root.get("viewBox", "0 0 {} {}".format(root.get("width"), root.get("height")))
    x, y, w, h = map(float, re.split(r"[\s,]+", box.strip()))
    if min(w, h) <= 0:
        raise ValueError("invalid viewBox")

    paths = [e for e in fills.iter() if e.tag.split("}")[-1] == "path"]
    identity = not any("data-members" in e.attrib for e in paths)
    ids, colors, members, background = [], [], [], []
    for e in root.iter():
        tag = e.tag.split("}")[-1]
        if tag not in ("svg", "g", "path", "rect", "title", "desc"):
            raise ValueError(f"unsupported paint element {tag}")
        if e.get("stroke", "none") != "none" or any(
            key in e.attrib for key in ("style", "opacity", "fill-opacity", "mask", "clip-path")
        ):
            raise ValueError(f"expected opaque, unstyled, stroke-free fills at {e.get('id', tag)}")
        if tag not in ("rect", "path"):
            continue
        color = ImageColor.getrgb(e.get("fill", "black"))
        if len(color) != 3:
            raise ValueError("expected opaque RGB fill")
        if tag == "rect" and "data-region-idx" not in e.attrib:
            background.append((dict(e.attrib), len(ids)))
            code = 0
        else:
            if tag != "path" or "data-region-idx" not in e.attrib or e not in paths:
                raise ValueError(f"expected numbered path in #fills at {e.get('id', tag)}")
            idx = int(e.get("data-region-idx"))
            commands = "".join(re.findall("[a-df-z]", e.get("d", "").upper(), re.I))
            if not re.fullmatch(r"(?:M[^MZ]+Z)+", commands):
                raise ValueError(f"unclosed or empty subpath at #{idx}")
            if not identity and merged:
                group = e.get("data-members", "").split()
                if not group:
                    raise ValueError(f"missing data-members at #{idx}")
                members.append(list(map(int, group)))
            else:
                members.append([idx])
            ids.append(idx)
            colors.append(color)
            code = len(ids)
        # Render a dense ID per path. Never infer IDs from possibly identical fill colors.
        e.set("shape-rendering", "crispEdges")
        e.set("fill", f"#{code:06x}")
    duplicates = [k for k, count in Counter(ids).items() if count > 1]
    if not ids or duplicates:
        raise ValueError(f"missing paths or duplicate region IDs {duplicates}")
    return root, (x, y, w, h), [None, *ids], colors, members, background


def _render(root, width, height):
    png = cairosvg.svg2png(bytestring=ET.tostring(root), output_width=width,
                          output_height=height, background_color="black")
    b, g, r = cv2.split(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR))
    return b + 256 * g.astype(np.int32) + 65536 * r.astype(np.int32)


def _near(a, b):
    """Does the other image contain this exact label within one sample?"""
    h, w = a.shape
    pad = np.pad(b, 1, mode="edge")
    found = np.zeros_like(a, dtype=bool)
    for i in range(3):
        for j in range(3):
            found |= a == pad[i:i+h, j:j+w]
    return found


def _mobile(labels, ids):
    area = np.bincount(labels.ravel(), minlength=len(ids))[1:] / SCALE**2
    # A 2 px disk must fit inside one label, including on the image edges.
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * SCALE + 1,) * 2)
    a = labels.astype(np.float32)
    inside = cv2.erode(a, disk, borderValue=-1) == cv2.dilate(a, disk)
    large = np.unique(labels[inside])
    return {
        "invisible": [idx for idx, v in zip(ids[1:], area) if v == 0],
        **{f"area_lt_{n}": int((area < n).sum()) for n in (4, 10, 16)},
        "no_2px_radius": len(ids) - 1 - int((large > 0).sum()),
    }


def _lab(colors):
    rgb = np.asarray(colors, np.float32)[None, :, :] / 255
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[0]


def check(before: Path, after: Path) -> dict:
    """Return JSON-ready structural, geometry, color and mobile diagnostics."""
    result = {"ok": False, "errors": []}
    errors = result["errors"]
    try:
        a, box, old, colors, _, bg = _load(before, False)
        b, box2, new, palette, groups, bg2 = _load(after, True)
    except (ET.ParseError, OSError, ValueError) as exc:
        errors.append(str(exc))
        return result
    result.update(before_regions=len(old)-1, after_regions=len(new)-1,
                  background={"preserved": bg == bg2, "layers": len(bg)})
    if bg != bg2:
        errors.append("background rectangles, colors or paint order changed")
    if box != box2:
        errors.append(f"viewBox changed from {box} to {box2}")
    counts = Counter(i for group in groups for i in group)
    missing = sorted(set(old[1:]) - counts.keys())
    extra = sorted(counts.keys() - set(old[1:]))
    repeated = [i for i, n in counts.items() if n > 1]
    if missing or extra or repeated:
        errors.append(f"missing members {missing}, extra {extra}, repeated {repeated}")
    if errors:
        return result

    x0, y0, w, h = box
    width = PHONE_WIDTH * SCALE
    height = max(1, round(width * h / w))
    original, actual = (_render(doc, width, height) for doc in (a, b))
    owners = {i: k for k, group in enumerate(groups, 1) for i in group}
    mapping = np.array([0, *(owners[i] for i in old[1:])], np.int32)
    expected = mapping[original]
    different = expected != actual
    raw = int(different.sum())
    if raw:
        different &= ~(_near(expected, actual) & _near(actual, expected))
    bad = int(different.sum())
    examples = []

    def location(pos):
        row, col = divmod(int(pos), width)
        return [round(x0+(col+.5)*w/width, 3), round(y0+(row+.5)*h/height, 3)]

    if bad:
        errors.append(f"{bad} samples assigned to wrong region")
        positions = np.flatnonzero(different)
        pairs = original.flat[positions].astype(np.int64)*len(new) + actual.flat[positions]
        _, first, sizes = np.unique(pairs, return_index=True, return_counts=True)
        for j in np.argsort(-sizes)[:10]:
            p = positions[first[j]]
            examples.append(dict(xy=location(p), source=old[original.flat[p]],
                                 expected=new[expected.flat[p]], actual=new[actual.flat[p]],
                                 samples=int(sizes[j])))
    result["geometry"] = dict(width=width, height=height, mismatches=bad,
                              boundary_only=raw-bad, examples=examples)
    result["mobile"] = dict(width=PHONE_WIDTH, before=_mobile(original, old),
                            after=_mobile(actual, new))

    # Compare each old color to its declared replacement, weighted by visible area.
    sizes = np.bincount(original.ravel(), minlength=len(old))[1:]
    delta = np.linalg.norm(_lab(colors)-_lab(palette)[mapping[1:]-1], axis=1)
    worst = []
    for j in np.argsort(-delta)[:10]:
        if delta[j] == 0:
            break
        p = np.argmax(original == j+1) if sizes[j] else None
        worst.append(dict(source=old[j+1], target=new[mapping[j+1]],
                          xy=location(p) if p is not None else None,
                          delta_e=round(float(delta[j]), 3),
                          area_390=float(sizes[j]/SCALE**2)))
    result["color"] = dict(metric="CIE76", max=round(float(delta.max()), 3),
                           visible_mean=round(float(delta @ sizes / max(sizes.sum(), 1)), 3),
                           regions_gt_10=int((delta > 10).sum()), worst=worst)
    result["ok"] = not errors
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    report = check(args.before, args.after)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["ok"] else 1)

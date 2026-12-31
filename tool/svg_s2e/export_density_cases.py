#!/usr/bin/env python3
"""Stage cached game SVGs, redraws and mobile anchor density for /qa offline."""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image


WIDTH = 374  # 390 CSS px viewport minus the two 8 px gutters
SIDE = 48
CASES = (
    ("guochao", "国潮少女", "人像"),
    ("blue", "蓝棚人像", "人像"),
    ("mint", "薄荷花园", "人像"),
    ("dog", "宠物犬", "宠物"),
    ("cat_old", "窗台橘猫", "宠物"),
)
PORTRAITS = (("guochao_gpt", "花影"), ("guochao", "折扇"), ("guochao_alt", "简约"))
EXTRAS = (("jumping_cat", "跳跃小猫", "宠物"), ("two_cats", "双猫同框", "宠物"))


def peak_window(points: list[dict], width: int, height: int) -> dict:
    """Count manual anchors in the densest closed square, in CSS pixels.

    Any optimal square can slide until its left edge touches an anchor.
    In each such strip scan y in order with two pointers, keeping the first
    maximum. Center the reported box on its anchors, clipped to the canvas.
    """
    scale = WIDTH / width
    canvas_height = height * scale
    anchors = sorted(
        ((p["x"] * scale, p["y"] * scale,
          p["r"] * scale * 12 < 3.5 + 1.1 * len(str(p["colorId"]))) for p in points),
        key=lambda a: a[1],
    )
    best = []
    for x in sorted({a[0] for a in anchors}):
        strip = [a for a in anchors if x <= a[0] <= x + SIDE]
        start = 0
        for end, (_, y, _) in enumerate(strip, 1):
            while y > strip[start][1] + SIDE:
                start += 1
            if end - start > len(best):
                best = strip[start:end]

    def origin(axis, limit):
        values = [a[axis] for a in best]
        if not values:
            return 0
        center = (min(values) + max(values) - SIDE) / 2
        return max(0, min(limit - SIDE, center))

    return dict(n=len(best), left=origin(0, WIDTH), top=origin(1, canvas_height),
                side=SIDE, width=WIDTH, height=canvas_height, missing12=sum(a[2] for a in best))


def _read(folder: Path, name: str, suffix: str, files: dict):
    level = json.loads((folder / f"{name}.json").read_bytes())
    svg = level["svg"]
    # Only accept the flat game's static vector vocabulary. No embedded
    # photographs, scripts, metadata or external resource references.
    tags = {"svg", "g", "rect", "path"}
    attrs = {"id", "x", "y", "width", "height", "viewBox", "d", "fill", "stroke",
             "fill-rule", "data-members", "data-color-id", "data-region-idx"}
    for el in ET.fromstring(svg).iter():
        if (el.tag.removeprefix("{http://www.w3.org/2000/svg}") not in tags
                or el.attrib.keys() - attrs or (el.text or "").strip() or (el.tail or "").strip()
                or any("url(" in v.lower() for v in el.attrib.values())):
            raise ValueError(f"{name}: unexpected game SVG content")
    filename = f"density_{name}_{suffix}.svg"
    files[filename] = svg.encode("utf-8")
    auto = set(level["autoRegions"])
    points = [{k: r[k] for k in ("id", "x", "y", "r", "colorId")}
              for r in level["regions"] if r["id"] not in auto]
    width, height = level["width"], level["height"]
    return dict(svg=f"/qa/{filename}", width=width, height=height, points=points,
                regions=len(points), colors=len(level["palette"]), autoIds=sorted(auto),
                segments=level["meta"]["sharedSegments"], peak=peak_window(points, width, height))


def _importance(root: Path, name: str, current: dict, files: dict) -> list[dict]:
    """Audit the generated maps at manual anchors, never use them to edit a level."""
    maps = []
    for mode, title, legend in [
        ("heat", "连续热图", "红橙越暖，提示词要求保留的细节越多。蓝色代表低关注。"),
        ("mask", "分色", "红色预期是头、手爪和关键文字，绿色是其余主体，黑色是背景。"),
        ("gray", "灰度", "提示词要求越白越重要，依次为关键细节、主体、次要物和背景。"),
    ]:
        path = root / mode / f"{name}.png"
        if mode == "gray" and not path.exists():
            continue
        dest = f"density_{name}_{mode}.png"
        w, h = current["width"], current["height"]
        with Image.open(path, formats=["PNG"]) as image:
            if image.size != (round(w / 32) * 32, round(h / 32) * 32) or image.info:
                raise ValueError(f"{name}: unexpected map dimensions or metadata")
            rgb = image.convert("RGB")
        if mode in ("mask", "heat"):
            p = current["peak"]
            counts = [0, 0, 0, 0]
            for point in current["points"]:
                x, y = point["x"] / w, point["y"] / h
                if (p["left"] <= x * p["width"] <= p["left"] + p["side"]
                        and p["top"] <= y * p["height"] <= p["top"] + p["side"]):
                    r, g, b = rgb.getpixel((int(x * rgb.width), int(y * rgb.height)))
                    if max(r, g, b) < 128:
                        counts[2] += 1
                    elif r > max(g, b) + 64:
                        counts[0] += 1
                    elif g > max(r, b) + 64:
                        counts[1] += 1
                    else:
                        counts[3] += 1
            if sum(counts) != p["n"]:
                raise ValueError(f"{name}: peak count mismatch")
            if mode == "mask":
                legend += " 最密框内的色块中心落在红区 {}、绿区 {}、暗区 {}、不确定 {}。".format(*counts)
            else:
                legend += f" 最密框中 {counts[0]} / {p['n']} 个色块中心落在红色热点。"
        files[dest] = path.read_bytes()
        maps.append(dict(mode=mode, label=f"H3 · {title}" + ("" if mode == "heat" else "重要性图"), legend=legend,
                         src=f"/qa/{dest}"))
    return maps


def export_cases(new: Path, old: Path, out: Path, maps: Path | None = None) -> dict:
    """Prepare a fresh staging directory. Never enumerate or publish the inputs."""
    files = {}
    samples = []
    for name, title, category in CASES + (EXTRAS if maps else ()):
        extra = (name, title, category) in EXTRAS
        folder = old if extra else new
        current = _read(folder, name, "new", files)
        importance = _importance(maps, name, current, files) if maps else []
        baselines = []
        variants = PORTRAITS if name == "guochao" else ((name, "H3"),)
        for stem, label in () if extra else variants:
            previous = _read(old, stem, "old", files)
            baselines.append(dict(label=label, svg=previous["svg"],
                                  regions=previous["regions"], peak=previous["peak"]["n"]))
        redraw = f"density_{name}_flat.png"
        path = folder / f"{name}_flat.png"
        with Image.open(path, formats=["PNG"]) as image:
            if image.size != (current["width"], current["height"]) or image.info:
                raise ValueError(f"{name}: unexpected redraw dimensions or metadata")
        files[redraw] = path.read_bytes()
        original = baselines[0]["svg"] if baselines else importance[0]["src"]
        samples.append(dict(id=name, title=title, category=category, **current, importance=importance,
                            original=original, baselines=baselines, redraw=f"/qa/{redraw}"))
    manifest = dict(engine="Seedream 5.0 Flash", samples=samples)
    files["density.json"] = json.dumps(manifest, ensure_ascii=False, allow_nan=False).encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected an empty staging directory: {out}")
    for name, content in files.items():
        with (out / name).open("xb") as destination:
            destination.write(content)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--new", "--old", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--maps", type=Path, help="Include local H3 probes and both cat levels")
    manifest = export_cases(**vars(parser.parse_args()))
    for sample in manifest["samples"]:
        old = [b["peak"] for b in sample["baselines"]]
        peak = sample["peak"]
        print(f"{sample['id']}: peak {old} -> {peak['n']}, missing12={peak['missing12']}, "
              f"manual={sample['regions']}, segments={sample['segments']}")


if __name__ == "__main__":
    main()

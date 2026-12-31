"""Compare saved Level v2 files with the reference renderer, outside timings."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cairosvg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(level, guides=False, width=None):
    svg = ET.fromstring(level["svg"])
    if guides:
        for path in svg.find("./*[@id='fills']"):
            path.set("fill", "#ffffff")
            if path.get("data-region-idx"):
                path.set("stroke", "#937f69")
                path.set("stroke-width", str(level["width"]/width))
    raw = cairosvg.svg2png(bytestring=ET.tostring(svg), output_width=width)
    return Image.open(BytesIO(raw)).convert("RGB")


def chart(old, new, path, extra=None):
    """Separate wireframe and completed-board renderings in matching viewports."""
    levels = [old, new] if extra is None else [old, new, extra]
    width = 530 if len(levels) == 2 else 448
    title = ["Baseline", "Protected", "Compact"]
    label = ImageFont.truetype("arial.ttf", 20) if Path("C:/Windows/Fonts/arial.ttf").exists() else ImageFont.load_default(size=20)
    height = render(old, width=width).height
    pad = 16
    sheet = Image.new("RGB", (len(levels)*(width+pad)+pad, 2*(height+pad)+58), "#f5f0e7")
    draw = ImageDraw.Draw(sheet)
    for i, level in enumerate(levels):
        x = pad + i*(width+pad)
        text = f"{title[i]}   /   {len(level['regions'])} regions   /   {len(level['palette'])} colors"
        draw.text((x, 14), text, fill="#3a322a", font=label)
        sheet.paste(render(level, width=width, guides=True), (x, 52))
        sheet.paste(render(level, width=width), (x, 52+pad+height))
    sheet.save(path)


def members(level):
    return {member: (r["colorId"], level["palette"][r["colorId"]-1]["hex"])
            for r in level["regions"] for member in r["members"]}


def compare(before, after, output, compact=None):
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    for size in ("1k", "original"):
        paths = sorted((before/size).glob("p??.json"))
        assert len(paths) == 6
        for path in paths:
            old = json.loads(path.read_bytes())
            new = json.loads((after/size/path.name).read_bytes())
            assert old["sourceSvg"] == new["sourceSvg"], path
            assert members(old) == members(new), path
            assert old["meta"]["excludedRegionIds"] == new["meta"]["excludedRegionIds"]
            assert [p["hex"] for p in old["palette"]] == [p["hex"] for p in new["palette"]]
            assert len(old["regions"]) == new["meta"]["beforeSameColorMerge"]
            assert new["meta"]["nativeFit"]
            delta = np.abs(np.asarray(render(old), np.int16) - np.asarray(render(new), np.int16))
            row = dict(size=size, image=path.stem, exactPct=float((delta.max(axis=2)==0).mean()*100),
                       rgbMAE=float(delta.mean()), changedOver8=int((delta.max(axis=2)>8).sum()),
                       pixels=int(delta.size//3))
            rows.append(row)
            print(row)
            if size == "original" and path.stem in ("p03", "p04", "p08"):
                extra = None
                if compact and path.stem == "p04":
                    extra = json.loads((compact / path.name).read_bytes())
                    assert members(old) == members(extra)
                chart(old, new, output / (path.stem + ".png"), extra)
    (output / "pixels.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("before", "after", "out", "compact"):
        parser.add_argument("--"+flag, type=Path, required=flag != "compact")
    args = parser.parse_args()
    compare(args.before, args.after, args.out, args.compact)

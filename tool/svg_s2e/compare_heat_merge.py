"""Build a local QA bundle for the existing seven redraws; never publish or redraw."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from tool.color_event.vectorizer import validate_level
from . import export_density_cases as qa, flat_game, heat_merge, paint_level


# Viewing bookmarks in the cached redraws, solely for human inspection.
# These coordinates never go into partitioning, heat scoring, or fitting.
VIEWS = {
    "guochao": [("eyes","眼睛与眼镜",460,252,8), ("texture","旗袍花纹",463,393,4),
                ("text","扇面书法",460,514,2)],
    "blue": [("eyes","双眼",419,193,8), ("face","五官",417,208,4),
             ("texture","衣扣",475,490,8)],
    "mint": [("eyes","双眼",405,141,8), ("face","五官",406,159,4),
             ("texture","花丛",79,917,4)],
    "dog": [("eyes","双眼",423,404,4), ("fur","胸前毛发",415,675,4),
            ("paws","趾部",382,1038,4), ("texture","碎石",314,1115,4)],
    "cat_old": [("eyes","眼睛",879,552,8), ("fur","背部条纹",533,420,4),
                ("texture","窗外灯光",1012,281,4)],
    "jumping_cat": [("eyes","猫眼与鼻尖",512,396,8), ("fur","背部毛色",508,566,4),
                    ("texture","墙板孔洞",681,79,4)],
    "two_cats": [("eyes","猫眼",511,495,8), ("fur","毛色与前爪",509,565,4),
                 ("texture","墙板孔洞",799,226,4)],
}


def align_palette(level, reference):
    """Restore the same color numbers for preview even if area sorting changed."""
    ids = {p["hex"]: p["id"] for p in reference["palette"]}
    mapping = {p["id"]: ids[p["hex"]] for p in level["palette"]}
    if len(ids) != len(mapping):
        raise ValueError("Lost a swatch")
    for p in level["palette"]:
        p["id"] = mapping[p["id"]]
    level["palette"].sort(key=lambda p: p["id"])
    for point in level["regions"]:
        point["colorId"] = mapping[point["colorId"]]
    tree = ET.fromstring(level["svg"])
    for node in tree.findall(".//*[@data-color-id]"):
        node.set("data-color-id", str(mapping[int(node.get("data-color-id"))]))
    level["svg"] = ET.tostring(tree, encoding="unicode")
    key = hashlib.sha256((paint_level.SCHEMA + "\n" + level["svg"]).encode()).hexdigest()
    level["id"] = "paint_" + key[:24]
    validate_level(level)


def _dump(file, data):
    with file.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)


def compare(root, destination):
    """Read frozen inputs and levels. Store full data privately, only safe assets in qa/."""
    if destination.exists():
        raise FileExistsError(destination)
    cv2.setNumThreads(1)
    stage = destination / "qa"
    stage.mkdir(parents=True)
    rows, report = [], {}
    for name, title, category in qa.CASES + qa.EXTRAS:
        folder = root / "seedream5" if (name, title, category) in qa.CASES else root
        heat_path = root / "h3_importance" / "heat" / f"{name}.png"
        flat_path = folder / f"{name}_flat.png"
        with Image.open(flat_path, formats=["PNG"]) as image, Image.open(heat_path, formats=["PNG"]) as hm:
            if image.info or hm.info:
                raise ValueError("Not a metadata-free redraw and heat map")
            rgb = np.asarray(image.convert("RGB"))
            heat = np.asarray(hm.convert("RGB"))
        start = perf_counter()
        labels, colors = flat_game.partition(rgb)
        sample_stats = {"partitionSec": perf_counter() - start}
        base = flat_game.trace(labels, colors)
        frozen = json.loads((folder / f"{name}.json").read_bytes())
        if base["svg"] != frozen["svg"] or base["regions"] != frozen["regions"]:
            raise ValueError(f"{name}: original pipeline no longer matches the frozen input")
        files = {}
        before = qa._read(folder, name, "new", files)
        files[f"density_{name}_flat.png"] = flat_path.read_bytes()
        files[f"density_{name}_heat.png"] = heat_path.read_bytes()
        row = dict(id=name, title=title, category=category, before=before,
                   redraw=f"/qa/density_{name}_flat.png", heat=f"/qa/density_{name}_heat.png")
        for mode in ("after", "detail"):
            start = perf_counter()
            merged, inks, audit = heat_merge.merge(
                labels, colors, heat, rgb=rgb if mode == "detail" else None)
            audit["mergeSec"] = perf_counter() - start
            level = flat_game.trace(merged, inks)
            audit["fitSec"] = perf_counter() - start - audit["mergeSec"]
            align_palette(level, base)
            audit["excluded"] = len(level["meta"]["excludedRegionIds"])
            audit["crossings"] = level["meta"]["crossings"]
            sample_stats[mode] = audit
            sub = destination / mode
            sub.mkdir(exist_ok=True)
            _dump(sub / f"{name}.json", level)
            entry = qa._read(sub, name, mode, files)
            svg_name = f"merge_{name}_{mode}.svg"
            files[svg_name] = files.pop(Path(entry["svg"]).name)
            entry["svg"] = "/qa/" + svg_name
            row[mode] = entry
        row["views"] = VIEWS[name]
        report[name] = sample_stats
        rows.append(row)
        for filename, contents in files.items():
            (stage / filename).write_bytes(contents)
        print(name, [(s["regions"], s["peak"]["n"], s["peak"]["missing12"], s["segments"])
                     for s in [before, row["after"], row["detail"]]], flush=True)
    _dump(destination / "report.json", report)
    _dump(stage / "merge.json", dict(engine="热图与局部密度", samples=rows))
    (stage / "photos.html").write_bytes(Path(__file__).with_name("demo").joinpath("photos.html").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compare(args.root, args.out)

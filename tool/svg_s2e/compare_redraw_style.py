"""Compare cached Seedream redraws with the same SVG pipeline, entirely offline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import export_density_cases as qa, fidelity_partition, fidelity_trace
from .compare_fidelity import _dump, _score


# These coordinates are QA bookmarks only. They never enter the vectorizer.
PORTRAITS = (
    ("p01", "树影下的微笑", "半身人像", [
        ("eyes", "眼睛与肤色", 391, 496, 4),
        ("texture", "树叶与光斑", 148, 277, 4),
        ("hand", "手指与白裙", 392, 1128, 4),
    ]),
    ("p02", "林间吉他手", "人物与乐器", [
        ("eyes", "眼睛与镜框", 498, 253, 4),
        ("beard", "笑容与胡须", 521, 358, 4),
        ("strings", "手指与琴弦", 384, 748, 4),
    ]),
    ("mint", "薄荷花园", "花园全身像", [
        ("eyes", "眼睛与笑容", 407, 151, 8),
        ("hair", "卷发与衣领", 361, 244, 4),
        ("flowers", "花丛与栅栏", 688, 801, 4),
    ]),
)


def _pair(out, row, variants, frozen=None):
    cv2.setNumThreads(1)
    name = row["id"]
    stage = out / "qa"
    report = {}
    size = (frozen["width"], frozen["height"]) if frozen else (832, 1248)
    for key, source, filename, svg in variants:
        with Image.open(source, formats=["PNG"]) as im:
            if im.info or im.size != size:
                raise ValueError("Expected metadata-free PNGs of equal size")
            rgb = np.asarray(im.convert("RGB"))
        labels, colors = fidelity_partition.partition(rgb)
        level = fidelity_trace.trace(labels, colors)
        if (level["meta"]["crossings"] or level["meta"]["excludedRegionIds"]
                or len(level["regions"]) != labels.max()):
            raise ValueError("Incomplete or intersecting subdivision")
        folder = out / key
        _dump(folder / (name + ".json"), level)
        files = {}
        entry = qa._read(folder, name, key, files)
        drawing = files[Path(entry["svg"]).name]
        if key == "before" and frozen:
            baseline = source.parent / Path(frozen["svg"]).name
            if drawing != baseline.read_bytes() or entry["points"] != frozen["points"]:
                raise ValueError("Frozen SVG or tap targets changed")
        entry.update(svg="/qa/" + svg, redraw="/qa/" + filename)
        row[key] = entry
        (stage / svg).write_bytes(drawing)
        (stage / filename).write_bytes(source.read_bytes())
        report[key] = _score(row, key, rgb, level["svg"])
        print(name, key, entry["regions"], entry["colors"], entry["segments"],
              entry["peak"]["n"], entry["peak"]["missing12"], report[key], flush=True)
    return row, report


def compare(root, image, out, portraits=False):
    manifest = json.loads((root / "fidelity.json").read_bytes())
    cached = {s["id"]: s for s in manifest["samples"]}
    stage = out / "qa"
    stage.mkdir(parents=True, exist_ok=False)
    for key in ("before", "after"):
        (out / key).mkdir()
    if portraits:
        suite = "portraits"
        engine = "三张人像 · 通用提示词对比"
        gallery = Path(__file__).parent / "photo_bench/seedream_flash/outline_free"
        with ProcessPoolExecutor(max_workers=3) as pool:
            jobs = []
            for name, title, category, views in PORTRAITS:
                row = dict(id=name, title=title, category=category, views=views)
                old = root / "density_mint_flat.png" if name == "mint" else gallery / (name + ".png")
                variants = [
                    (key, src, f"portraits_{name}_{key}.png", f"portraits_{name}_{key}.svg")
                    for key, src in (("before", old), ("after", image / (name + ".png")))
                ]
                frozen = cached["mint"]["after"] if name == "mint" else None
                jobs.append(pool.submit(_pair, out, row, variants, frozen))
            results = [job.result() for job in jobs]
        samples = [row for row, _ in results]
        report = {row["id"]: metrics for row, metrics in results}
    else:
        suite = "style"
        engine = "国潮少女 · 重绘提示词对比"
        original = cached["guochao"]
        row = {key: original[key] for key in ("id", "title", "category", "views")}
        variants = (
            ("before", root / "density_guochao_flat.png", "density_guochao_flat.png",
             "fidelity_guochao_after.svg"),
            ("after", image, "style_guochao_flat.png", "style_guochao.svg"),
        )
        row, report = _pair(out, row, variants, original["after"])
        samples = [row]
    _dump(out / "report.json", report)
    _dump(stage / (suite + ".json"), dict(engine=engine, samples=samples))
    (stage / "photos.html").write_bytes(Path(__file__).with_name("demo").joinpath("photos.html").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portraits", action="store_true", help="--image is a folder of three cached redraws")
    for flag in ("--root", "--image", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    compare(**vars(parser.parse_args()))

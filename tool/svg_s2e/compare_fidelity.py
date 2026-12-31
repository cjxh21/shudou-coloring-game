"""Produce static fidelity assets offline from a frozen merge QA directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from . import export_density_cases as qa
from . import fidelity_partition, fidelity_trace, measure_fidelity


def _dump(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _score(row, variant, rgb, svg):
    h, w = rgb.shape[:2]
    # Evaluation bookmarks only. No positions or sample IDs enter segmentation.
    boxes = {"full": (0, 0, w, h)}
    for key, _, x, y, zoom in row["views"]:
        dx, dy = round(w / (2*zoom)), round(h / (2*zoom))
        boxes[key] = (max(0,x-dx), max(0,y-dy), min(w,x+dx), min(h,y+dy))
    metrics = measure_fidelity.measure_regions(rgb, svg, boxes)
    row[variant].update(metrics["full"])
    return metrics


def _one(args):
    root, out, sample = args
    cv2.setNumThreads(1)
    stage = out / "qa"
    name = sample["id"]
    row = {k: sample[k] for k in ("id", "title", "category", "views", "before", "redraw", "heat")}
    original = row["before"]["svg"]
    for key, filename in ((original, f"density_{name}_new.svg"),
                          (row["redraw"], f"density_{name}_flat.png"),
                          (row["heat"], f"density_{name}_heat.png")):
        if key != "/qa/" + filename:
            raise ValueError("Unexpected fixture name")
        (stage / filename).write_bytes((root / filename).read_bytes())
    with Image.open(stage / Path(row["redraw"]).name, formats=["PNG"]) as image:
        rgb = np.asarray(image.convert("RGB"))
    with Image.open(stage / Path(row["heat"]).name, formats=["PNG"]) as image:
        heat = np.asarray(image.convert("RGB"))
    base = (stage / Path(original).name).read_text(encoding="utf8")
    report = {"before": _score(row, "before", rgb, base)}
    start = perf_counter()
    labels, colors = fidelity_partition.partition(rgb)
    report["partitionSec"] = perf_counter() - start
    for mode in ("after", "detail"):
        start = perf_counter()
        if mode == "detail":
            labels, colors, report["guidance"] = fidelity_partition.simplify(rgb, labels, heat)
            report["mergeSec"] = perf_counter() - start
        start = perf_counter()
        level = fidelity_trace.trace(labels, colors)
        report[mode+"TraceSec"] = perf_counter() - start
        sub = out / mode
        _dump(sub / (name+".json"), level)
        files = {}
        entry = qa._read(sub, name, mode, files)
        filename = f"fidelity_{name}_{mode}.svg"
        (stage / filename).write_bytes(files[Path(entry["svg"]).name])
        entry["svg"] = "/qa/" + filename
        row[mode] = entry
        report[mode] = _score(row, mode, rgb, level["svg"])
        report[mode].update(excluded=len(level["meta"]["excludedRegionIds"]),
                            constrained=level["meta"]["constrained"],
                            crossings=level["meta"]["crossings"])
        print(name, mode, entry["regions"], entry["segments"],
              "recall %.2f precision %.2f mae %.2f excluded %d" % (
                  entry["edgeRecall"], entry["edgePrecision"], entry["rgbMae"],
                  report[mode]["excluded"]), flush=True)
    return row, report


def compare(root, out, jobs):
    samples = json.loads((root / "merge.json").read_bytes())["samples"]
    if [s["id"] for s in samples] != [s[0] for s in qa.CASES + qa.EXTRAS]:
        raise ValueError("Expected the seven cached samples")
    out.mkdir(parents=True, exist_ok=False)
    for folder in ("qa", "after", "detail"):
        (out / folder).mkdir()
    args = [(root, out, sample) for sample in samples]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(_one, args))
    rows = [row for row, _ in results]
    _dump(out / "report.json", {row["id"]: audit for row, audit in results})
    _dump(out / "qa/fidelity.json", dict(engine="无描边分区保真对比", samples=rows))
    page = Path(__file__).with_name("demo") / "photos.html"
    (out / "qa/photos.html").write_bytes(page.read_bytes())
    for method in ("before", "after", "detail"):
        print(method, {metric: round(np.mean([r[method][metric] for r in rows]), 3)
                       for metric in ("edgeRecall", "edgePrecision", "rgbMae", "regions", "segments")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Previous merge_trial/comparison/qa")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    compare(**vars(parser.parse_args()))

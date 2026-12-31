"""Build a three-stage local-color comparison from the four frozen redraws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from . import export_density_cases as qa, fidelity_partition, fidelity_trace
from . import flat_partition, relative_eyes, relative_partition
from .compare_fidelity import _dump, _score


def _one(root, out, sample):
    cv2.setNumThreads(1)
    stage = out / "qa"
    row = {k: sample[k] for k in ("id", "title", "category", "views")}
    name = row["id"]
    frozen = sample["after"]
    row.update(budget=64, redraw=frozen["redraw"])
    src = root / Path(row["redraw"]).name
    with Image.open(src, formats=["PNG"]) as image:
        if image.info or image.size != (832, 1248):
            raise ValueError("Expected a metadata-free frozen portrait")
        rgb = np.asarray(image.convert("RGB"))
    (stage / src.name).write_bytes(src.read_bytes())
    report = {}
    for key in ("before", "detail", "after"):
        start = perf_counter()
        if key == "before":
            labels, colors = fidelity_partition.partition(rgb)
        elif key == "detail":
            labels, colors = relative_partition.local(rgb, labels)
        else:
            labels, colors = relative_partition.palette(labels, colors, row["budget"])
            if any(np.array_equal(colors[a], colors[b]) for a, b, _ in flat_partition.coedges(labels)):
                raise ValueError("Shared side between equal swatches")
        partition_sec = perf_counter() - start
        start = perf_counter()
        level = fidelity_trace.trace(labels, colors)
        trace_sec = perf_counter() - start
        if (level["meta"]["crossings"] or level["meta"]["excludedRegionIds"] or
                level["autoRegions"] or len(level["regions"]) != labels.max()):
            raise ValueError(f"{name} {key}: incomplete or intersecting regions")
        if key == "after" and len(level["palette"]) > row["budget"]:
            raise ValueError("Color budget exceeded")
        _dump(out / key / (name + ".json"), level)
        files = {}
        entry = qa._read(out / key, name, key, files)
        drawing = files[Path(entry["svg"]).name]
        filename = f"relative_{name}_{key}.svg"
        if key == "before":
            filename = Path(frozen["svg"]).name
            if drawing != (root / filename).read_bytes() or entry["points"] != frozen["points"]:
                raise ValueError(f"{name}: original SVG or tap geometry changed")
        (stage / filename).write_bytes(drawing)
        entry["svg"] = "/qa/" + filename
        # Labels are measured before fitting, tap anchors and visible eye
        # coverage after fitting. The bookmarks never influence segmentation.
        entry["tiny"] = int(np.count_nonzero(np.bincount(labels.ravel())[1:] <= 16))
        entry["eyeCount"] = sum(any(x0 <= p["x"] < x1 and y0 <= p["y"] < y1
                                    for x0, y0, x1, y1 in relative_eyes.EYES[name])
                                for p in entry["points"])
        row[key] = entry
        metrics = _score(row, key, rgb, level["svg"])
        eye = relative_eyes.audit(name, rgb, level["svg"])
        metrics.update(eyePixels=eye, partitionSec=partition_sec, traceSec=trace_sec)
        report[key] = metrics
        print(name, key, entry["regions"], entry["colors"], entry["tiny"], entry["peak"]["n"],
              entry["eyeCount"], "eye dark/white", eye["darkKept"], eye["whiteKept"],
              "IoU %.1f %.1f edge %.1f" % (eye["darkIoU"], eye["whiteIoU"], entry["edgeRecall"]),
              flush=True)
    return row, report


def compare(root, out, jobs=3):
    samples = {s["id"]: s for suite in ("portraits", "style")
               for s in json.loads((root / f"{suite}.json").read_bytes())["samples"]}
    out.mkdir(parents=True, exist_ok=False)
    for key in ("qa", "before", "detail", "after"):
        (out / key).mkdir()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        cases = [pool.submit(_one, root, out, samples[k]) for k in ("mint", "p01", "p02", "guochao")]
        results = [case.result() for case in cases]
    _dump(out / "report.json", {row["id"]: m for row, m in results})
    _dump(out / "qa/relative.json", dict(engine="局部聚色与 64 色试涂", samples=[r for r, _ in results]))
    (out / "qa/photos.html").write_bytes(Path(__file__).with_name("demo").joinpath("photos.html").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    compare(**vars(parser.parse_args()))

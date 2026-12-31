"""Compare frozen single-photo, heat-guided and SVG-style redraws offline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from . import export_density_cases as qa, fidelity_partition, fidelity_trace
from . import flat_partition, heat_merge, relative_eyes, relative_partition
from .compare_fidelity import _dump, _score
from .compare_heat_merge import align_palette
from .probe_h3_importance import PROMPTS


def _eyes(entry, report):
    entry.update(eyeDark=report["darkIoU"], eyeWhite=report["whiteIoU"],
                 eyeMisses=[p["xy"] for eye in report["eyes"] for p in eye["points"]
                            if p["xy"] is not None and not p["kept"]])


def _read_png(path):
    with Image.open(path, formats=["PNG"]) as image:
        if image.info or image.size != (832, 1248):
            raise ValueError(f"Expected a metadata-free, aligned 832x1248 PNG: {path}")
        return np.asarray(image.convert("RGB"))


def _one(root, cache, out, sample, suite, prompts, long_cache, use_long):
    cv2.setNumThreads(1)
    stage = out / "qa"
    row = {k: sample[k] for k in ("id", "title", "category", "views", "budget")}
    name = row["id"]
    guided, direct = suite == "guided", suite == "direct"
    compare_redraw = guided or direct
    row.update(previous=sample["redraw"], redraw=f"/qa/{suite}_{name}_flat.png")
    if not direct:
        row["heat"] = f"/qa/limited_{name}_heat.png"
    # Freeze the linked comparison for offline browser tests. In the
    # guided suite both single-reference controls are reused byte for byte.
    inputs = [row["previous"]] + [sample[k]["svg"] for k in ("before", "detail", "after")]
    if compare_redraw:
        inputs.extend([sample["previous"], sample["heat"]])
    for url in inputs:
        asset = Path(url).name
        (stage / asset).write_bytes((root / asset).read_bytes())

    def redraw(folder, variant):
        source = folder / "redraw" / (name + "_flat.png")
        image = _read_png(source)
        if variant in prompts:
            meta = json.loads((folder / "redraw" / (name + ".meta")).read_bytes())
            if meta["promptHash"] != hashlib.sha256(prompts[variant].encode()).hexdigest():
                raise ValueError("Wrong redraw prompt")
            if direct and "heatSHA" in meta:
                raise ValueError("Expected a single-photo redraw")
            if guided:
                ref = (stage / Path(row["heat"]).name).read_bytes()
                if meta["heatSHA"] != hashlib.sha256(ref).hexdigest():
                    raise ValueError("Wrong heat reference")
        if not direct:
            (stage / Path(row["redraw"]).name).write_bytes(source.read_bytes())
        return image

    report = {}
    if direct:
        row.update(previous=sample["previous"], limited=sample["redraw"])
        long_rgb = redraw(long_cache, "direct")
        natural_rgb = redraw(cache, "natural")
    elif guided:
        row.update(before=sample["detail"], detail=sample["after"])
        rgb = redraw(cache, suite)
    else:
        row["before"] = sample["after"]
        rgb = redraw(cache, suite)
        heat_path = cache / "heat" / (name + ".png")
        heat = _read_png(heat_path)
        (stage / Path(row["heat"]).name).write_bytes(heat_path.read_bytes())
        old_rgb = _read_png(stage / Path(row["previous"]).name)
        old_svg = (stage / Path(row["before"]["svg"]).name).read_text(encoding="utf-8")
        eye = relative_eyes.audit(name, old_rgb, old_svg)
        _eyes(row["before"], eye)
        report["before"] = {"eyePixels": eye}
    versions = ("direct", "natural") if direct else (("after",) if guided else ("detail", "after"))
    for key in versions:
        variant = suite
        if direct:
            rgb, variant = (long_rgb if key == "direct" else natural_rgb), key
        start = perf_counter()
        if compare_redraw or key == "detail":
            labels, _ = fidelity_partition.partition(rgb)
            labels, colors = relative_partition.local(rgb, labels)
            labels, colors = relative_partition.palette(labels, colors, row["budget"])
        else:
            labels, colors, report["heat"] = heat_merge.merge(labels, colors, heat, protect_hot=True)
            # Recompute local pressure after near-color cleanup. Only thin
            # remaining dense microtexture, not the full image a second time.
            labels, colors, report["texture"] = heat_merge.merge(
                labels, colors, heat, protect_hot=True, texture_only=True)
        partition_sec = perf_counter() - start
        if any(np.array_equal(colors[a], colors[b]) for a, b, _ in flat_partition.coedges(labels)):
            raise ValueError("Shared side between equal swatches")
        start = perf_counter()
        level = fidelity_trace.trace(labels, colors)
        trace_sec = perf_counter() - start
        if (level["meta"]["crossings"] or level["meta"]["excludedRegionIds"] or
                level["autoRegions"] or len(level["regions"]) != labels.max() or
                len(level["palette"]) > row["budget"]):
            raise ValueError(f"{name} {key}: invalid palette, incomplete or intersecting regions")
        if key == "detail":
            reference = level
        elif not compare_redraw:
            align_palette(level, reference)
        _dump(out / key / (name + ".json"), level)
        files = {}
        entry = qa._read(out / key, name, key, files)
        filename = f"{suite}_{name}_{key}.svg"
        if not direct:
            (stage / filename).write_bytes(files[Path(entry["svg"]).name])
        entry["svg"] = "/qa/" + filename
        entry["tiny"] = int(np.count_nonzero(np.bincount(labels.ravel())[1:] <= 16))
        # Only measure eye coverage after fitting. No landmarks enter the segmentation.
        boxes = getattr(relative_eyes, variant.upper() + "_EYES")
        entry["eyeCount"] = sum(any(x0 <= p["x"] < x1 and y0 <= p["y"] < y1
                                    for x0, y0, x1, y1 in boxes[name])
                                for p in entry["points"])
        row[key] = entry
        metrics = _score(row, key, rgb, level["svg"])
        eye = relative_eyes.audit(name, rgb, level["svg"], **{variant: True})
        _eyes(entry, eye)
        metrics.update(eyePixels=eye, partitionSec=partition_sec, traceSec=trace_sec)
        report[key] = metrics
        print(name, key, entry["regions"], entry["colors"], entry["tiny"], entry["peak"]["n"],
              entry["eyeCount"], "dark/white", eye["darkKept"], eye["whiteKept"],
              "IoU %.1f %.1f edge %.1f" % (eye["darkIoU"], eye["whiteIoU"], entry["edgeRecall"]),
              flush=True)
    if direct:
        # Editorial selection is confined to staging, after measuring both
        # candidates. Neither the excluded redraw nor its SVG goes to 8788.
        select = "direct" if use_long else "natural"
        folder = long_cache if use_long else cache
        selected = row[select]
        for version in versions:
            report[version]["density"] = {k: row[version][k] for k in
                                           ("regions", "tiny", "peak", "segments", "eyeCount")}
            del row[version]
        row.update(before=sample["before"], detail=sample["detail"], after=selected,
                   promptVariant=select, note=(
                       "选用矢量长词。自然眼型试稿把睁眼画成了眯眼，未收入预览。" if use_long else
                       "选用自然眼型提示词，保留原有五官比例和视线，不要求眼白独立成块。"))
        row["before"]["eyePoints"] = relative_eyes._POINTS[name]
        row["detail"]["eyePoints"] = relative_eyes.LIMITED_POINTS[name]
        selected["eyePoints"] = (relative_eyes.DIRECT_POINTS if use_long else relative_eyes.NATURAL_POINTS)[name]
        selected["svg"] = f"/qa/direct_{name}_after.svg"
        (stage / Path(row["redraw"]).name).write_bytes((folder / "redraw" / (name + "_flat.png")).read_bytes())
        _level = json.loads((out / select / (name + ".json")).read_bytes())
        (stage / Path(selected["svg"]).name).write_bytes(_level["svg"].encode("utf-8"))
    if not compare_redraw and any(row["detail"][k] != row["after"][k]
                                  for k in ("eyeDark", "eyeWhite", "eyeMisses")):
        raise ValueError(f"{name}: heat simplification changed eye coverage")
    return row, report


def _prompt(stem):
    return Path(__file__).with_name(f"prompt_coloring_{stem}.txt").read_text(encoding="utf-8").strip()


def compare(root, cache, out, jobs=4, guided=False, direct=False, long_cache=None, use_long=()):
    if guided and direct:
        raise ValueError("Choose only one redraw set")
    if direct != (long_cache is not None):
        raise ValueError("Pass --direct and --long-cache together")
    source = "limited.json" if guided or direct else "relative.json"
    previous = (root / source).read_bytes()
    baseline = json.loads(previous)
    samples = {s["id"]: s for s in baseline["samples"]}
    if use_long and (not direct or not set(use_long) <= samples.keys()):
        raise ValueError("Invalid single-photo review selection")
    prompts = {}
    if direct:
        suite, title = "direct", "单图重绘 · 矢量画稿"
        prompts.update(direct=_prompt("long"), natural=_prompt("general"))
    elif guided:
        suite, title = "guided", "热图用于重绘还是分区"
        prompt = baseline["heatPrompt"]
        prompts["guided"] = "\n\n".join(map(_prompt, ("heat_reference", "general_v2")))
    else:
        suite, title = "limited", "限色提示词与热图"
        prompt = (cache / "heat/prompt.txt").read_text(encoding="utf-8")
    if not direct and prompt != PROMPTS["heat"]:
        raise ValueError("Heat prompt does not match the frozen experiment")
    out.mkdir(parents=True, exist_ok=False)
    for key in (("qa", "direct", "natural") if direct else ("qa", "detail", "after")):
        (out / key).mkdir()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        cases = [pool.submit(_one, root, cache, out, samples[k], suite, prompts, long_cache, k in use_long)
                 for k in ("mint", "p01", "p02", "guochao")]
        results = [case.result() for case in cases]
    _dump(out / "report.json", {row["id"]: m for row, m in results})
    manifest = dict(engine=title, samples=[r for r, _ in results])
    if direct:
        manifest["prompts"] = prompts
    else:
        manifest["heatPrompt"] = prompt
    if guided:
        manifest["guidePrompt"] = prompts["guided"]
    _dump(out / "qa" / f"{suite}.json", manifest)
    (out / "qa" / source).write_bytes(previous)
    (out / "qa/photos.html").write_bytes(Path(__file__).with_name("demo").joinpath("photos.html").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--long-cache", type=Path, help="Long prompt redraws for --direct")
    parser.add_argument("--use-long", action="append", default=[], help="Show this reviewed case with the long prompt")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--guided", action="store_true", help="Use the matched dual-reference redraw cache")
    group.add_argument("--direct", action="store_true", help="Use the single-photo SVG-style redraw cache")
    compare(**vars(parser.parse_args()))

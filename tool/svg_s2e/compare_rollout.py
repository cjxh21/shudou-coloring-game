"""Stage the deployed and proposed 48-color pipelines from public QA redraws.

Offline only. Each candidate must actually use the fidelity engine, never a
silent fallback. No originals, provider requests or personal saves are used.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2

from tool.color_event import build_samples, vectorizer
from . import export_density_cases as qa, fidelity_game
from .compare_fidelity import _dump, _score
from .compare_limited import _read_png


BUDGET = fidelity_game.BUDGET
CASES = ("mint", "p01", "p02", "guochao")


def _one(root, out, sample, old):
    cv2.setNumThreads(1)
    row = {k: sample[k] for k in ("id", "title", "category", "views", "promptVariant")}
    name = row["id"]
    row["budget"] = BUDGET
    row["note"] = ("建议版沿用长提示词稿，自然眼型稿把睁眼笑画成了眯眼。"
                   if row["promptVariant"] == "direct" else "建议版使用自然眼型提示词。")
    report = {}
    for key in ("before", "after"):
        stem = f"rollout_{name}_{key}"
        source = root / (old if key == "before" else f"direct_{name}_flat.png")
        rgb = _read_png(source)
        if key == "before":
            level = vectorizer.vectorize_flat(source)
            if name in build_samples.SAMPLES:
                # Use precisely the gallery's save-safe IDs for the two presets.
                level = build_samples._isolate_progress(level)
                preset = json.loads((build_samples.OUT / f"{name}.json").read_bytes())
                if any(level[k] != preset[k] for k in ("svg", "regions", "palette", "autoRegions")):
                    raise ValueError(f"Gallery baseline changed for {name}")
            elif level["svg"].encode() != (root / f"density_{name}_new.svg").read_bytes():
                raise ValueError(f"Frozen baseline changed for {name}")
        else:
            level = vectorizer.validate_level(fidelity_game.build_level(source))
        if level["meta"]["crossings"] or len(level["palette"]) > BUDGET:
            raise ValueError(f"Invalid level for {stem}")
        _dump(out / key / f"{name}.json", level)
        files = {}
        entry = qa._read(out / key, name, key, files)
        (out / "qa" / f"{stem}.svg").write_bytes(files[Path(entry["svg"]).name])
        (out / "qa" / f"{stem}.png").write_bytes(source.read_bytes())
        entry.update(svg=f"/qa/{stem}.svg", redraw=f"/qa/{stem}.png")
        row[key] = entry
        report[key] = _score(row, key, rgb, level["svg"])
        print(stem, "manual", entry["regions"], "auto", len(entry["autoIds"]),
              "peak", entry["peak"]["n"], "colors", entry["colors"],
              "recall %.2f" % entry["edgeRecall"], flush=True)
    return row, report


def compare(root, out, jobs=3):
    selected = json.loads((root / "direct.json").read_bytes())
    samples = {s["id"]: s for s in selected["samples"]}
    prompts = dict(selected["prompts"])
    prompts["public"] = Path(vectorizer.__file__).with_name(
        "prompt_seedream_flat.txt").read_text(encoding="utf-8-sig").strip()
    if set(samples) != set(CASES) or set(prompts) != {"natural", "direct", "public"}:
        raise ValueError("Expected the four approved single-photo redraws")
    out.mkdir(parents=True, exist_ok=False)
    for sub in ("before", "after", "qa"):
        (out / sub).mkdir()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = []
        for name in CASES:
            old = (f"portraits_{name}_before.png" if name in build_samples.SAMPLES
                   else f"density_{name}_flat.png")
            futures.append(pool.submit(_one, root, out, samples[name], old))
        results = [f.result() for f in futures]
    _dump(out / "report.json", {row["id"]: report for row, report in results})
    _dump(out / "qa/rollout.json", dict(engine="公网与建议版", prompts=prompts,
                                        samples=[row for row, _ in results]))
    page = Path(__file__).with_name("demo") / "photos.html"
    (out / "qa/photos.html").write_bytes(page.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).with_name("qa"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    compare(**vars(parser.parse_args()))

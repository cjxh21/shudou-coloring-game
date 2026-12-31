"""Stage the retriever comparisons and pen-free SVGs outside the preview service."""
from pathlib import Path
import json
import shutil
import xml.etree.ElementTree as ET

import prepare_dog_comparison
from export_photo_cases import ENGINE, ROOT, export
from photo_bench.dog_ink.probes import measure

BENCH = ROOT / "photo_bench"
WORK = ROOT / "outputs"
SITE = WORK / "dog_contours/site"


def export_fills(original: Path, target: Path):
    """Keep the exact paint paths and their order. Omit only the separate pen layer."""
    root = ET.fromstring(original.read_bytes())
    ink = root.find("./*[@id='ink']")
    if ink is None or root.findall(".//{*}use"):
        raise ValueError("Expected independent plane paths and a separate ink layer")
    root.remove(ink)
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.ElementTree(root).write(target, encoding="utf-8")


def prepare_trial(row, name):
    source = BENCH / name
    workspace = WORK / name
    folder, out = workspace / "input", workspace / "staged"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BENCH / "codex_10" / row["original"], folder / row["original"])
    shutil.copyfile(source / row["redraw"], folder / row["redraw"])
    (folder / "photos.json").write_text(json.dumps({"samples": [row]}), encoding="utf-8")
    export(folder, out)
    batch = json.loads((out / "photos.json").read_bytes())
    item = batch["samples"][0]
    for key in ("redraw", "svg"):
        original = out / Path(item[key]).name
        target = SITE / (name + original.suffix)
        shutil.copyfile(original, target)
        item[key] = "/qa/" + target.name
    item["key"] = name.removeprefix("dog_")
    item["probe"] = measure(source / row["redraw"])
    item["prompt"] = (source / "prompt.txt").read_text(encoding="utf-8").strip()
    fills = SITE / (name + "_fills.svg")
    export_fills(SITE / Path(item["svg"]).name, fills)
    item["fills"] = "/qa/" + fills.name
    return batch["engine"], item


def build():
    SITE.mkdir(parents=True, exist_ok=True)
    prepare_dog_comparison.build()
    previous = prepare_dog_comparison.WORK / "site"
    for name in ("dogs.json", "p04_pet.png", "p04_pet.svg", "p04_redraw.png", "p04.svg",
                 "p04_original.jpg", "photos.html", "dogs.html"):
        shutil.copyfile(previous / name, SITE / name)
    export_fills(SITE / "p04_pet.svg", SITE / "dog_pet_fills.svg")
    rows = json.loads((BENCH / "codex_10/photos.json").read_bytes())["samples"]
    row = next(r for r in rows if r["id"] == "p04")
    data = {"engine": ENGINE, "samples": [], "baseFills": "/qa/dog_pet_fills.svg",
            "baseProbe": measure(BENCH / "dog_prompt" / row["redraw"])}
    for name in ("dog_contours", "dog_spacing", "dog_detail", "dog_ink"):
        engine, item = prepare_trial(row, name)
        if engine != data["engine"]:
            raise ValueError("All samples must use the same engine")
        data["samples"].append(item)
    (SITE / "dog_lines.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Staged", SITE)


if __name__ == "__main__":
    build()

"""Prepare the choose-color QA set under outputs only. No service configuration."""
import argparse
import json
import shutil

from export_photo_cases import ROOT
from paint_level import DEFAULT_DISTANCE, prepare_redraw
from paint_flutter import to_flutter_picture


WORK = ROOT / "outputs/paint_levels"
SITE = WORK / "site"
PHOTOS = ROOT / "photo_bench/codex_10"


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def build(ten=False):
    SITE.mkdir(parents=True, exist_ok=True)
    catalog = []

    def add(key, name, prepared, limit=None, distance=DEFAULT_DISTANCE):
        level = prepared.level(max_colors=limit, merge_distance=distance, name=name)
        filename = key + ".json"
        write(SITE / filename, level)
        count = len(level["palette"])
        total = len(level["regions"])
        meta = level["meta"]
        print(key, meta["sourceColorCount"], "->", count, "colors", total, "blocks",
              len(meta["excludedRegionIds"]), "excluded", meta["colorError"])
        catalog.append(dict(name=f"{name} · {count} 色", url="/qa/"+filename))
        return level

    dogs = prepare_redraw(ROOT / "photo_bench/dog_ink/p04_redraw.png")
    exports = {"dogs_auto": add("dogs_auto", "双金毛 · 自动", dogs)}
    add("dogs_fine", "双金毛 · 精细", dogs, distance=5)
    for limit in (48, 36, 24):
        level = add(f"dogs_{limit}", "双金毛", dogs, limit)
        if limit == 24:
            exports["dogs_24"] = level
    add("dogs_source", "双金毛 · 聚类前", dogs, distance=0)
    if ten:
        for source in json.loads((PHOTOS / "photos.json").read_bytes())["samples"]:
            prepared = prepare_redraw(PHOTOS / source["redraw"])
            add("paint_"+source["id"], source["title"], prepared)
    write(SITE / "paint_levels.json", {"levels": catalog})
    shutil.copyfile(ROOT / "demo/paint.html", SITE / "paint.html")
    shutil.copyfile(ROOT / "demo/dogs.html", SITE / "dogs.html")
    for key, level in exports.items():
        write(WORK / f"{key}.flutter.json", to_flutter_picture(level))
    print("Staged", SITE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ten", action="store_true", help="Also run the 10 photo redraws")
    build(parser.parse_args().ten)

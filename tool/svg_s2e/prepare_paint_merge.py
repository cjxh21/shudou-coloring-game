"""Stage the retriever comparison from frozen inputs. No writes to the server."""
import argparse
import json
import shutil

import numpy as np
from PIL import Image

import prepare_dog_lines
from check_paint_merge import check
from export_photo_cases import ENGINE, ROOT, export, metrics
from paint_merge import Drawing, MODES, simplify


WORK = ROOT / "outputs/merge_trial"
SITE = WORK / "site"


def trial(source, redraw, dest, modes):
    with Image.open(redraw) as im:
        rgb = np.array(im.convert("RGB"))
    drawing = Drawing(source.read_bytes())
    reports = {}
    for mode in modes:
        target = dest / (source.stem + "_" + mode + ".svg")
        result = simplify(drawing, mode, rgb)
        target.write_text(result, encoding="utf-8")
        report = check(source, target)
        if not report["ok"]:
            raise ValueError((source, mode, report["errors"]))
        row = metrics(result)
        row["svg"] = "/qa/" + target.name
        print(source.stem, mode, "colors", row["colors"], "regions", row["regions"],
              "tiny", row["tiny"], "segments", row["segments"], "mean dE", report["color"]["visible_mean"])
        reports[mode] = report
        yield mode, row
    (WORK / (source.stem + "_checks.json")).write_text(json.dumps(reports, indent=2), encoding="utf-8")


def build(ten=False):
    prepare_dog_lines.build()
    inputs = prepare_dog_lines.SITE
    SITE.mkdir(parents=True, exist_ok=True)
    for item in inputs.iterdir():
        if item.is_file():
            shutil.copyfile(item, SITE / item.name)
    source = SITE / "dog_ink.svg"
    flat = SITE / "dog_ink_fills.svg"
    original = metrics(flat.read_text(encoding="utf-8"))
    original["svg"] = "/qa/" + flat.name
    summary = dict(engine=ENGINE, source="/qa/"+source.name, original=original)
    summary.update(trial(source, SITE / "dog_ink.png", SITE, MODES))
    (SITE / "dog_merge.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if ten:
        folder = WORK / "photos"
        export(ROOT / "photo_bench/codex_10", folder)
        manifest = json.loads((folder / "photos.json").read_bytes())
        for row in manifest["samples"]:
            stem = row["id"]
            dict(trial(folder / f"{stem}.svg", folder / f"{stem}_redraw.png", folder, ["balanced"]))
    print("Staged", SITE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ten", action="store_true", help="Also rerun all ten photos locally")
    build(parser.parse_args().ten)

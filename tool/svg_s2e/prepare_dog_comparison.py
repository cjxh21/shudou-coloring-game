"""Stage the double retriever prompt comparison using the published photo settings."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from export_photo_cases import ROOT, export
from photo_bench.dog_prompt.measure import summarize

BENCH = ROOT / "photo_bench"
PHOTO = BENCH / "codex_10"
TRIAL = BENCH / "dog_prompt"
WORK = ROOT / "outputs/dog_prompt_ab"


def build():
    # Re-use the exact published input photo and v1 PNG. Do not pass the prompt
    # or labels into the vectorizer. Replay v1 as a check on the frozen setup.
    src = json.loads((PHOTO / "photos.json").read_bytes())
    row = next(r for r in src["samples"] if r["id"] == "p04")
    results = []
    site = WORK / "site"
    site.mkdir(exist_ok=True, parents=True)
    for second, source in enumerate((PHOTO, TRIAL)):
        folder = WORK / ("input" if second else "previous_input")
        out = WORK / ("staged" if second else "previous")
        folder.mkdir(exist_ok=True, parents=True)
        for key, base in (("original", PHOTO), ("redraw", source)):
            shutil.copyfile(base / row[key], folder / row[key])
        (folder / "photos.json").write_text(json.dumps({"samples": [row]}), encoding="utf-8")
        export(folder, out)
        data = json.loads((out / "photos.json").read_bytes())
        sample = data["samples"][0]
        for key in ("original", "redraw", "svg"):
            local = out / Path(sample[key]).name
            name = local.name
            if second and key != "original":
                name = "p04_pet" + Path(name).suffix
                sample[key] = "/qa/" + name
            shutil.copyfile(local, site / name)
        sample["lineWidth"] = summarize(source / row["redraw"])
        print(source.name, sample["lineWidth"])
        results.append(sample)
    prompts = (BENCH / "README.md").read_text(encoding="utf-8").split("```text\n", 1)[1].split("```", 1)[0]
    pair = {"engine": data["engine"], "samples": results,
            "prompts": [prompts.strip(), (TRIAL / "prompt.txt").read_text(encoding="utf-8").strip()]}
    (site / "dogs.json").write_text(json.dumps(pair, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for page in ("dogs.html", "photos.html"):
        shutil.copyfile(ROOT / "demo" / page, site / page)
    print(f"Staged {site}. Keep p04.svg and the original photo pair unchanged when publishing.")


if __name__ == "__main__":
    build()

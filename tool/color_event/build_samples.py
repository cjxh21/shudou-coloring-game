"""Build the instant-play gallery offline, without submitting generation jobs."""
import argparse
import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

if __package__:
    from .vectorizer import validate_level, vectorize, vectorize_flat
    from .vibetoken_image import MODEL
else:
    from vectorizer import validate_level, vectorize, vectorize_flat
    from vibetoken_image import MODEL

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "tool/svg_s2e/photo_bench/codex_10"
OUT = ROOT / "build/color_event_samples"
SEEDREAM = INPUT.parent / "seedream_flash/gallery"
FLAT = SEEDREAM.parent / "outline_free"
SAMPLES = ("p03", "p06", "p04", "p05", "p08", "p09", "p01", "p02", "p07", "p10")


def _isolate_progress(level):
    """Keep the same gallery URL, but never apply the old slot's filled IDs.

    The existing client stores an array of numeric IDs per slot. Give new
    boards a content-specific range within the exact integer range of JS.
    Palette indices address positions, not IDs, and must remain unchanged.
    """
    start = (1 + int(level["id"].removeprefix("paint_")[:8], 16)) << 16
    tree = ET.fromstring(level["svg"])
    for node in tree.findall(".//*[@data-region-idx]"):
        old = int(node.get("data-region-idx"))
        if not 0 <= old < 65536:
            raise ValueError("Too many paint paths for a sample")
        node.set("data-region-idx", str(start+old))
    for region in level["regions"]:
        region["id"] += start
    level["autoRegions"] = [start+i for i in level["autoRegions"]]
    level["svg"] = ET.tostring(tree, encoding="unicode")
    return validate_level(level)


def build(target, *, legacy=False, outlined=False):
    for name in SAMPLES:
        photo = INPUT / f"{name}_original.jpg"
        codex = legacy or not (SEEDREAM / f"{name}.png").is_file()
        redraw = INPUT / f"{name}_redraw.png" if codex else SEEDREAM / f"{name}.png"
        if not (legacy or outlined):
            redraw = FLAT / f"{name}.png"
            codex = False
            level = _isolate_progress(vectorize_flat(redraw))
        else:
            level = vectorize(redraw)
        level.setdefault("meta", {})["redrawModel"] = "codex" if codex else MODEL
        for path, suffix, size in ((photo, "jpg", 960), (redraw, "webp", 1280 if name == "p03" else 640)):
            with Image.open(path) as img:
                img.thumbnail((size, size), Image.Resampling.LANCZOS)
                img.convert("RGB").save(target / f"{name}.{suffix}", quality=89)
        (target / f"{name}.json").write_text(json.dumps(level, separators=(",", ":")), encoding="utf8")
        print(
            f"{name} {level['meta'].get('engine')}: {len(level['regions'])} regions, {len(level['palette'])} colors, "
            f"{len(level['autoRegions'])} auto",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--legacy", action="store_true", help="Use the prior Codex redraws")
    mode.add_argument("--outlined", action="store_true", help="Use prior outlined Seedream/Codex artwork")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    # Never expose partial results if vectorization fails partway through.
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        build(Path(tmp), legacy=args.legacy, outlined=args.outlined)
        for item in Path(tmp).iterdir():
            item.replace(args.out / item.name)

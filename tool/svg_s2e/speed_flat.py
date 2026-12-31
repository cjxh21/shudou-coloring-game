"""Offline smoke test for the flat adapter, separate from official Roundtrip."""
import argparse
import io
import json
import os
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import cairosvg
import cv2
import numpy as np
from PIL import Image

if __package__:
    from . import speed_photos as speed
else:
    import speed_photos as speed

HERE = Path(__file__).resolve().parent
REAL = speed.GALLERY.parent / "outline_free/p04.png"


def stress(out, limit):
    # Render fresh test inputs. Only their PNG pixels are passed to the engine.
    sources = sorted((HERE / "roundtrip_bench/track_b/svg").glob("*.svg"),
                     key=lambda p: int(p.stem.split("_")[0][1:]))
    rows = []
    for source in sources[:limit]:
        root = ET.parse(source).getroot()
        for element in root.iter():
            if "stroke" in element.attrib:
                element.set("stroke", "none")
        raw = cairosvg.svg2png(bytestring=ET.tostring(root), background_color="white",
                               output_width=512, output_height=512)
        p = out / "input.png"
        p.write_bytes(raw)
        row = dict(scene=source.stem)
        try:
            start = perf_counter()
            level = speed.vectorizer.vectorize_flat(p)
            row.update(seconds=perf_counter()-start, regions=len(level["regions"]),
                       auto=len(level["autoRegions"]), colors=len(level["palette"]),
                       crossings=level["meta"]["crossings"], scale=level["meta"]["fitScale"])
            svg = cairosvg.svg2png(bytestring=level["svg"].encode())
            a, b = [np.array(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.int16)
                    for data in (raw, svg)]
            row["meanAbsChannelError"] = float(np.abs(a-b).mean())
        except Exception as exc:
            row["error"] = repr(exc)
            print(row, flush=True)
        rows.append(row)
        if len(rows) % 32 == 0:
            print("processed", len(rows), flush=True)
    (out / "stress.json").write_text(json.dumps(rows, indent=2))
    good = [r for r in rows if "error" not in r]
    print(f"{len(good)} / {len(rows)} contracts OK", flush=True)
    if good:
        print("mean time", np.mean([r["seconds"] for r in good]),
              "mean MAE", np.mean([r["meanAbsChannelError"] for r in good]),
              "worst", max(good, key=lambda r: r["meanAbsChannelError"]))
    if len(good) != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=speed.DEFAULT / "flat")
    parser.add_argument("--stress", type=int, help="Test N stroke-free derivatives instead")
    parser.add_argument("--gallery", action="store_true", help="Use the ten cached Seedream redraws")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    os.environ["COLOR_EVENT_VECTORIZER"] = "tool.svg_s2e.flat_game:build_level"
    if args.stress:
        stress(args.out, args.stress)
    elif args.gallery:
        files = sorted(REAL.parent.glob("p??.png"))
        assert len(files) == 10
        speed.serial(args.out, {"gallery": files})
        speed.concurrent(args.out, files, 1)
    else:
        one = args.out / "p04_1k.png"
        with Image.open(REAL) as original:
            original.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            original.convert("RGB").save(one)
        speed.serial(args.out, {"1k": [one]*3, "original": [REAL]*3})
        speed.concurrent(args.out, [one]*6, 2)

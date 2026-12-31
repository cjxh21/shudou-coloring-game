"""Recheck every scaled or fixed export against complete high-resolution reference pages.

Use only after vectorization. The separate results do not alter the benchmark
gates, the initial 2x assessment or which cases triggered a selective recheck.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cairosvg
import cv2

import paint_regions as paint
from run_roundtrip_bench import _local_asset


VARIANTS = ("png_512", "png_1024", "png_512_noisy")
FAILURES = ("missing", "split", "spill", "islands", "buried", "extra")


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _save(path, record):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def review(root, out, *, scale=8, include_fixed=False, cache=None):
    if not 1 <= scale <= 16:
        raise ValueError("Choose a positive integer scale up to 16")
    out.mkdir(parents=True, exist_ok=True)
    samples = {}
    for variant in VARIANTS:
        data = json.loads((root/variant/f"summary_{variant}.json").read_bytes())
        if data["variant"] != variant:
            raise ValueError(f"Wrong input variant in {variant}")
        rows = {row["stem"]: row for row in data["track_b"]}
        if (len(rows) != len(data["track_b"]) or not rows
                or (samples and rows.keys() != samples[VARIANTS[0]].keys())):
            raise ValueError(f"Inconsistent sample list for {variant}")
        samples[variant] = rows
    types = ("svg", "game_svg") if include_fixed else ("svg",)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    version = _hash(Path(paint.__file__).read_bytes()+cv2.__version__.encode()
                    +cairosvg.__version__.encode())
    result = {}
    totals = {}
    for stem in samples[VARIANTS[0]]:
        truth = _local_asset(samples[VARIANTS[0]][stem]["gt_svg"]).read_bytes()
        source_hash = _hash(truth)
        ref = None
        for variant in VARIANTS:
            if _hash(_local_asset(samples[variant][stem]["gt_svg"]).read_bytes()) != source_hash:
                raise ValueError(f"Source geometry differs between variants of {stem}")
            for export in types:
                current = (root/variant/export/(stem+".svg")).read_bytes()
                file_hash = _hash(current)
                key = _hash(f"{version}/{scale}/{source_hash}/{file_hash}".encode())
                item = cache/(key+".json") if cache else None
                if item and item.is_file():
                    measured = json.loads(item.read_bytes())
                else:
                    if ref is None:
                        ref = paint._reference_ids(truth, scale)
                    measured = paint.compare(ref, *paint.visible_ids(current, scale=scale), scale=scale)
                    if item:
                        _save(item, measured)
                name = f"{variant}/{export}"
                result.setdefault(name, {})[stem] = dict(
                    scale=scale, source_sha256=source_hash, svg_sha256=file_hash, **measured)
                totals.setdefault(name, Counter()).update(
                    {k: measured[k] for k in ("regions", "visible", "thin", *FAILURES)})
                flags = [f"{k}={measured[k]}" for k in FAILURES if measured[k]]
                if flags:
                    print(name, stem, *flags, flush=True)
    for name, values in totals.items():
        print(name, len(result[name]), dict(values))
    _save(out/f"paint_{scale}x.json", {"scale": scale, "totals": totals, "pages": result})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--scale", type=int, default=paint.REVIEW_SCALE)
    parser.add_argument("--include-fixed", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    review(args.root, args.out, scale=args.scale, include_fixed=args.include_fixed, cache=args.cache)

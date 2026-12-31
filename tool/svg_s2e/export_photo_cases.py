#!/usr/bin/env python3
"""Stage photo/redraw/SVG triples for /qa without touching the preview service.

Run with --input DIR (photos.json and local images) and --out STAGE.
--available skips missing redraws while images are being generated. Only the
redraw PNG enters the frozen vectorizer. Visibility is a post-export probe.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlsplit

import cairosvg
import cv2
import numpy as np
from PIL import Image

if __package__:
    from .roundtrip_diagnostics import geometry_cost
else:
    from roundtrip_diagnostics import geometry_cost

ROOT = Path(__file__).resolve().parent
FREEZE = ROOT / "outputs/research_02/publish192_74958cb"
REVISION = "74958cb67ac20ddaee6c232793d98241a83fd03a"
ENGINE = REVISION[:7]
# Pin the complete list of filenames and checksums, normalizing CRLF to LF.
MANIFEST_SHA256 = "3fbebd60dca4ed21a671c5fa189bd11a4f019d90074ad2b93c7ad40769a7f400"
# "h3" is the existing vectorizer profile, unrelated to the image generation model.
H3 = dict(stroke_mode="fixed", stroke_width=1.6, stroke_color="#111113",
          solid_radius_px=3.8, min_region_area=6, spur_len=4, profile="h3")
CANVAS_WIDTH = 390
SCALE = 4
TINY_AREA = 10


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot_from_git(folder: Path) -> Path:
    """Reproduce the original Windows snapshot in a temporary, clean checkout."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    engine = folder / "engine"
    engine.mkdir()
    lines = [REVISION]
    names = git("ls-tree", "--name-only", REVISION, "--", ".").decode().splitlines()
    for name in names:
        if not re.fullmatch(r"(planar_\w+|centerline_svg|h3_partition|loop_contact|rounded_box|roundtrip_svg_engine)\.py", name):
            continue
        data = git("show", f"{REVISION}:tool/svg_s2e/{name}").replace(b"\n", b"\r\n")
        (engine / name).write_bytes(data)
        lines.append(f"{_sha(data)}  {name}")
    (folder / "engine.sha256").write_bytes("\n".join(lines).encode("ascii"))
    return folder


def load_engine(freeze: Path = FREEZE):
    """Fail closed on an incomplete snapshot or a checkout module in sys.modules."""
    manifest = (freeze / "engine.sha256").read_text(encoding="ascii")
    if _sha(manifest.encode("ascii")) != MANIFEST_SHA256:
        raise ValueError("Wrong frozen engine.sha256")
    engine = freeze / "engine"
    entries = [line.split() for line in manifest.splitlines()[1:]]
    for digest, name in entries:
        if _sha((engine / name).read_bytes()) != digest:
            raise ValueError(f"Frozen engine checksum mismatch: {name}")
    sys.path.insert(0, str(engine))
    for _, name in entries:
        spec = importlib.util.find_spec(Path(name).stem)
        if spec is None or Path(spec.origin).resolve() != engine / name:
            raise ImportError(f"Expected frozen {name}. Run export_photo_cases.py separately.")
    from roundtrip_svg_engine import vectorize_track_b
    return vectorize_track_b


def metrics(svg: str) -> dict:
    """Count visible samples in painter order, reserving raster code 0 for ink/background."""
    root = ET.fromstring(svg)
    width, height = int(root.attrib["width"]), int(root.attrib["height"])
    colors = {}
    for el in root.iter():
        el.set("shape-rendering", "crispEdges")
        if "data-region-idx" in el.attrib:
            idx = int(el.attrib["data-region-idx"])
            if idx in colors or idx < 0:
                raise ValueError(f"Invalid region id {idx}")
            colors[idx] = el.attrib["fill"].lower()
            # Dense codes also cover zero-based and non-contiguous region ids.
            el.set("fill", f"#{len(colors):06x}")
        elif el.tag.split("}")[-1] == "rect":
            el.set("fill", "black")
        if el.get("stroke", "none") != "none":
            el.set("stroke", "black")
        if el.get("vector-effect") == "non-scaling-stroke":
            # CairoSVG scales user units. Convert the fixed CSS pen before 4x sampling.
            el.attrib.pop("vector-effect")
            el.set("stroke-width", str(H3["stroke_width"] * width / CANVAS_WIDTH))

    pixels = CANVAS_WIDTH * SCALE
    png = cairosvg.svg2png(bytestring=ET.tostring(root), output_width=pixels,
                           output_height=round(pixels * height / width), background_color="black")
    bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    codes = (bgr[:, :, 0].astype(np.int32) + 256 * bgr[:, :, 1].astype(np.int32)
             + 65536 * bgr[:, :, 2].astype(np.int32))
    counts = np.bincount(codes.ravel(), minlength=len(colors)+1)
    if len(counts) != len(colors)+1:
        raise ValueError("Unexpected raster region code")
    areas = dict(zip(colors, counts[1:]))
    tiny = sorted(i for i, area in areas.items() if area < TINY_AREA * SCALE**2)
    return dict(regions=len(colors), segments=geometry_cost(svg)[0],
                colors=len(set(colors.values())), tiny=len(tiny), width=width, height=height,
                tinyIds=tiny, invisibleIds=sorted(i for i, area in areas.items() if area == 0))


def _image_path(folder: Path, name: str, suffixes: tuple[str, ...]) -> Path:
    if not isinstance(name, str) or re.search(r"[/\\:]", name) or Path(name).suffix.lower() not in suffixes:
        raise ValueError(f"Expected a local image filename: {name!r}")
    path = folder / name
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Expected a regular file: {name!r}")
    return path


def _inputs(folder: Path, available: bool):
    samples = json.loads((folder / "photos.json").read_text(encoding="utf-8-sig"))["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("Expected non-empty samples in photos.json")
    seen = set()
    for sample in samples:
        row = {k: sample[k] for k in ("id", "title", "category", "source", "credit")}
        if not all(isinstance(v, str) and v.strip() for v in row.values()):
            raise ValueError("Expected non-empty photo metadata")
        stem = row["id"]
        if not re.fullmatch(r"p[0-9]{2}", stem) or stem in seen:
            raise ValueError(f"Expected unique pNN id: {stem}")
        seen.add(stem)
        url = urlsplit(row["source"])
        if url.scheme != "https" or not url.hostname or url.username is not None:
            raise ValueError(f"Expected public HTTPS source for {stem}")
        original = _image_path(folder, sample["original"], (".jpg", ".jpeg", ".png"))
        redraw = _image_path(folder, sample["redraw"], (".png",))
        if not original.is_file():
            raise FileNotFoundError(original)
        if not redraw.is_file():
            if available:
                print(f"{stem}: waiting for redraw", flush=True)
                continue
            raise FileNotFoundError(redraw)
        if original == redraw:
            raise ValueError(f"Expected separate original and redraw for {stem}")
        yield row, original, redraw


def export(folder: Path, out: Path, available: bool = False) -> None:
    folder, out = folder.resolve(), out.resolve()
    if folder == out:
        raise ValueError("Use a separate staging directory")
    inputs = list(_inputs(folder, available))
    config = (MANIFEST_SHA256 + json.dumps(H3, sort_keys=True)).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    cache_path = out.with_name(f".{out.name}.h3-cache.json")
    cache = json.loads(cache_path.read_bytes()) if cache_path.is_file() else {}
    result = {"engine": ENGINE, "samples": []}

    # Stage the entire batch before replacing any previously usable files.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        vectorize = load_engine(FREEZE if FREEZE.exists() else snapshot_from_git(Path(tmp)))
        stage = Path(tmp) / "files"
        stage.mkdir()
        for row, original, redraw in inputs:
            stem = row["id"]
            photo = stage / f"{stem}_original{original.suffix.lower()}"
            image = stage / f"{stem}_redraw.png"
            drawing = stage / f"{stem}.svg"
            shutil.copyfile(original, photo)
            shutil.copyfile(redraw, image)
            with Image.open(image, formats=["PNG"]) as png:
                png.verify()
            key = _sha(config + image.read_bytes())
            previous = out / drawing.name
            cached = previous.read_bytes() if previous.is_file() else None
            hit = cached is not None and cache.get(stem) == [key, _sha(cached)]
            if hit:
                svg = cached.decode("utf-8")
            else:
                svg, _ = vectorize(image, **H3)
            drawing.write_bytes(svg.encode("utf-8"))
            cache[stem] = [key, _sha(drawing.read_bytes())]
            row.update(original=f"/qa/{photo.name}", redraw=f"/qa/{image.name}",
                       svg=f"/qa/{drawing.name}", **metrics(svg))
            result["samples"].append(row)
            status = "cached" if hit else f"{ENGINE} profile={H3['profile']}"
            print(f"{stem}: {status} regions={row['regions']} "
                  f"segments={row['segments']} colors={row['colors']} "
                  f"tiny={row['tiny']} invisible={len(row['invisibleIds'])}", flush=True)

        out.mkdir(exist_ok=True)
        for path in stage.iterdir():
            path.replace(out / path.name)
        manifest = stage / "photos.json"
        manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest.replace(out / manifest.name)
        state = stage / "cache.json"
        state.write_text(json.dumps(cache), encoding="ascii")
        state.replace(cache_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--available", action="store_true", help="skip missing redraw PNGs")
    args = parser.parse_args()
    export(args.input, args.out, args.available)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the shared Track B engine on the four real H3 inputs.

Without flags, update the existing 8788 dashboard files. With --out-dir DIR,
read from the same original inputs and keep every artifact under DIR.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cairosvg
import cv2
import numpy as np
from PIL import Image

import roundtrip_svg_engine as rte
from roundtrip_bench import evaluate_roundtrip as ev

ROOT = Path(__file__).resolve().parent
OUT_ROOT = ROOT / "outputs"
QA_DIR = ROOT / "qa"

CASES: list[str] = [
    "portrait_blue_studio",
    "portrait_mint_garden",
    "pet_dog",
    "illustration_starry",
]

ZOOM_BOXES: dict[str, tuple[str, tuple[float, float, float, float]]] = {
    "portrait_blue_studio": ("face_eyes", (0.09, 0.27, 0.35, 0.61)),
    "portrait_mint_garden": ("face_eyes", (0.08, 0.25, 0.37, 0.62)),
    "pet_dog": ("face_eyes", (0.14, 0.42, 0.28, 0.72)),
    "illustration_starry": ("swirl_village", (0.12, 0.56, 0.22, 0.74)),
}

# Native-resolution review crops from qa/diag_face_crops.py. The wider QA
# portraits include a lot of white background around the much smaller eyes.
DETAIL_BOXES = {
    "portrait_blue_studio": {"eyes": (172, 206, 378, 452), "mouth": (220, 250, 390, 445)},
    "portrait_mint_garden": {"eyes": (122, 160, 372, 444), "mouth": (164, 194, 382, 434)},
}


def _save_jpg_under_kb(path: Path, rgb: np.ndarray, max_bytes: int = 38500, start_q: int = 82) -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cur = bgr
    for _ in range(5):
        for q in range(start_q, 28, -6):
            ok, buf = cv2.imencode(".jpg", cur, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok and len(buf) < max_bytes:
                buf.tofile(str(path))
                return int(len(buf)), q
        nh = max(120, int(round(cur.shape[0] * 0.84)))
        nw = max(120, int(round(cur.shape[1] * 0.84)))
        cur = cv2.resize(cur, (nw, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cur, [cv2.IMWRITE_JPEG_QUALITY, 30])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG: {path}")
    buf.tofile(str(path))
    return int(len(buf)), 30


def vectorize_h3_two_layer(
    image_path: Path,
    stroke_px: float = 1.6,
    ink_color: str = "#111113",
    solid_radius_px: float = 3.8,
    min_region_area: int = 6,
    spur_len: int = 4,
) -> tuple[str, dict[str, Any]]:
    return rte.vectorize_track_b(
        image_path,
        stroke_mode="fixed",
        stroke_width=stroke_px,
        stroke_color=ink_color,
        solid_radius_px=solid_radius_px,
        min_region_area=min_region_area,
        spur_len=spur_len,
        profile="h3",
    )


def _render(svg: str, path: Path, width: int, height: int) -> np.ndarray:
    png = cairosvg.svg2png(
        bytestring=svg.encode("utf-8"), output_width=width, output_height=height,
        background_color="white",
    )
    path.write_bytes(png)
    bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _crop(case_id: str, rgb: np.ndarray) -> np.ndarray:
    _, (y1, y2, x1, x2) = ZOOM_BOXES[case_id]
    h, w = rgb.shape[:2]
    return rgb[int(h * y1):int(h * y2), int(w * x1):int(w * x2)]


def _make_review_sheet(
    case_id: str, src: np.ndarray, filled: np.ndarray, wire: np.ndarray, path: Path,
) -> tuple[int, int]:
    """Use the same three columns in the full-frame and zoomed views."""
    images = (src, filled, wire)
    crops = [_crop(case_id, image) for image in images]
    w = round(240 * src.shape[1] / src.shape[0])

    def row(panels, height):
        strip = np.full((height, 3 * w + 6, 3), 240, np.uint8)
        for i, panel in enumerate(panels):
            ph, pw = panel.shape[:2]
            scale = min(w / pw, height / ph)
            dw, dh = round(pw * scale), round(ph * scale)
            x, y = i * (w + 3) + (w - dw) // 2, (height - dh) // 2
            method = cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST
            strip[y:y + dh, x:x + dw] = cv2.resize(panel, (dw, dh), interpolation=method)
        return strip

    def bar(label):
        strip = np.full((20, 3 * w + 6, 3), 24, np.uint8)
        cv2.putText(strip, label, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (245, 245, 245), 1, cv2.LINE_AA)
        return strip

    sheet = np.vstack((
        bar(f"{case_id} | H3 input | Shared SVG | Wireframe"),
        row(images, 240),
        bar(f"Zoom {ZOOM_BOXES[case_id][0]} | H3 input | Shared SVG | Wireframe"),
        row(crops, 180),
    ))
    return _save_jpg_under_kb(path, sheet)


def _ssim_gray(src: np.ndarray, pred: np.ndarray) -> float:
    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    a, b = (cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64)
            for image in (src, pred))
    ma, mb = blur(a), blur(b)
    va, vb = blur(a * a) - ma * ma, blur(b * b) - mb * mb
    cov = blur(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    score = ((2 * ma * mb + c1) * (2 * cov + c2)) / (
        (ma * ma + mb * mb + c1) * (va + vb + c2)
    )
    return round(float(score[5:-5, 5:-5].mean()), 5)


def _image_metrics(case_id: str, src: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    # Keep the original OpenCV uint8 Lab distance for comparisons to the R5
    # summary. It is not CIEDE2000. Compute that separately with the evaluator.
    def lab(image):
        return cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)

    diff = lab(pred) - lab(src)
    diff[..., 0] *= 100.0 / 255.0
    approx = float(np.linalg.norm(diff, axis=2).mean())

    # Bound peak memory on full-resolution portraits.
    h, w = src.shape[:2]
    de = np.empty((h, w), dtype=np.float64)
    for y in range(0, h, 128):
        rows = slice(y, y + 128)
        de[rows] = ev.ciede2000(ev.srgb_to_lab(src[rows]), ev.srgb_to_lab(pred[rows]))
    white_src, white_pred = (np.all(_crop(case_id, im) > 215, axis=2) for im in (src, pred))
    details = {}
    for name, (y1, y2, x1, x2) in DETAIL_BOXES.get(case_id, {}).items():
        box = np.s_[y1:y2, x1:x2]
        a, b = (np.all(im[box] > 215, axis=2) for im in (src, pred))
        details[name] = {
            "ciede2000_mean": round(float(de[box].mean()), 3),
            "white_px_h3": int(a.sum()),
            "white_px_svg": int(b.sum()),
            "white_px_retained": int((a & b).sum()),
            "white_px_added": int((~a & b).sum()),
        }
    return {
        "reference": "h3_outlined",
        "rendered_size": [w, h],
        "render_source": "cairosvg",
        "de_lab_vs_h3": round(approx, 3),
        "ciede2000_mean": round(float(de.mean()), 3),
        "ciede2000_p95": round(float(np.percentile(de, 95)), 3),
        "ssim": _ssim_gray(src, pred),
        "zoom": ZOOM_BOXES[case_id][0],
        "face_white_px_h3": int(white_src.sum()),
        "face_white_px_svg": int(white_pred.sum()),
        "zoom_white_px_retained": int((white_src & white_pred).sum()),
        "details": details,
    }


def _closed(element: ET.Element) -> bool:
    if ev.local_tag(element.tag) != "path":
        return ev.local_tag(element.tag) in ("rect", "ellipse", "circle", "polygon")
    commands = re.findall("[MmLlHhVvCcSsQqTtAaZz]", element.get("d", ""))
    # All subpaths, including holes, must explicitly close before the next M.
    return bool(commands) and commands[0].upper() == "M" and commands[-1].upper() == "Z" and all(
        i == 0 or commands[i - 1].upper() == "Z"
        for i, cmd in enumerate(commands) if cmd.upper() == "M"
    )


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def process_case(case_id: str, out_dir: Path | None = None) -> dict[str, Any]:
    start = time.perf_counter()
    src_path = OUT_ROOT / case_id / f"{case_id}_h3_outlined.png"
    with Image.open(src_path) as image:
        src = np.asarray(image.convert("RGB"))
    h, w = src.shape[:2]
    svg, stats = vectorize_h3_two_layer(src_path)
    root = ET.fromstring(svg)
    rasters = sum(ev.local_tag(el.tag) == "image" for el in root.iter())
    fills = root.find("./*[@id='fills']")
    ink = root.find("./*[@id='ink']")
    if fills is None or ink is None:
        raise ValueError(f"{case_id}: expected both fills and ink layers")

    dst = (out_dir or OUT_ROOT) / case_id
    dst.mkdir(parents=True, exist_ok=True)
    svg_path = dst / f"{case_id}.svg"
    svg_path.write_text(svg, encoding="utf-8", newline="\n")
    pred = _render(svg, dst / f"{case_id}_filled.png", w, h)

    # Match the dashboard's wireframe toggle by removing only the fills layer.
    # In particular, do not recolor dark hair fills as strokes.
    root.remove(fills)
    wire_svg = ET.tostring(root, encoding="unicode")
    wire_path = dst / f"{case_id}_wireframe.svg"
    wire_path.write_text(wire_svg, encoding="utf-8", newline="\n")
    wire = _render(wire_svg, dst / f"{case_id}_wireframe.png", w, h)

    qa_dir = out_dir / "qa" if out_dir else QA_DIR
    qa_jpg = qa_dir / f"rt3_compare_{case_id}.jpg"
    jpg_bytes, jpg_quality = _make_review_sheet(case_id, src, pred, wire, qa_jpg)
    image_metrics = _image_metrics(case_id, src, pred)
    # H3 can contain solid dark hair and shadows. Report both the raw Track B
    # heuristic and the isolated wireframe check, without changing either test.
    full_check = ev.check_single_stroke_ink(svg_path, track="B", size=512)
    ink_check = ev.check_single_stroke_ink(wire_path, track="A", size=512)
    fill_nodes = [el for el in fills.iter() if "data-region-idx" in el.attrib]
    ink_nodes = [el for el in ink.iter() if ev.local_tag(el.tag) in ev.GEOM_TAGS]
    closed = sum(_closed(el) for el in fill_nodes)
    fixed = bool(ink_nodes) and all(
        el.get("vector-effect") == "non-scaling-stroke" for el in ink_nodes
    )
    failures = list(ink_check["reasons"])
    if ink_check["color_fill_count"]:
        failures.append("Unexpected color fill in wireframe")
    if ink_check["stroked_ink_count"] != len(ink_nodes) or not fixed:
        failures.append("Expected one fixed-width stroke per ink element")
    if not fill_nodes or closed != len(fill_nodes):
        failures.append("Expected closed fill regions")
    if rasters:
        failures.append("Embedded raster in SVG")

    palette = sorted(set(stats["fill_hexes"]))
    regions = {
        "schema_version": "2.0-roundtrip",
        "id": case_id,
        "engine": "roundtrip_svg_engine.py",
        "profile": "h3",
        "stroke_mode": "fixed",
        "non_scaling_stroke": fixed,
        "canvas_width": w,
        "canvas_height": h,
        "block_count": len(fill_nodes),
        "ink_path_count": len(ink_nodes),
        "solid_dark_regions": stats["num_solid_dark_regions"],
        "palette_colors": len(palette),
        "palette": palette,
        "planar": stats["planar"],
    }
    regions_path = dst / f"{case_id}_regions.json"
    _write_json(regions_path, regions)

    svg_kb = round(svg_path.stat().st_size / 1024.0, 2)
    metrics = {
        "spec_version": "v1.1-planar",
        "engine": regions["engine"],
        "inputs": {"orig": str(src_path), "orig_size": [w, h]},
        "verdict_scope": "SVG structure and isolated wireframe",
        "verdict": "FAIL" if failures else "PASS",
        "failures": failures,
        "warnings": full_check["reasons"],
        "metrics": {
            "svg": {
                "svg_size_kb": svg_kb,
                "embedded_raster_count": rasters,
                "fillable_elements": len(fill_nodes),
                "closed_fillable_elements": closed,
                "closed_fillable_ratio": closed / max(1, len(fill_nodes)),
                "ink_elements": len(ink_nodes),
                "non_scaling_stroke": fixed,
                "is_single_stroke_ink": full_check["is_single_stroke_ink"],
                "ink_layer_is_single_stroke": ink_check["is_single_stroke_ink"],
                "stroked_ink_count": ink_check["stroked_ink_count"],
                "thin_dark_fill_components": full_check["thin_dark_fill_components"],
            },
            "region_json": {
                "json_size_kb": round(regions_path.stat().st_size / 1024, 2),
                "block_count": len(fill_nodes),
                "palette_colors": len(palette),
            },
            "image": image_metrics,
            "planar": stats["planar"],
        },
    }
    _write_json(dst / f"{case_id}_metrics.json", metrics)
    return {
        "id": case_id,
        "size": [w, h],
        "verdict": metrics["verdict"],
        "failures": failures,
        "n_fills": len(fill_nodes),
        "n_inks": len(ink_nodes),
        "solid_dark": stats["num_solid_dark_regions"],
        "palette_colors": len(palette),
        "svg_kb": svg_kb,
        "de_lab_vs_h3": image_metrics["de_lab_vs_h3"],
        "ciede2000_mean": image_metrics["ciede2000_mean"],
        "ssim": image_metrics["ssim"],
        "face_white_h3": image_metrics["face_white_px_h3"],
        "face_white_svg": image_metrics["face_white_px_svg"],
        "zoom_white_px_retained": image_metrics["zoom_white_px_retained"],
        "details": image_metrics["details"],
        "eval_is_single_stroke": full_check["is_single_stroke_ink"],
        "true_single_stroke": ink_check["is_single_stroke_ink"],
        "ink_layer_single_stroke": ink_check,
        "ink_info": full_check,
        "planar": stats["planar"],
        "qa_jpg": str(qa_jpg),
        "qa_jpg_bytes": jpg_bytes,
        "qa_jpg_q": jpg_quality,
        "elapsed_s": round(time.perf_counter() - start, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, help="Keep SVG, PNG, JSON and qa/ under DIR.")
    args = parser.parse_args()
    results = []
    for cid in CASES:
        print(f"[H3] Processing {cid} ...", flush=True)
        res = process_case(cid, args.out_dir)
        results.append(res)
        print(
            f"  {res['verdict']} fills={res['n_fills']} inks={res['n_inks']} "
            f"wire={res['true_single_stroke']} raw_B={res['eval_is_single_stroke']} "
            f"Lab_approx={res['de_lab_vs_h3']} CIEDE2000={res['ciede2000_mean']} "
            f"SSIM={res['ssim']} retained_white={res['zoom_white_px_retained']}/{res['face_white_h3']} "
            f"({res['elapsed_s']}s) {', '.join(res['failures'])}",
            flush=True,
        )
    summary_path = (args.out_dir or OUT_ROOT) / "roundtrip_h3_deploy_summary.json"
    _write_json(summary_path, results)
    print(f"[H3] Summary saved -> {summary_path}", flush=True)
    return int(any(row["failures"] for row in results))


if __name__ == "__main__":
    raise SystemExit(main())

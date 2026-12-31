#!/usr/bin/env python3
"""Extra Track B cases. Run `python curve_stress.py --variant all` from here.

Keep the original benchmark and its verdicts separate. In addition, compare
thin ink centerlines inside the frame, test colors at landmarks, and check
the number of enclosed regions. All distances use a 512 px reference canvas.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cairosvg
import cv2
import numpy as np

import roundtrip_svg_engine as engine
from planar_svg import clear_paint
from roundtrip_bench import build_dataset as dataset
from roundtrip_bench import evaluate_roundtrip as ev

DEFAULT_OUT = Path(__file__).resolve().parent / "outputs" / "curve_stress"
VARIANTS = ("png_512", "png_1024", "png_512_noisy")


@dataclass(frozen=True)
class Case:
    name: str
    probes: tuple[tuple[int, int], ...]

    def svg(self) -> str:
        filename = next(n for n in dataset.CURVES if n[4:] == self.name)
        return (dataset.BASE_DIR / "track_b" / "svg" / (filename + ".svg")).read_text(encoding="utf-8")


# Use the same SVG sources as the dashboard. Probe colors on both sides of
# each curve and exclude the surrounding frame from the distance measurement.
CASES = (
    Case("shared_s", ((304, 148), (326, 148), (188, 364), (210, 364))),
    Case("tilted_rings", ((256, 256), (281, 240), (274, 285))),
    Case("curved_tee", ((256, 237), (238, 253), (258, 269))),
    Case("shallow_bow", ((256, 244), (256, 252))),
    Case("open_wave", ((226, 256), (286, 256))),
)


def centerlines(svg: Path) -> tuple[np.ndarray, int]:
    """Normalize dark strokes to 1 device pixel at 2x. Preserve SVG transforms."""
    root = ET.parse(svg).getroot()
    # Keep the mask of a fill that carries its own outline. Dropping it
    # exposes invisible strokes and removes the pen we intend to measure.
    layered = clear_paint(root)
    width = ev.get_viewbox(root)[2] / 1024

    def visit(node, parent_paint):
        paint = ev.get_effective_paint(node, parent_paint)
        tag = ev.local_tag(node.tag)
        if tag not in ev.GEOM_TAGS:
            return sum(visit(child, paint) for child in node)
        node.attrib.pop("style", None)
        node.set("fill", "white" if layered and paint.get("fill") != "none" else "none")
        if not ev.is_dark_rgb(ev.parse_color(paint.get("stroke"))) or ev.parse_float(
            paint.get("stroke-width"), 1.0
        ) <= 0:
            node.set("stroke", "none")
            return 0
        node.set("stroke", "black")
        node.set("stroke-width", str(width))
        node.attrib.pop("vector-effect", None)
        if tag in ("circle", "ellipse"):
            return 1
        commands = ev.count_path_commands(node.get("d", ""))
        return sum(commands.get(c, 0) for c in "CSQTA")

    curves = visit(root, {})
    png = cairosvg.svg2png(
        bytestring=ET.tostring(root), output_width=1024, output_height=1024,
        background_color="white",
    )
    gray = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    return gray[128:896, 128:896] < 160, curves


def curve_metrics(gt: Path, pred: Path, case: Case) -> dict:
    gt_mask, _ = centerlines(gt)
    pred_mask, curves = centerlines(pred)

    def distances(src, dst):
        if not src.any() or not dst.any():
            return np.array([512.0])
        dt = cv2.distanceTransform((~dst).astype(np.uint8), cv2.DIST_L2, 5)
        return dt[src] / 2

    forward = distances(gt_mask, pred_mask)
    backward = distances(pred_mask, gt_mask)
    x, y = np.asarray(case.probes).T
    gt_lab = ev.srgb_to_lab(ev.render_svg_rgb(gt)[y, x])
    pred_lab = ev.srgb_to_lab(ev.render_svg_rgb(pred)[y, x])
    return {
        "ink_curve_commands": curves,
        "centerline_mean_px": round(float((forward.mean() + backward.mean()) / 2), 3),
        "centerline_p95_px": round(float(max(np.percentile(d, 95) for d in (forward, backward))), 3),
        "centerline_max_px": round(float(max(forward.max(), backward.max())), 3),
        "probe_delta_e": ev.ciede2000(gt_lab, pred_lab).round(3).tolist(),
    }


def run(variant: str, out_dir: Path) -> bool:
    out = out_dir / variant
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for index, case in enumerate(CASES):
        gt = out / f"{case.name}.gt.svg"
        png = out / f"{case.name}.png"
        pred = out / f"{case.name}.pred.svg"
        gt.write_text(case.svg(), encoding="utf-8")
        if variant == "png_512_noisy":
            dataset.render_noisy_variant(gt, png, jpeg_quality=85, sigma_noise=1.5, seed=900 + index)
        else:
            dataset.render_svg_png(gt, png, 1024 if variant == "png_1024" else 512)
        svg, _ = engine.vectorize_track_b(png)
        pred.write_text(svg, encoding="utf-8")
        report = ev.evaluate_pair(gt, pred, track="B", preview_path=out / f"{case.name}.jpg")
        loops = report["topology"]["closed_loops"]
        extra = curve_metrics(gt, pred, case)
        checks = {
            "has_curves": extra["ink_curve_commands"] > 0,
            "centerline_within_2px_p95": extra["centerline_p95_px"] <= 2,
            "probe_colors_within_8_de": max(extra["probe_delta_e"]) <= 8,
            "closed_loops_match": loops["diff"] == 0,
        }
        report.update(case=case.name, curve_metrics=extra, curve_checks=checks)
        results.append(report)
        rejected = [k for k, ok in checks.items() if not ok]
        print(
            f"[{variant}] {case.name:14} {report['verdict']:6} "
            f"curves={extra['ink_curve_commands']} p95={extra['centerline_p95_px']:.2f}px "
            f"IoU={report['lineart']['iou']:.3f} seg_ratio={report['parsimony']['seg_ratio']:.2f} "
            f"dE={report['track_b']['delta_e_mean']:.2f} loops={loops['pred']}/{loops['gt']} "
            f"curve_checks={','.join(rejected) or 'OK'}",
            flush=True,
        )

    passed = sum(r["verdict"] == "PASS" for r in results)
    both = sum(r["verdict"] == "PASS" and all(r["curve_checks"].values()) for r in results)
    summary = dict(variant=variant, benchmark_pass=passed, combined_pass=both, cases=results)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{variant}] Track B gates {passed}/{len(results)}, including curve checks {both}/{len(results)}")
    return both == len(results)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("all", *VARIANTS), default="all")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    variants = VARIANTS if args.variant == "all" else (args.variant,)
    # Always exercise every requested variant even if one fails.
    outcomes = [run(variant, args.out_dir.resolve()) for variant in variants]
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())

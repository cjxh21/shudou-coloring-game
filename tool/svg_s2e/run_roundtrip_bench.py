#!/usr/bin/env python3
"""Run roundtrip_svg_engine.py across all Track A & Track B samples and evaluate."""

from __future__ import annotations

import argparse
import json
import operator
import sys
import time
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
BENCH = HERE / "roundtrip_bench"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import roundtrip_svg_engine as eng
import evaluate_roundtrip as ev
import eye_quality
import paint_regions
import roundtrip_diagnostics


def _local_asset(raw: str) -> Path:
    # The corpus moved with the repository. Prefer its local copy even when
    # the old checkout still exists, and accept either slash convention.
    parts = PureWindowsPath(raw).parts
    if BENCH.name in parts:
        parts = parts[parts.index(BENCH.name) + 1:]
    return BENCH.joinpath(*parts)


def _diagnose(gt, generated, report):
    metrics = roundtrip_diagnostics.measure(gt, generated, report)
    if "track_b" in report:
        paint = paint_regions.measure(gt, generated)
        metrics["paint"] = paint
        for label, key in [("漏掉的可涂区", "missing"), ("被多切的原区", "split"),
                           ("一次涂到多个原区", "spill"), ("同编号不连通", "islands"),
                           ("被遮住的色块", "buried"), ("多出的色块", "extra")]:
            if paint[key]:
                metrics["issues"].append(f"{label} {paint[key]} 个")
    if gt.name == eye_quality.NAME:
        values = eye_quality.measure(generated)
        metrics["local_eye"] = {key: round(value, 4) for key, value in values.items()}
        for key, limit in eye_quality.LIMITS.items():
            if values[key] > limit:
                metrics["issues"].append(f"眼部局部复测 {key} = {values[key]:.2f}，上限 {limit}")
    report["diagnostics"] = metrics


def _save_json(path, data):
    temp = path.with_suffix(".json.tmp")
    # Counts derived from NumPy masks can be integer scalars. Keep them
    # exact JSON numbers and reject objects without an integer conversion.
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=operator.index),
                    encoding="utf-8")
    temp.replace(path)


def run_benchmark(variant: str = "png_512", supersample_a: int = 2,
                  out_dir: Path | None = None, tracks: str = "AB",
                  manifest_path: Path | None = None) -> Dict[str, Any]:
    tracks = tracks.upper().removeprefix("TRACK_")
    if manifest_path is not None and out_dir is None:
        raise ValueError("Use a separate output directory for staged benchmarks")
    manifest = json.loads((manifest_path or BENCH / "manifest.json").read_text(encoding="utf-8"))
    qa_dir = HERE / "qa" if out_dir is None else out_dir
    if out_dir is None:
        out_dir = HERE / "outputs" / "roundtrip_eval" / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_dir = out_dir / "svg"
    prev_dir = out_dir / "previews"
    svg_dir.mkdir(parents=True, exist_ok=True)
    prev_dir.mkdir(parents=True, exist_ok=True)

    results_a: List[Dict[str, Any]] = []
    results_b: List[Dict[str, Any]] = []
    t0 = time.time()

    if "A" in tracks:
        for item in manifest["track_a"]:
            for v in item["variants"]:
                stem = v["stem"]
                in_png = _local_asset(v[variant])
                gt_svg = _local_asset(v["gt_svg"])
                pred_svg = svg_dir / f"{stem}.svg"
                prev_jpg = prev_dir / f"{stem}.jpg"

                ts = time.time()
                svg_text, gen_stats = eng.vectorize_track_a(
                    in_png,
                    stroke_mode="scaled",
                    supersample=supersample_a,
                )
                pred_svg.write_text(svg_text, encoding="utf-8")
                dt = round(time.time() - ts, 3)

                rep = ev.evaluate_pair(gt_svg, pred_svg, track="A", size=512, preview_path=prev_jpg)
                _diagnose(gt_svg, pred_svg, rep)
                rep["stem"] = stem
                rep["sample_id"] = item["id"]
                rep["stroke_width_gt"] = v["stroke_width"]
                rep["used_sw"] = gen_stats["used_stroke_width"]
                rep["est_sw"] = gen_stats["estimated_stroke_width"]
                rep["elapsed_s"] = dt
                results_a.append(rep)

                lm = rep["lineart"]
                ch_ok = "OK" if lm["chamfer_bidir_px"] <= 1.5 else "HI_CH"
                print(
                    f"[A] {stem:<30} {rep['verdict']:<4} ink={'OK' if rep['stroke_check']['is_single_stroke_ink'] else 'NO':<2} "
                    f"IoU={lm['iou']:.4f} F1_2px={lm['tolerance_f1_2px']:.4f} Ch={lm['chamfer_bidir_px']:.3f}({ch_ok}) "
                    f"sw={gen_stats['used_stroke_width']:.2f}/{v['stroke_width']:.1f} loops={rep['topology']['closed_loops']['pred']}/{rep['topology']['closed_loops']['gt']} "
                    f"t={dt:.2f}s {' '.join(rep['fail_reasons'])}"
                )

    if "B" in tracks:
        for item in manifest["track_b"]:
            stem = item["id"]
            in_png = _local_asset(item[variant])
            gt_svg = _local_asset(item["gt_svg"])
            pred_svg = svg_dir / f"{stem}.svg"
            prev_jpg = prev_dir / f"{stem}.jpg"

            ts = time.time()
            # Archived engines do not expose a reusable graph. Run them
            # unchanged to retain like-for-like comparisons on new cases.
            drawing = eng.prepare_track_b(in_png) if hasattr(eng, "prepare_track_b") else None
            svg_text, gen_stats = (drawing.export() if drawing is not None
                                   else eng.vectorize_track_b(in_png, stroke_mode="scaled"))
            pred_svg.write_text(svg_text, encoding="utf-8")
            dt = round(time.time() - ts, 3)

            rep = ev.evaluate_pair(gt_svg, pred_svg, track="B", size=512, preview_path=prev_jpg)
            _diagnose(gt_svg, pred_svg, rep)
            rep["stem"] = stem
            rep["sample_id"] = stem
            rep["elapsed_s"] = dt
            rep["num_regions"] = gen_stats["num_regions"]
            rep["num_solid_dark"] = gen_stats["num_solid_dark_regions"]
            if "planar" in gen_stats:
                rep["planar"] = gen_stats["planar"]
                crossings = gen_stats["planar"].get("crossings")
                rep["diagnostics"]["crossings"] = crossings
                if crossings:
                    rep["diagnostics"]["issues"].append(f"共享边疑似交叉 {crossings} 处")
            # A second, independent export includes the explicit hole paths
            # required for hit testing. Never substitute the compact preview's
            # storage cost for the game's actual drawing commands.
            game, game_stats = (drawing.export(stroke_mode="fixed", stroke_width=1.6)
                                if drawing is not None else
                                eng.vectorize_track_b(in_png, stroke_mode="fixed", stroke_width=1.6))
            if (game_stats["num_regions"] != gen_stats["num_regions"]
                    or game_stats.get("fill_hexes") != gen_stats.get("fill_hexes")):
                raise ValueError(f"Game and scaled exports disagree on regions in {stem}")
            game_dir = out_dir / "game_svg"
            game_dir.mkdir(exist_ok=True)
            (game_dir / pred_svg.name).write_text(game, encoding="utf-8")
            # A fixed pen can uncover a thin passage or expose a stray
            # sliver. Check the actual independent paths with holes too.
            rep["diagnostics"]["game_paint"] = paint_regions.compare(
                paint_regions.reference_ids(gt_svg.read_bytes()),
                *paint_regions.visible_ids(game))
            stored, expanded = roundtrip_diagnostics.geometry_cost(svg_text)
            rep["diagnostics"]["cost"] = {
                "gt": roundtrip_diagnostics.geometry_cost(gt_svg.read_bytes())[0],
                "stored": stored, "expanded": expanded,
                "unique": gen_stats.get("planar", {}).get("shared_game_segments"),
                "fixed": roundtrip_diagnostics.geometry_cost(game)[1],
            }
            rep["diagnostics"]["series"] = item.get("series")
            results_b.append(rep)

            lm = rep["lineart"]
            tb = rep["track_b"]
            print(
                f"[B] {stem:<26} {rep['verdict']:<4} ink={'OK' if rep['stroke_check']['is_single_stroke_ink'] else 'NO':<2} "
                f"IoU={lm['iou']:.4f} Ch={lm['chamfer_bidir_px']:.3f} dE={tb['delta_e_mean']:.2f} "
                f"cov={tb['region_coverage_color_match']:.4f} Sm={tb['small_regions_retained']}/{tb['small_regions_total']}({tb['small_region_retention_rate']:.2f}) "
                f"reg={gen_stats['num_regions']} dark={gen_stats['num_solid_dark_regions']} t={dt:.2f}s {' '.join(rep['fail_reasons'])}"
            )

    sum_path = out_dir / f"summary_{variant}.json"
    existing = {}
    if sum_path.is_file():
        try:
            existing = json.loads(sum_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    if "A" not in tracks and isinstance(existing.get("track_a"), list):
        results_a = existing["track_a"]
    if "B" not in tracks and isinstance(existing.get("track_b"), list):
        results_b = existing["track_b"]

    summary = {
        "variant": variant,
        "elapsed_total_s": round(time.time() - t0, 2),
        "track_a_count": len(results_a),
        "track_a_pass": sum(1 for r in results_a if r["verdict"] == "PASS"),
        "track_a_ink_ok": sum(1 for r in results_a if r["stroke_check"]["is_single_stroke_ink"]),
        "track_a_chamfer_le_1p5": sum(1 for r in results_a if r["lineart"]["chamfer_bidir_px"] <= 1.5),
        "track_a_mean_iou": round(sum(r["lineart"]["iou"] for r in results_a) / max(1, len(results_a)), 4),
        "track_a_mean_chamfer": round(sum(r["lineart"]["chamfer_bidir_px"] for r in results_a) / max(1, len(results_a)), 4),
        "track_a_max_chamfer": round(max((r["lineart"]["chamfer_bidir_px"] for r in results_a), default=0.0), 4),
        "track_b_count": len(results_b),
        "track_b_pass": sum(1 for r in results_b if r["verdict"] == "PASS"),
        "track_b_ink_ok": sum(1 for r in results_b if r["stroke_check"]["is_single_stroke_ink"]),
        "track_b_mean_de": round(sum(r["track_b"]["delta_e_mean"] for r in results_b) / max(1, len(results_b)), 3),
        "track_b_mean_cov": round(sum(r["track_b"]["region_coverage_color_match"] for r in results_b) / max(1, len(results_b)), 4),
        "track_b_mean_small_ret": round(sum(r["track_b"]["small_region_retention_rate"] for r in results_b) / max(1, len(results_b)), 4),
        "track_a": results_a,
        "track_b": results_b,
    }
    _save_json(sum_path, summary)
    qa_dir.mkdir(parents=True, exist_ok=True)
    details = {r["stem"]: r["diagnostics"] for r in results_a + results_b if "diagnostics" in r}
    _save_json(qa_dir / f"roundtrip_metrics_{variant}.json", details)
    print("\n=== SUMMARY ===")
    print(f"Variant: {variant} | Time: {summary['elapsed_total_s']}s")
    if results_a:
        print(
            f"Track A: {summary['track_a_pass']}/{summary['track_a_count']} PASS | "
            f"ink_ok={summary['track_a_ink_ok']}/{summary['track_a_count']} | "
            f"Ch<=1.5px={summary['track_a_chamfer_le_1p5']}/{summary['track_a_count']} | "
            f"mean_IoU={summary['track_a_mean_iou']:.4f} | mean_Ch={summary['track_a_mean_chamfer']:.3f}px | max_Ch={summary['track_a_max_chamfer']:.3f}px"
        )
    if results_b:
        print(
            f"Track B: {summary['track_b_pass']}/{summary['track_b_count']} PASS | "
            f"ink_ok={summary['track_b_ink_ok']}/{summary['track_b_count']} | "
            f"mean_dE={summary['track_b_mean_de']:.3f} | mean_cov={summary['track_b_mean_cov']:.4f} | "
            f"mean_small_ret={summary['track_b_mean_small_ret']:.4f}"
        )
    print(f"Saved: {sum_path}")
    print(f"Local review: {sum(bool(r['issues']) for r in details.values())}/{len(details)} flagged")
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    variants = ("png_512", "png_1024", "png_512_noisy")
    p.add_argument("--variant", "--res", default="png_512", choices=(*variants, "all"))
    p.add_argument("--supersample-a", type=int, default=2)
    p.add_argument("--tracks", "--track", default="AB", type=str.upper,
                   choices=("A", "B", "AB", "BA", "TRACK_A", "TRACK_B"))
    p.add_argument("--out-dir", type=Path, help="Output directory (one subdirectory per variant with --variant all)")
    p.add_argument("--manifest", type=Path, help="Evaluate a staged dataset with --out-dir")
    p.add_argument("--fast-fit", action="store_true", help="Use accelerated curve fitting (same evaluator)")
    args = p.parse_args()
    if args.fast_fit:
        import fast_fit
        import fast_trace
        import planar_fit
        import planar_graph
        import planar_svg
        if not fast_fit.install(planar_fit, calibrated=True) or not fast_trace.install(planar_svg, planar_graph):
            p.error("Requested fast fitter is unavailable")
    tracks = args.tracks.removeprefix("TRACK_")
    failed = False
    for variant in variants if args.variant == "all" else (args.variant,):
        target = args.out_dir
        if target is not None and args.variant == "all":
            target = target / variant
        summary = run_benchmark(variant=variant, supersample_a=args.supersample_a,
                                tracks=tracks, out_dir=target, manifest_path=args.manifest)
        # A single-track rerun retains old results from the other track in
        # the dashboard. Only freshly evaluated samples affect this exit code.
        for track in tracks.lower():
            count = summary[f"track_{track}_count"]
            failed |= not count or summary[f"track_{track}_pass"] != count
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

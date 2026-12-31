"""Four paired experiments using the unmodified Track B evaluator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import mean

HERE = Path(__file__).resolve().parent
MODES = ("base", "g1", "clip", "both")


def run(mode, folder, manifest):
    import fast_fit
    import fast_trace
    import planar_fit
    if not fast_fit.install(planar_fit, calibrated=True):
        raise RuntimeError("Missing accelerated reference fitter")
    if mode in ("g1", "both"):
        import trial_g1
        trial_g1.install(planar_fit)
    if mode in ("clip", "both"):
        import trial_clip
        import planar_crossings
        trial_clip.install(planar_crossings)
    import planar_graph
    import planar_svg
    if not fast_trace.install(planar_svg, planar_graph):
        raise RuntimeError("Missing accelerated reference tracer")
    from run_roundtrip_bench import run_benchmark
    run_benchmark(tracks="B", out_dir=folder, manifest_path=manifest)


def score(rows):
    from roundtrip_report import Audit, summarize
    audit = Audit()
    items = [audit.page(r, "B", r["diagnostics"]) for r in rows]
    stats = summarize(items)
    stats["seconds"] = sum(r["elapsed_s"] for r in rows)
    stats["meanSeconds"] = mean(r["elapsed_s"] for r in rows)
    return stats


def bench(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((HERE/"roundtrip_bench/manifest.json").read_bytes())
    cases = manifest["track_b"][args.start:args.stop]
    env = dict(os.environ, OPENCV_FOR_THREADS_NUM="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    batches = []
    for i in range(0, len(cases), args.batch):
        path = out / f"part_{i}.json"
        part = dict(manifest, track_a=[], track_b=cases[i:i+args.batch])
        path.write_text(json.dumps(part, ensure_ascii=False), encoding="utf8")
        modes = list(MODES)
        shift = (i//args.batch) % len(modes)
        for mode in modes[shift:]+modes[:shift]:
            batches.append((mode, out/mode/str(i), path))

    def worker(job):
        mode, folder, path = job
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-B", "-u", "-X", "utf8", str(Path(__file__).resolve()),
               "--out", str(folder), "--mode", mode, "--manifest", str(path)]
        with (folder/"run.log").open("wb") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        rows = json.loads((folder/"summary_png_512.json").read_bytes())["track_b"]
        assert [r["stem"] for r in rows] == [c["id"] for c in json.loads(path.read_bytes())["track_b"]]
        print(mode, rows[0]["stem"], len(rows), round(sum(r["elapsed_s"] for r in rows), 3), flush=True)
        return mode, rows

    collected = {mode: [] for mode in MODES}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for mode, rows in pool.map(worker, batches):
            collected[mode].extend(rows)
    summary = {}
    for mode, rows in collected.items():
        stats = score(rows)
        stats["changes"] = [
            [a["stem"], a["verdict"], b["verdict"]]
            for a, b in zip(collected["base"], rows) if a["verdict"] != b["verdict"]]
        print(mode, {k: stats[k] for k in ("n", "verdicts", "stored", "fixed", "unique",
                                          "iou", "chamfer_bidir_px", "crossings", "seconds")})
        summary[mode] = stats
    (out/"results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=14)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.mode:
        run(args.mode, args.out, args.manifest)
    else:
        bench(args)

"""Run the existing png_512 benchmark in shards, then audit two runs."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from roundtrip_report import Audit, check, read, same_keys, summarize, truth_path


HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "roundtrip_bench" / "manifest.json"
VARIANT = "png_512"


def shard(manifest, index, workers):
    # Keep the three stroke widths of each Track A drawing together.
    return dict(manifest, track_a=manifest["track_a"][index::workers],
                track_b=manifest["track_b"][index::workers])


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")


def fingerprints(manifest):
    paths = {"roundtrip_bench/evaluate_roundtrip.py", "roundtrip_diagnostics.py",
             "paint_regions.py", "eye_quality.py"}
    entries = [v for item in manifest["track_a"] for v in item["variants"]]
    for entry in entries + manifest["track_b"]:
        for key in (VARIANT, "gt_svg"):
            paths.add("roundtrip_bench/" + truth_path(entry[key]))
    return {name: sha256((HERE / name).read_bytes()).hexdigest() for name in sorted(paths)}


def run(args):
    out = args.out_dir.resolve()
    manifest = read(MANIFEST)
    check(1 <= args.workers <= min(len(manifest[k]) for k in ("track_a", "track_b")),
          "Each worker must have at least one case in both tracks")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "inputs.json", fingerprints(manifest))
    for i in range(args.workers):
        write(out / f"manifest_{i}.json", shard(manifest, i, args.workers))
    env = dict(os.environ, OPENCV_FOR_THREADS_NUM="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run_one(track, index):
        path = out / track / str(index)
        path.mkdir(parents=True)
        cmd = [sys.executable, "-B", "-u", "-X", "utf8", str(HERE / "run_roundtrip_bench.py"),
               "--tracks", track, "--variant", VARIANT, "--manifest", str(out / f"manifest_{index}.json"),
               "--out-dir", str(path)]
        if args.fast_fit:
            cmd.append("--fast-fit")
        start = time.perf_counter()
        with (path / "run.log").open("wb") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        wall = time.perf_counter() - start
        report = path / f"summary_{VARIANT}.json"
        check(report.is_file(), f"Missing benchmark output, see {path / 'run.log'}")
        rows = read(report)["track_" + track.lower()]
        passed = sum(r["verdict"] == "PASS" for r in rows)
        print(f"{track}/{index} {passed}/{len(rows)} PASS in {wall:.2f}s, exit {proc.returncode}",
              flush=True)
        # The official CLI exits 1 when any verdict is FAIL or REJECT.
        check(rows and proc.returncode == int(passed != len(rows)), f"Unexpected exit at {path}")
        return {"cmd": cmd, "wall_s": wall, "returncode": proc.returncode}

    times = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for track in "BA":
            start = time.perf_counter()
            jobs = [pool.submit(run_one, track, i) for i in range(args.workers)]
            results = [job.result() for job in jobs]
            times[track] = {"jobs": results, "wall_s": time.perf_counter() - start}
            write(out / "times.json", times)


def load(root, audit, manifest):
    times = read(root / "times.json")
    workers = len(times["B"]["jobs"])
    check(workers > 0 and len(times["A"]["jobs"]) == workers, f"Invalid shard count {root}")
    modes = {"--fast-fit" in job["cmd"] for t in "AB" for job in times[t]["jobs"]}
    check(len(modes) == 1, f"Mixed fitters in {root}")
    summary, cases, stems = {}, {}, {}
    for track in "AB":
        key = "track_" + track.lower()
        items = []
        stems[track] = set()
        for i, job in enumerate(times[track]["jobs"]):
            part = read(root / f"manifest_{i}.json")
            check(part == shard(manifest, i, workers), f"Manifest mismatch {root}/{i}")
            path = root / track / str(i)
            data = read(path / f"summary_{VARIANT}.json")
            metrics = read(path / f"roundtrip_metrics_{VARIANT}.json")
            rows = data[key]
            expected = ([v["stem"] for item in part[key] for v in item["variants"]]
                        if track == "A" else [item["id"] for item in part[key]])
            check(data["variant"] == VARIANT and [r["stem"] for r in rows] == expected
                  and len(rows) == data[key + "_count"], f"Wrong cases or order at {path}")
            same_keys(metrics, expected, str(path))
            passed = sum(r["verdict"] == "PASS" for r in rows)
            check(passed == data[key + "_pass"] and job["returncode"] == int(passed != len(rows)),
                  f"Verdicts and exit disagree at {path}")
            for row in rows:
                stem = row["stem"]
                diag = row["diagnostics"]
                check(stem not in cases and diag == metrics[stem], f"Duplicate or bad record {stem}")
                stems[track].add(stem)
                item = audit.page(row, track, diag)
                if track == "B":
                    item["retention"] = row[key]["small_region_retention_rate"]
                item["elapsed_s"] = row["elapsed_s"]
                items.append(item)
                values = {k: v for k, v in row.items()
                          if k not in ("pred_svg", "gt_svg", "preview_path", "elapsed_s")}
                for export in (("svg", "game_svg") if track == "B" else ("svg",)):
                    values[export] = sha256((path / export / f"{stem}.svg").read_bytes()).hexdigest()
                cases[stem] = (item, values)
        stats = summarize(items)
        stats.update(elapsed_s=round(sum(r["elapsed_s"] for r in items), 3),
                     wall_s=times[track]["wall_s"])
        if track == "B":
            stats["small_region_retention_rate"] = fmean(r["retention"] for r in items)
        summary[track] = stats
    audit.manifest(MANIFEST, stems)
    return workers, modes.pop(), summary, cases


def compare(args):
    audit, manifest = Audit(), read(MANIFEST)
    check(read(args.before / "inputs.json") == read(args.after / "inputs.json") == fingerprints(manifest),
          "Inputs or evaluator changed")
    n, old_fast, old, left = load(args.before, audit, manifest)
    m, new_fast, new, right = load(args.after, audit, manifest)
    check(n == m, "Cannot compare different shard counts")
    check(not old_fast and new_fast, "Expected baseline first and --fast-fit second")
    details = {}
    for stem in sorted(left):
        before, x = left[stem]
        after, y = right[stem]
        changes = sorted(k for k in x.keys() | y.keys() if k not in x or k not in y or x[k] != y[k])
        details[stem] = dict(before=before, after=after, changed=changes)
    speed = {}
    for tracks in ("A", "B", "AB"):
        speed[tracks] = {k: sum(old[t][k] for t in tracks) / sum(new[t][k] for t in tracks)
                         for k in ("elapsed_s", "wall_s")}
    changed = [stem for stem in details if details[stem]["changed"]]
    write(args.out, dict(workers=n, before=old, after=new, speedup=speed,
                         changed=changed, cases=details))
    print(f"{len(details)} cases, {len(changed)} changed. See {args.out}")
    print(json.dumps(speed, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    bench = commands.add_parser("run")
    bench.add_argument("--workers", type=int, default=4)
    bench.add_argument("--out-dir", type=Path, required=True)
    bench.add_argument("--fast-fit", action="store_true")
    bench.set_defaults(command=run)
    report = commands.add_parser("compare")
    report.add_argument("before", type=Path)
    report.add_argument("after", type=Path)
    report.add_argument("--out", type=Path, required=True)
    report.set_defaults(command=compare)
    opts = cli.parse_args()
    opts.command(opts)

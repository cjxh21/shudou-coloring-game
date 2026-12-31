"""Offline before/after tests of the real Level v2 adapter, without cloud calls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tool.color_event import vectorizer

GALLERY = ROOT / "tool/svg_s2e/photo_bench/seedream_flash/gallery"
DEFAULT = ROOT / "build/svg_speedup"


def inputs(folder):
    folder.mkdir(exist_ok=True, parents=True)
    orig = sorted(GALLERY.glob("p??.png"))
    assert len(orig) == 6
    for path in orig:
        with Image.open(path) as image:
            target = folder / path.name
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            image.convert("RGB").save(target)
    return {"1k": [folder / p.name for p in orig], "original": orig}


def serial(out, groups):
    # Call the real --check code and time only the vectorize() call inside it.
    measurements = []
    for size, files in groups.items():
        target = out / size
        target.mkdir(exist_ok=True, parents=True)
        for path in files:
            dest = target / (path.stem + ".json")
            elapsed = []
            original = vectorizer.vectorize

            def timed(p):
                start = perf_counter()
                level = original(p)
                elapsed.append(perf_counter() - start)
                return level

            argv = ["vectorizer.py", "--check", str(path), "--out", str(dest)]
            with patch.object(sys, "argv", argv), patch.object(vectorizer, "vectorize", timed):
                vectorizer._cli()
            data = json.loads(dest.read_bytes())
            with Image.open(path) as im:
                shape = im.size
            tiny = sum(r["r"]*390/data["width"] < 1 for r in data["regions"])
            entry = dict(size=size, image=path.stem, input=shape, seconds=elapsed[0],
                         regions=len(data["regions"]), colors=len(data["palette"]), tiny=tiny,
                         svgBytes=len(data["svg"].encode()), sourceBytes=len(data["sourceSvg"].encode()))
            measurements.append(entry)
            print(entry, flush=True)
            (out / "serial.json").write_text(json.dumps(measurements, indent=2))
        seconds = [m["seconds"] for m in measurements if m["size"] == size]
        print(size, "mean/max", np.mean(seconds), max(seconds), flush=True)


def rss_peak():
    if sys.platform == "win32":
        # PROCESS_MEMORY_COUNTERS, two DWORDs followed by eight SIZE_Ts.
        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                        ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]
        obj = Counters()
        obj.size = ctypes.sizeof(obj)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),
                                                      ctypes.byref(obj), obj.size):
            raise ctypes.WinError()
        return obj.peak
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def worker(path):
    cv2.setNumThreads(1)
    start = perf_counter()
    try:
        level = vectorizer.vectorize(path)
        result = dict(regions=len(level["regions"]), colors=len(level["palette"]))
    except Exception as error:
        result = dict(error=str(error))
    return dict(pid=os.getpid(), image=path.stem, seconds=perf_counter()-start,
                peakBytes=rss_peak(), **result)


def concurrent(out, files, rounds):
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(worker, files * rounds))
        wall = perf_counter() - start
    peaks = {}
    for row in rows:
        pid = row["pid"]
        peaks[pid] = max(peaks.get(pid, 0), row["peakBytes"])
    times = [r["seconds"] for r in rows]
    report = dict(count=len(rows), workers=len(peaks), wall=wall, perMinute=60*len(rows)/wall,
                  p50=float(np.median(times)), p95=float(np.percentile(times, 95)),
                  peakWorkerMiB=max(peaks.values())/2**20, sumOfPeaksMiB=sum(peaks.values())/2**20,
                  errors=sum("error" in r for r in rows))
    print(report, flush=True)
    (out / "concurrent.json").write_text(json.dumps(dict(report=report, rows=rows), indent=2))
    assert len(peaks) == 6 and not report["errors"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=("all", "serial", "pool"), default="all")
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sources = inputs(DEFAULT / "1k")
    cv2.setNumThreads(1)
    if args.task != "pool":
        serial(args.out, sources)
    if args.task != "serial":
        concurrent(args.out, sources["1k"], args.rounds)

"""Optional native kernels for planar_fit. Run this file to precompile them."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import warnings

import cv2
import numpy as np


_SOURCE = Path(__file__).resolve().with_suffix(".cpp")
_CACHE = _SOURCE.parents[2] / "build" / "svg_speedup" / "fit"


def _build(source=_SOURCE):
    source = Path(source).resolve()
    flags = ["-std=c++17", "-O3", "-fno-math-errno", "-ffp-contract=off", "-shared"]
    flags += ["-static"] if os.name == "nt" else ["-fPIC"]
    target = (sys.platform, platform.machine(), ct.sizeof(ct.c_void_p), flags)
    key = hashlib.sha256(source.read_bytes() + repr(target).encode()).hexdigest()[:20]
    suffix = ".dll" if os.name == "nt" else ".so"
    prefix = source.stem.removeprefix("fast_")
    binary = _CACHE / f"{prefix}_{key}{suffix}"
    if binary.is_file():
        return binary
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if not compiler and os.name == "nt" and "CXX" not in os.environ:
        compiler = shutil.which(r"D:\mingw64\bin\g++.exe")
    if not compiler:
        raise FileNotFoundError("Set CXX to a C++17 compiler, e.g. g++")
    _CACHE.mkdir(exist_ok=True, parents=True)
    # Compilers never write to a live DLL. A competing process can only see
    # a complete binary, even when starting six workers with an empty cache.
    with tempfile.TemporaryDirectory(dir=_CACHE) as temp:
        result = Path(temp) / binary.name
        env = os.environ.copy()
        # The MinGW driver starts helper processes which need its sibling DLLs.
        env["PATH"] = str(Path(compiler).parent) + os.pathsep + env.get("PATH", "")
        job = subprocess.run([compiler, *flags, str(source), "-o", str(result)],
                             cwd=temp, env=env, capture_output=True, timeout=90,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if job.returncode:
            detail = job.stderr.decode(errors="replace")[-1200:]
            raise OSError(f"{compiler} exited {job.returncode}: {detail}")
        try:
            result.rename(binary)
        except FileExistsError:
            pass
    return binary


@lru_cache(maxsize=1)
def _library():
    lib = ct.CDLL(str(_build()))
    ptr, integer, real = ct.c_void_p, ct.c_int, ct.c_double
    lib.fit_cubic.argtypes = [ptr, integer, real, ptr, ptr, ptr, ptr]
    lib.is_straight.argtypes = [ptr, integer, real]
    lib.corner_peaks.argtypes = [ptr, integer, integer, integer, real, ptr]
    return lib


def _ptr(a):
    return a.__array_interface__["data"][0]


def _points(a):
    if a.ndim != 2 or a.shape[1] != 2 or not 0 < len(a) <= 2**30:
        raise ValueError("Expected nonempty planar points")
    return np.ascontiguousarray(a, dtype=np.float64)


def install(fit_module, *, calibrated=False):
    """Install on one engine. Existing fit_edge imports stay valid.

    Pixel calibration can amplify sub-ULP changes in the input controls.
    Use the reference SVD for that pipeline, including paired-curve fits.
    """
    try:
        lib = _library()
    except (OSError, subprocess.SubprocessError, AttributeError) as exc:
        warnings.warn(f"Native planar fit unavailable, using NumPy: {exc}", RuntimeWarning)
        return False
    if getattr(fit_module, "_fast_fit_calibrated", None) == calibrated:
        return True
    if not hasattr(fit_module, "_fast_fit_originals"):
        fit_module._fast_fit_originals = fit_module._bezier, fit_module._corners
    old_bezier, old_corners = fit_module._fast_fit_originals
    segment = fit_module.Segment

    def smooth(p, sigma, closed=False):
        if len(p) <= 3:
            return p.copy()
        pad = math.ceil(3*sigma)
        border = cv2.BORDER_WRAP if closed else cv2.BORDER_REPLICATE
        ext = cv2.copyMakeBorder(p, pad, pad, 0, 0, border)
        return cv2.GaussianBlur(ext, (1, 2*pad+1), sigma)[pad:-pad]

    def corners(p, closed, scale, threshold):
        n = len(p)
        k = min(round(7*scale), (n-1)//3)
        if k < 3:
            return []
        p = _points(p)
        ids = np.empty(n, dtype=np.int32)
        count = lib.corner_peaks(_ptr(p), n, k, int(closed), threshold, _ptr(ids))
        if count < 0:
            return old_corners(p, closed, scale, threshold)
        return ids[:count].tolist()

    def bezier(p, tol, left=None, right=None):
        p = _points(p)
        if left is not None:
            left = np.ascontiguousarray(left, dtype=float).reshape(2)
        if right is not None:
            right = np.ascontiguousarray(right, dtype=float).reshape(2)
        controls, errors = np.empty((2, 2)), np.empty(len(p))
        status = lib.fit_cubic(_ptr(p), len(p), tol,
                               None if left is None else _ptr(left),
                               None if right is None else _ptr(right),
                               _ptr(controls), _ptr(errors))
        if status < 0:
            return old_bezier(p, tol, left, right)
        if not status:
            return None, None
        return segment(p[0], p[-1], (controls[0], controls[1])), errors

    def span(p, tol, straight, left=None, right=None, depth=0):
        p = _points(p)
        if len(p) < 5 or depth >= 14 or lib.is_straight(_ptr(p), len(p), straight):
            return [segment(p[0], p[-1])]
        curve, err = fit_module._bezier(p, tol, left, right)
        if curve is not None and err.max() <= tol:
            return [curve]
        cut = len(p)//2
        if err is not None:
            margin = max(2, len(p)//5)
            cut = margin + int(np.argmax(err[margin:-margin]))
        k = min(cut, len(p)-1-cut, 4)
        tangent = p[cut+k] - p[cut-k]
        pieces = (span(p[:cut+1], tol, straight, left, -tangent, depth+1)
                  + span(p[cut:], tol, straight, tangent, right, depth+1))
        if depth == 0 and len(pieces) > 2 and left is None and right is None:
            for fraction in (.5, .4, .6, .3, .7, .25, .75):
                pair = fit_module._paired_span(p, tol, round(fraction*(len(p)-1)))
                if pair:
                    return pair
        return pieces

    fit_module.smooth, fit_module._corners = smooth, corners
    fit_module._bezier = old_bezier if calibrated else bezier
    fit_module._span = span
    fit_module._fast_fit_calibrated = calibrated
    return True


if __name__ == "__main__":
    print(_library()._name)

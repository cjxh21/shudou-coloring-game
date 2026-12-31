"""Optional acceleration for flat colors. Keep the pinned engine untouched."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import warnings

import numpy as np

from . import fast_game


@lru_cache(maxsize=1)
def kernel():
    try:
        from .fast_fit import _build
        lib = ct.CDLL(str(_build(Path(__file__).with_name("flat_kernel.cpp"))))
    except (ImportError, OSError, subprocess.SubprocessError) as exc:
        warnings.warn(f"Using NumPy color propagation: {exc}", RuntimeWarning)
        return None
    i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    i64 = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.grow.argtypes = [i32, ct.c_int, ct.c_int, i32, f32, ct.c_int]
    lib.hits.argtypes = [ct.c_int, i64, i64, f64, f64, ct.c_int, f64]
    return lib


@lru_cache(maxsize=1024)
def _basis(n, cubic):
    """The same fine samples are used by many short curves, on every pass."""
    if cubic:
        t = .5 - .5 * np.cos(np.linspace(0., np.pi, n+1))
        eps = min(1e-5, .25*t[1])
        t = np.concatenate(([0., eps], t[1:-1], [1.-eps, 1.]))
        u = 1.-t
        return t, np.column_stack([u**3, 3*u*u*t, 3*u*t*t, t**3])
    t = np.linspace(0., 1., n+1)
    return t, np.column_stack([1.-t, np.zeros_like(t), np.zeros_like(t), t])


def _sweep(module, lib):
    class Sweep(module.CrossingCheck):
        def __init__(self, graph, scale, *, fine=False):
            segments = [(i, j, s) for i, e in enumerate(graph.edges, 1)
                        if e.left and e.right for j, s in enumerate(e.segments)]
            if not fine or not segments or any(s.arc for _, _, s in segments):
                super().__init__(graph, scale, fine=fine)
                return
            self.segments, self.fine = segments, True
            self.epsilon = .0001 * scale
            self.controls, self.knots, basis = [], [], []
            for _, _, s in segments:
                a, b = s.start, s.end
                if s.controls:
                    c, d = s.controls
                    length = module.norm(c-a) + module.norm(d-c) + module.norm(b-d)
                    n = min(768, max(10, int(np.ceil(length/scale*3.))))
                else:
                    c, d = a, b
                    n = min(512, max(1, int(np.ceil(module.norm(a-b)/(5.*scale)))))
                t, weights = _basis(n, bool(s.controls))
                self.controls.append((a, c, d, b))
                self.knots.append(t)
                basis.append(weights)
            self.weights = np.concatenate(basis)
            lengths = np.array([len(t) for t in self.knots])
            ids = np.arange(len(segments))
            self.which = np.repeat(ids, lengths)
            self.ids = np.repeat(ids, lengths-1)
            self.indices = np.arange(len(self.ids)) + self.ids
            self.points = np.empty((len(self.weights), 2))
            self.moving = slice(None)

        def pairs(self, *, with_parameters=False):
            if not self.fine or not self.segments or with_parameters:
                return super().pairs(with_parameters=with_parameters)
            if self.controls:
                controls = np.array(self.controls)[self.which]
                self.points[self.moving] = np.einsum("ni,nij->nj", self.weights, controls)
            a, b = self.points[self.indices], self.points[self.indices + 1]
            order = np.minimum(a[:, 0], b[:, 0]).argsort().astype(np.int64, copy=False)
            ids = self.ids.astype(np.int64, copy=False)
            hits = np.empty((max(32, 8 * len(self.segments)), 4))
            count = lib.hits(len(ids), order, ids, a, b, len(hits), hits)
            if count < 0:
                return super().pairs()
            # Endpoint rejection and refinement use the pinned engine's geometry.
            # Preserve sweep order: the repair pass resolves multiple hits in order.
            found = {}
            # Almost all hits are junctions. Reject exact common endpoints
            # in bulk, leaving near tangencies to the scalar Newton check.
            hits = hits[:count]
            if count:
                x, y = hits[:, :2].astype(np.intp).T
                point = a[x] + hits[:, 2:3] * (b[x] - a[x])
                ends = np.array([(s.start, s.end) for _, _, s in self.segments])
                def at_end(chords):
                    return (point[:, None] == ends[ids[chords]]).all(axis=2).any(axis=1)
                hits = hits[~(at_end(x) & at_end(y))]
            for x, y, t, u in hits:
                x, y = int(x), int(y)
                m, n = ids[x], ids[y]
                k, j, first = self.segments[m]
                l, h, second = self.segments[n]
                p = a[x] + t * (b[x] - a[x])
                def near_ends(p, epsilon):
                    return all(min(module.norm(p-s.start), module.norm(p-s.end)) < epsilon
                               for s in (first, second))
                if near_ends(p, 1e-8):
                    continue
                p, _, _ = module._refine(first, second, p, self._parameter(x, t), self._parameter(y, u))
                if not near_ends(p, self.epsilon):
                    found[min(m, n), max(m, n)] = (k, j, l, h, p)
            return list(found.values())
    return Sweep


@lru_cache(maxsize=1)
def engine():
    """Return fitting and validation functions without changing the outline engine."""
    planar, _, native = fast_game._engine()
    check = fast_game._private_module(Path(planar.__file__).parent, "planar_crossings")
    lib = kernel()
    if lib is not None:
        check.CrossingCheck = _sweep(check, lib)
    return planar, check.untangle, native and lib is not None

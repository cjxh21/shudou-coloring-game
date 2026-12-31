"""Offline joint G1 fit experiment. Install after fast_fit, before importing callers."""
from __future__ import annotations

from types import FunctionType

import numpy as np


def _norm(v):
    return np.hypot(v[..., 0], v[..., 1])


def _unit(v):
    return v / np.maximum(_norm(v)[..., None], 1e-10)


def _joint(p, cuts, length, tol, segment):
    """Damped normal-distance Gauss-Newton on a whole corner-free chain.

    One angle per knot and two positive handle lengths per cubic make a
    tangent common by construction. Interior knots move in both coordinates.
    A knot's sample is included in each adjacent piece to constrain drift.
    """
    count = len(cuts)-1
    spans = np.diff(length[cuts])
    if min(spans) < tol*2 or min(np.diff(cuts)) < 3:
        return None
    k = min(4, min(np.diff(cuts))//2)
    directions = p[np.minimum(cuts+k, len(p)-1)] - p[np.maximum(cuts-k, 0)]
    angles = np.arctan2(directions[:, 1], directions[:, 0])
    anchors = p[cuts].copy()
    handles = np.repeat(spans/3, 2)
    # Stack the observations for all cubics. Duplicate each internal knot.
    i = np.repeat(np.arange(count), np.diff(cuts)+1)
    r = np.arange(len(i))
    samples = r-i
    t = (length[samples]-length[cuts[i]]) / spans[i]
    fixed = (samples == cuts[i]) | (samples == cuts[i+1])
    original = t.copy()
    valid = np.diff(i) == 0
    distances = np.diff(length[samples])
    damping = .001
    best_cost, best = np.inf, None
    previous = None
    # 5m-1 unknowns: (m+1) angles, 2m lengths and 2(m-1) coordinates.
    # Extra 4 coordinate columns for the fixed endpoints are discarded.
    jac = np.zeros((len(i), 5*count+3))
    degrees = slice(2, -2)
    for _ in range(30):  # Divergence guard; convergence normally stops first.
        tangents = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        u = 1-t
        w, v = 3*u*u*t, 3*u*t*t
        a, b = anchors[i], anchors[i+1]
        l = handles[2*i, None]*tangents[i]
        h = -handles[2*i+1, None]*tangents[i+1]
        x, y = u**3+w, t**3+v
        q = x[:, None]*a+y[:, None]*b+w[:, None]*l+v[:, None]*h
        velocity = 3*((u*u)[:, None]*l + (2*t*u)[:, None]*(b+h-a-l) - (t*t)[:, None]*h)
        residual = p[samples] - q
        err = _norm(residual)
        cost = err @ err
        if previous is not None and cost >= previous:
            damping *= 8
            if damping > 1:
                break
            anchors, angles, handles, t = saved
            previous = None
            continue
        if cost < best_cost and err.max() <= tol:
            # Bound hidden excursions by each subdivided control polygon,
            # using the same interval test as planar_fit._bezier.
            dt = np.diff(t)[:, None]/3
            d1, d2 = velocity[:-1]*dt, velocity[1:]*dt
            bound = _norm(d1)+_norm(np.diff(q, axis=0)-d1-d2)+_norm(d2)
            if np.all(bound[valid] <= distances[valid]+2*tol):
                best_cost = cost
                best = [segment(anchors[j], anchors[j+1],
                                (anchors[j]+tangents[j]*handles[2*j],
                                 anchors[j+1]-tangents[j+1]*handles[2*j+1]))
                        for j in range(count)]
        if (err.max() < .25*tol or
                (previous is not None and previous-cost < .002*previous)):
            break
        if previous is not None:
            damping = max(damping*.5, 1e-5)
        tangent = _unit(velocity)
        normal = tangent[:, ::-1]*[-1, 1]
        # Fixed parameters cannot absorb a tangential knot displacement.
        # Include their full residual via the coordinate diagonal below.
        normal[fixed] = 0
        dot = np.einsum
        start = 2*count+2
        jac[r, start+i] = w*dot('ij,ij->i', tangent, l)
        jac[r, start+i+1] = v*dot('ij,ij->i', tangent, h)
        start += count+1
        jac[r, start+2*i] = w*dot('ij,ij->i', normal, tangents[i])
        jac[r, start+2*i+1] = -v*dot('ij,ij->i', normal, tangents[i+1])
        for axis in (0, 1):
            jac[r, 2*i+axis] = normal[:, axis]*x
            jac[r, 2*i+axis+2] = normal[:, axis]*y
        # Eliminate translation columns of the two fixed endpoints.
        mat = jac[:, 2:]
        mat[:, 2*count-2:2*count] = 0
        rhs = dot('ij,ij->i', normal, residual)
        gram = mat.T @ mat
        drive = mat.T @ rhs
        diagonal = np.diag_indices_from(gram)
        gram[diagonal] += damping*np.maximum(gram[diagonal], 1.)
        pos = np.arange(2*count-2)
        gram[pos, pos] += 2
        drive[pos] += 2*(p[cuts[1:-1]]-anchors[1:-1]).ravel()
        move = np.linalg.solve(gram, drive)
        dtheta = move[2*count:3*count+1]
        dh = move[3*count+1:]
        step = 1/max(1., abs(dtheta).max()/.4,
                     (abs(dh)/np.repeat(spans, 2)).max()/.25)
        saved = anchors, angles, handles, t
        previous = cost
        anchors = anchors.copy()
        anchors[1:-1] += step*move[pos].reshape(-1, 2)
        angles = angles+step*dtheta
        handles = np.clip(handles+step*dh, .01*tol, 1.6*np.repeat(spans, 2))
        direction = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        new_q = (x[:, None]*anchors[i]+y[:, None]*anchors[i+1]
                 +(w*handles[2*i])[:, None]*direction[i]
                 -(v*handles[2*i+1])[:, None]*direction[i+1])
        dt = dot('ij,ij->i', tangent, p[samples]-new_q)/np.maximum(_norm(velocity), 1e-8)
        t = np.clip(t+np.clip(dt, -.15, .15), 0., 1.)
        t[fixed] = original[fixed]
        t = np.maximum.accumulate(t+i)-i
    return best


def _refine(p, tol, pieces, segment):
    """Attempt the least costly adjacent merge, then refit at original count."""
    if not 2 <= len(pieces) <= 10 or len(p) < 12 or tol <= 0:
        return pieces
    cuts = np.array([0, *(int(np.argmin(_norm(p-s.end))) for s in pieces[:-1]), len(p)-1])
    if np.any(np.diff(cuts) <= 0):
        return pieces
    length = np.r_[0., np.cumsum(_norm(np.diff(p, axis=0)))]
    reduced = pieces
    while len(cuts) > 2:
        knot = 1+np.argmin(length[cuts[2:]]-length[cuts[:-2]])
        proposal = np.delete(cuts, knot)
        result = _joint(p, proposal, length, tol, segment)
        if result is None:
            break
        reduced = result
        cuts = proposal
    if reduced is not pieces:
        return reduced
    if all(s.controls for s in pieces):
        return _joint(p, cuts, length, tol, segment) or pieces
    return pieces


def install(fit_module):
    """Only fit_edge sees the trial. Recursive splits and other users remain intact."""
    source = fit_module.fit_edge
    if getattr(source, "_trial_g1", False):
        return True
    original = fit_module._span

    def span(p, tol, straight):
        pieces = original(p, tol, straight)
        return _refine(p, tol, pieces, fit_module.Segment)

    # Inject at the existing corner-delimited span boundary. A private globals
    # dict avoids changing other fit callers or mutating shared state mid-fit.
    namespace = dict(source.__globals__, _span=span)
    fit_edge = FunctionType(source.__code__, namespace, source.__name__,
                            source.__defaults__, source.__closure__)
    fit_edge.__kwdefaults__ = source.__kwdefaults__
    fit_edge.__annotations__ = source.__annotations__
    fit_edge._trial_g1 = True
    fit_module.fit_edge = fit_edge
    return True

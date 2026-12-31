"""Reunite primitives interrupted by a vertex without removing the vertex.

Store every incident endpoint in the planar graph. The SVG writer may
coalesce exact subintervals when the same stroke passes through a T or X.
"""
from collections import defaultdict
from itertools import combinations

import numpy as np

from planar_crossings import CrossingCheck
from planar_fit import Segment, join_pair, norm, unit


def _linear_network(graph):
    # Distinct edges refer to different arrays even at a common vertex.
    index, pool, lines, fixed = {}, [], defaultdict(list), set()

    def add(point, lock):
        key = tuple(point.round(6))
        i = index.setdefault(key, len(pool))
        if i == len(pool):
            pool.append([])
        pool[i].append(point)
        if lock:
            fixed.add(i)
        return i

    for e in graph.edges:
        for s in e.segments:
            lock = bool(s.arc or not e.ink or not e.left or not e.right)
            a, b = add(s.start, lock), add(s.end, lock)
            if not lock and not s.controls and a != b:
                lines[a].append(b)
                lines[b].append(a)
    return pool, lines, fixed


def _candidates(p, lines, scale, tolerance):
    choices = []
    for i, neighbors in lines.items():
        for a, b in combinations(neighbors, 2):
            if a == b:
                continue
            u, v = p[a]-p[i], p[b]-p[i]
            l, m = norm(u), norm(v)
            if min(l, m) < 1e-7 or u@v > -.981*l*m:
                continue
            offset = abs(u[0]*v[1]-u[1]*v[0])/norm(u-v)
            # The area between the two-segment path and its chord
            # increases with span. A long rail needs a much tighter fit.
            if offset < 1e-6 or (min(l, m) > 2*scale and l+m > 10*scale
                                 and offset < tolerance*scale and offset*(l+m) < 7*scale**2):
                choices.append((offset, i, a, b))

    # One continuation per arm, preserving exact joins first.
    occupied = set()
    for offset, i, a, b in sorted(choices):
        if (i, a) in occupied or (i, b) in occupied:
            continue
        occupied.update(((i, a), (i, b)))
        yield offset, i, a, b


def _components(candidates, fixed):
    """Couple constraints only through vertices which are free to move."""
    move = {i for _, i, _, _ in candidates} - fixed
    incident = defaultdict(list)
    for j, (_, *ids) in enumerate(candidates):
        for v in ids:
            if v in move:
                incident[v].append(j)
    done = set()
    for j, (error, i, a, b) in enumerate(candidates):
        if j in done or error < 1e-6:
            continue
        rows, cols, queue = [], {}, [j]
        while queue:
            k = queue.pop()
            if k in done:
                continue
            done.add(k)
            _, *ids = candidates[k]
            rows.append(ids)
            for v in ids:
                if v in move and v not in cols:
                    cols[v] = len(cols)
                    queue.extend(incident[v])
        if cols:
            yield np.int32(rows), list(cols)


def _project_lines(p, triples, free, scale, tolerance):
    """Solve shared collinearity equations, keeping the outer ends fixed."""
    if len(triples) > 128:
        return None
    if len(triples) == 1 and len(free) == 1:
        i, a, b = triples[0]
        if i == free[0]:
            axis = unit(p[b]-p[a])
            return (p[a]+((p[i]-p[a])@axis)*axis)[None]

    ids = {v: i for i, v in enumerate(free)}
    rows, slots, cols = [], [], []
    for j, row in enumerate(triples):
        for slot, key in enumerate(row):
            if key in ids:
                rows.append(j)
                slots.append(slot)
                cols.append(ids[key])
    k, a, b = triples.T
    size = len(triples)
    original = p[free].copy()
    result = None
    for _ in range(6):
        chord = p[b]-p[a]
        length = norm(chord)
        if length.min() < scale:
            break
        d = unit(chord)
        normal = d[:, ::-1]*[-1., 1.]
        t = np.sum((p[k]-p[a])*d, axis=1)/length
        if t.min() <= 0 or t.max() >= 1:
            break
        gap = np.sum((p[k]-p[a])*normal, axis=1)
        if abs(gap).max() < 1e-8:
            result = p[free].copy()
            break
        weights = np.column_stack((np.ones(size), t-1., -t))
        jac = np.zeros((size, len(free), 2))
        jac[rows, cols] = weights[rows, slots, None]*normal[rows]
        delta = np.linalg.lstsq(jac.reshape(size, -1), gap, rcond=1e-5)[0]
        p[free] -= delta.reshape(-1, 2)
        if norm(p[free]-original).max() > 1.2*tolerance*scale:
            break
    p[free] = original
    return result


def straighten(graph, scale, tolerance=.22):
    pool, lines, fixed = _linear_network(graph)
    coords = np.array([refs[0] for refs in pool], dtype=float)
    choices = list(_candidates(coords, lines, scale, tolerance))
    changed = 0
    for triples, free in _components(choices, fixed):
        moved = _project_lines(coords, triples, free, scale, tolerance)
        if moved is None:
            continue
        for i, new in zip(free, moved):
            for point in pool[i]:
                point[:] = new
        changed += len(triples)
    return changed


def _split(a, b, handles, t, knot):
    """Exact de Casteljau children with an explicit shared knot."""
    x, y = handles
    u = 1.-t
    first, middle, last = u*a+t*x, u*x+t*y, u*y+t*b
    return (Segment(a, knot, (first, u*first+t*middle)),
            Segment(knot, b, (u*middle+t*last, last)))


def _evaluate(start, end, handles, t):
    u = 1.-t
    basis = np.column_stack((3*u*u*t, 3*t*t*u))
    p = u[:, None]**3*start + t[:, None]**3*end + basis@handles
    third = np.column_stack((u*u, 2*u*t, t*t)) @ np.array(
        [handles[0]-start, handles[1]-handles[0], end-handles[1]])
    return p, third, basis


def _sample(segment, n):
    a, b = segment.start, segment.end
    linear = [(2*a+b)/3, (a+2*b)/3]
    p, d, _ = _evaluate(a, b, np.array(segment.controls or linear), np.linspace(0., 1., n+1))
    return p, d/n


def _through(handles, a, b, t, point):
    """Project the two free handles onto the affine constraint B(t) = point."""
    u = 1.-t
    w = np.array([3*u*u*t, 3*t*t*u])
    rhs = point-(u**3*a+t**3*b)
    return handles+(w/(w@w))[:, None]*(rhs-w@handles)


def _ray(s):
    return (s.controls[0] if s.controls else s.end)-s.start


def _combine(left, right, scale, locked, tolerance=.53, area=5.):
    """Approximate two spans by one parent with a continuous error bound."""
    a, m, b = left.start, left.end, right.end
    if norm(a-b) < 5*scale or unit(_ray(left.reverse())) @ unit(_ray(right)) > -.78:
        return None
    n = 12
    p, r = _sample(left, n)
    q, s = _sample(right, n)
    samples = np.vstack([p[:-1], q])
    c1 = np.vstack([p[:-1]+r[:-1], q[:-1]+s[:-1]])
    c2 = np.vstack([p[1:]-r[1:], q[1:]-s[1:]])
    spans = norm(np.diff(samples, axis=0))
    length = spans.sum()
    t = np.r_[0., np.cumsum(spans)]/length
    if min(t[n], 1-t[n]) < .035:
        return None
    h = np.array([a, b])
    for step in range(9):
        fitted, deriv, w = _evaluate(a, b, h, t)
        diff = samples-fitted
        if step:
            dt = np.diff(t)[:, None]
            # The difference of two cubics on each parameter interval
            # lies in the convex hull of its four control differences.
            gap = np.vstack([diff, c1-fitted[:-1]-dt*deriv[:-1],
                             c2-fitted[1:]+dt*deriv[1:]])
            distances = norm(diff)
            integral = .5*(distances[1:]+distances[:-1]) @ spans
            if norm(gap).max() < tolerance*scale and integral < area*scale**2:
                return _split(a, b, h, t[n], m if locked else fitted[n])
            if step == 8 or (step == 3 and distances.max() > 2.5*scale):
                break
            # Eliminate parameter drift and solve in the normal direction.
            tangent = unit(deriv)
            normal = tangent[:, ::-1]*[-1., 1.]
            mat = (w[:, :, None]*normal[:, None]).reshape(-1, 4)
            rhs = (normal*diff).sum(axis=1)
            if locked:
                mat[n] *= 30.
                rhs[n] *= 30.
            dh = np.linalg.lstsq(mat, rhs, rcond=1e-4)[0].reshape(2, 2)
            if np.max(norm(dh)) > .4*length:
                break
            drift = diff-w@dh
            new = t+np.sum(drift*tangent, axis=1)/(3*np.maximum(norm(deriv), 1e-6))
            if np.any(np.diff(new) < 1e-5) or min(new[n], 1-new[n]) < .025:
                break
            t = new
        else:
            dh = np.linalg.lstsq(w, diff, rcond=None)[0]
        h = _through(h+dh, a, b, t[n], m) if locked else h+dh
        if norm(h-[a, b]).max() > length*1.45:
            break
    return None


def _eligible(left, right, scale):
    if left.arc or right.arc or not (left.controls or right.controls):
        return False
    # A long straight wall is stronger evidence than a short transition.
    return all(s.controls or norm(s.end-s.start) <= 45*scale for s in (left, right))


def _inside(edge, scale):
    """An internal knot is private to one signed edge. Remove it entirely."""
    stack = []
    for s in edge.segments:
        if stack:
            combined = join_pair(stack[-1], s)
            if not combined and _eligible(stack[-1], s, scale):
                pair = _combine(stack[-1], s, scale, False)
                combined = pair and join_pair(*pair)
            if combined:
                stack[-1] = combined
                continue
        stack.append(s)
    savings = len(edge.segments)-len(stack)
    edge.segments = stack
    return savings


def _through_candidates(graph, rings, reuse, scale):
    """Require at least one fill or pen which can use the parent verbatim."""
    chords = {abs(j) for j in reuse.values() if j is not None}
    used = {abs(j): i for i, chord in reuse.items() for j in rings[i].refs if j != chord}
    fills = {j: i for i, r in enumerate(rings) if i not in reuse for j in r.refs}
    choices = []
    for refs in graph.nodes.values():
        if len(refs) != 3:
            continue
        for i, j in combinations(refs, 2):
            if i == -j or abs(i) in chords or abs(j) in chords:
                continue
            a, b = graph.edge(i), graph.edge(j)
            if not (a.ink and b.ink and a.left and a.right and b.left and b.right):
                continue
            u, v = a.oriented(i)[0], b.oriented(j)[0]
            if not _eligible(u, v, scale) or join_pair(u.reverse(), v):
                continue
            same_pen = used.get(abs(i)) == used.get(abs(j))
            if not same_pen and not (fills.get(-i) == fills.get(j, -1)
                                     or fills.get(-j) == fills.get(i, -1)):
                continue
            score = -unit(_ray(u)) @ unit(_ray(v))
            if score >= .8:
                choices.append((score+.1*same_pen, refs, i, j))
    return sorted(choices, key=lambda item: -item[0])


def _anchors(graph):
    fixed = set()
    for e in graph.edges:
        for s in e.segments:
            if s.arc or not e.ink or not e.left or not e.right:
                fixed.update((tuple(s.start), tuple(s.end)))
    for refs in graph.nodes.values():
        if any(join_pair(graph.edge(i).oriented(-i)[-1], graph.edge(j).oriented(j)[0])
               for i, j in combinations(refs, 2) if i != -j):
            for ref in refs:
                s = graph.edge(ref).oriented(ref)[0]
                fixed.update((tuple(s.start), tuple(s.end)))
    return fixed


def reunite(graph, rings, reuse, scale):
    """Fit a parent across a T, then store its *two* children in the graph.

    A face turning into the third branch still needs that vertex. A face or
    stroke walking straight through can undo the split while writing SVG.
    Do not bend a chord used for the implicit straight closure of a fill.
    """
    changes = sum(_inside(e, scale) for e in graph.edges
                  if e.ink and e.left and e.right and len(e.segments) > 1)
    fixed = _anchors(graph)
    assigned = set()
    for _, refs, i, j in _through_candidates(graph, rings, reuse, scale):
        if i in assigned or j in assigned:
            continue
        first, second = graph.edge(i), graph.edge(j)
        a, b = first.oriented(i)[0].reverse(), second.oriented(j)[0]
        locked = tuple(a.end) in fixed
        pair = _combine(a, b, scale, locked)
        if not pair or not join_pair(*pair):
            continue
        knot = pair[0].end
        if not locked:
            shift = norm(knot-a.end)
            third = next(k for k in refs if k not in (i, j))
            s = graph.edge(third).oriented(third)[0]
            distance = norm(s.end-s.start)
            if shift > min(.15*distance, .32*scale) or shift*distance > 5*scale**2:
                continue
            for k in refs:
                graph.edge(k).oriented(k)[0].start[:] = knot
        first.segments[0 if i > 0 else -1] = pair[0].reverse() if i > 0 else pair[0]
        second.segments[0 if j > 0 else -1] = pair[1] if j > 0 else pair[1].reverse()
        fixed.update((tuple(a.start), tuple(knot), tuple(b.end)))
        assigned.update(refs)
        assigned.update(-k for k in (i, j) if len(graph.edge(k).segments) == 1)
        changes += 1
    return changes


def guarded(graph, scale, transform, accept):
    """Restore both object references and shared coordinates on failure."""
    original = [list(e.segments) for e in graph.edges]
    points = [(p, p.copy()) for parts in original for s in parts for p in (s.start, s.end)]
    changes = transform()
    if not changes:
        return False
    if not CrossingCheck(graph, scale, fine=True).pairs() and accept():
        return True
    for e, parts in zip(graph.edges, original):
        e.segments = parts
    for point, saved in points:
        point[:] = saved
    return False

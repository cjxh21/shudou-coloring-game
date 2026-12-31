"""Choose stroke/fill sharing on the fitted graph. No region can be dropped."""
from functools import lru_cache
from itertools import combinations

import cv2 as cv
import numpy as np

from planar_calibrate import InkPlan, _ink_target, _render, _witnesses
from planar_compact import covered_fills, stroke_runs
from planar_fit import coalesce, join_pair
from planar_runs import guarded, reunite, straighten


def share_loops(graph, rings, colors, scale):
    """Pick disjoint stroke runs that can double as independently editable fills.

    SVG closes an open subpath with a straight chord for filling only. Thus
    neighboring faces can each reference a stroke run even if one straight
    side already belongs to another run. Curved sides are never implicit.
    The fixed-width exporter does not require SVG instancing.
    """
    choices = []
    for i, r in enumerate(rings):
        if colors[r.face] @ [.2126, .7152, .0722] < 70:
            continue
        edges = [graph.edge(j) for j in r.refs]
        widths = [e.width for e in edges if e.width]
        if not all(e.ink for e in edges) or (widths and max(widths)-min(widths) > scale):
            continue
        sides = frozenset(map(abs, r.refs))
        score = sum(len(e.segments) for e in edges)
        options = [(sides, score, None)]
        for j, edge in zip(r.refs, edges):
            seg = edge.segments[0]
            if (len(sides) > 1 and len(edge.segments) == 1 and not seg.arc and not seg.controls
                    and graph.edge(j).left and graph.edge(j).right):
                options.append((sides-{abs(j)}, score-1, j))
        choices.append((i, options))

    return _allocate(graph, choices)


def _allocate(graph, choices):
    # Dynamic programming tracks only used sides that occur again later.
    # Nearby faces share more edges. Sweeping across the drawing keeps
    # fewer active sides in the state than sorting by area.
    if len(choices) > 20:
        choices.sort(key=lambda item: min(graph.edge(j).points[:, 0].min()
                                          for j in item[1][0][0]))
    remaining = [frozenset()] * (len(choices)+1)
    for k in reversed(range(len(choices))):
        remaining[k] = remaining[k+1].union(*(s for s, _, _ in choices[k][1]))

    if len(choices) > 20:
        # Keep alternative allocations of common sides, bounded for large
        # illustrations. This changes only serialization, never the fit.
        states = {frozenset(): (0, ())}
        for k, (i, options) in enumerate(choices):
            future = remaining[k+1]
            candidates = {}
            for taken, (saved, chosen) in states.items():
                for sides, score, chord in [*options, (frozenset(), 0, None)]:
                    if not taken.isdisjoint(sides):
                        continue
                    key = (taken | sides) & future
                    total = saved + score
                    if key not in candidates or candidates[key][0] < total:
                        candidates[key] = total, chosen+((i, chord),) if score else chosen
            states = dict(sorted(candidates.items(), key=lambda x: -x[1][0])[:128])
        return dict(states[frozenset()][1])

    @lru_cache(None)
    def best(k, taken):
        if k == len(choices):
            return 0, ()
        i, options = choices[k]
        future = remaining[k+1]
        result = best(k+1, future & taken)
        for sides, score, chord in options:
            if not taken.isdisjoint(sides):
                continue
            saved, chosen = best(k+1, future & (taken | sides))
            if saved+score > result[0]:
                result = saved+score, ((i, chord), *chosen)
        return result

    return dict(best(0, frozenset())[1])


def _offers(graph, rings, pens, scale):
    """Count the actual coalesced walk, and where reserving a side cuts a pen."""
    owners = {j for r in rings for j in r.refs}
    through = {}
    for refs in graph.nodes.values():
        for a, b in combinations(refs, 2):
            if a != -b and join_pair(graph.edge(a).oriented(-a)[-1], graph.edge(b).oriented(b)[0]):
                through[a], through[b] = b, a
    for i, r in enumerate(rings):
        edges = [graph.edge(j) for j in r.refs]
        if any(not e.ink for e in edges):
            continue
        size = len(coalesce(graph.segments(r), True))
        if size < 2:
            continue
        exposed = [-j not in owners for j in r.refs]
        outside = sum(len(e.segments) for e, keep in zip(edges, exposed) if keep)
        turns = sum(b and not a for a, b in zip(exposed[-1:]+exposed, exposed))
        # A cheap estimate of later overpaint. The final comparison includes
        # the actual paths, with their full painter order and closing sides.
        hidden = size-min(size, max(2, outside+turns))
        proposals = []
        for chord in [None, *r.refs]:
            if chord is not None:
                e = graph.edge(chord)
                if (len(edges) <= 1 or not e.left or not e.right or len(e.segments) != 1
                        or e.segments[0].arc or e.segments[0].controls):
                    continue
            used = frozenset(abs(j) for j in r.refs if j != chord)
            widths = [pens[k] for k in used]
            if not widths or max(widths)-min(widths) > .15*scale:
                continue
            cut = sum(1 for j in used for k in (j, -j)
                      if k in through and abs(through[k]) not in used)
            proposals.append((used, size, chord, hidden, cut))
        if proposals:
            yield i, proposals


def _plans(graph, offers):
    # Each proposal is a feasible pen allocation. The visible error and
    # total number of primitives still decide whether we keep one.
    for hide, chord_fee, cut_fee in ((0., 1., 0.), (.52, .75, .5), (.77, .25, .3), (.4, .9, 1.)):
        choices = []
        for i, items in offers:
            options = []
            for used, size, chord, hidden, cuts in items:
                gain = size-hide*hidden-cut_fee*cuts-chord_fee*(chord is not None)
                if gain > 0:
                    options.append((used, gain, chord))
            if options:
                choices.append((i, options))
        yield _allocate(graph, choices)


def _references(rings, reuse):
    for i, chord in reuse.items():
        refs = rings[i].refs
        if chord is not None:
            k = refs.index(chord)
            refs = refs[k+1:]+refs[:k]
        yield refs


def _regroup(graph, rings, reuse, scale, original):
    runs = list(_references(rings, reuse))
    used = {abs(j) for refs in runs for j in refs}
    rest = list(stroke_runs(graph, used, scale, original.pens))
    pens = original.pens.copy()
    for refs in runs+rest:
        sizes = [len(graph.edge(j).points) for j in refs]
        widths = [pens[abs(j)] for j in refs]
        # A chain of individually close pens can still drift end to end.
        if max(widths)-min(widths) > .15*scale:
            return None
        if max(widths) != min(widths):
            width = sum(n*w for n, w in zip(sizes, widths))/sum(sizes)
            for j in refs:
                pens[abs(j)] = width
    return InkPlan(reuse, rest, pens, original.history)


def _paths(graph, rings, plan):
    groups = []
    for refs in [*_references(rings, plan.reuse), *plan.chains]:
        parts = [s for j in refs for s in graph.edge(j).oriented(j)]
        closed = np.array_equal(parts[0].start, parts[-1].end)
        groups.append((refs, coalesce(parts, closed), [plan.pens[abs(refs[0])]]))
    return groups


def _measure(graph, rings, plan, groups, circles, shape, scale):
    """Count all paths after actual shortening, including straight closures."""
    shorter, _ = covered_fills(graph, rings, plan.reuse, circles, shape, scale)
    stored = ink = sum(len(parts) for _, parts, _ in groups)
    expanded = stored+sum(len(parts) for _, parts, _ in groups[:len(plan.reuse)])
    expanded += sum(chord is not None for chord in plan.reuse.values())
    for i, ring in enumerate(rings):
        if i in plan.reuse:
            continue
        if id(ring) in circles:
            n = 2
        else:
            parts = shorter[i] if i in shorter else graph.segments(ring)
            n = len(coalesce(parts, True))
        stored += n
        expanded += n
    return stored, expanded, ink


def _prefer(cost, best):
    # Optimize geometry. Counting a final straight side via Z instead of L
    # earns nothing. Instancing alone must not accumulate expanded geometry.
    a, b, c = cost
    x, y, z = best
    return a <= x and b <= y and 4*(a-x)+(b-y)+(c-z) < 0


def _allow(target, initial, scale):
    """Reject local damage and loss of any small pigment witness."""
    witnesses = _witnesses(target, initial)
    initial_error = abs(initial-target)
    span = max(3, round(14*scale))

    def allowed(actual, saved):
        delta = abs(actual-target)-initial_error
        if delta.sum() > (1.6*max(1, saved)+.5)*scale**2:
            return False
        local = cv.boxFilter(delta, -1, (span, span), normalize=False, borderType=cv.BORDER_CONSTANT)
        return local.max() <= 4.*scale**2 and not len(witnesses(actual))

    return allowed


def simplify(graph, rgb, bg, scale, circles, original):
    """Simplify subintervals, then optimize assignment of the remaining ink.

    Only run this after calibration. Work against its measured pens and the
    input pixels. On rejection both signed walks still see the old geometry.
    Neither the nominal width override nor game display scale enters the fit.
    """
    if not original:
        return original
    import cairocffi as cairo

    target = _ink_target(rgb)
    if target is None:
        return original
    rings = sorted((r for r in graph.rings if r.area > 0 and r.face != bg),
                   key=lambda r: -r.area)
    plan = original
    groups = _paths(graph, rings, plan)
    baseline = _measure(graph, rings, plan, groups, circles, target.shape, scale)
    best = baseline
    accept = _allow(target, _render(cairo, groups, target.shape), scale)

    def compare(reuse):
        nonlocal plan, best
        alternative = _regroup(graph, rings, reuse, scale, original)
        if alternative is None:
            return False
        paths = _paths(graph, rings, alternative)
        cost = _measure(graph, rings, alternative, paths, circles, target.shape, scale)
        if not _prefer(cost, best):
            return False
        actual = _render(cairo, paths, target.shape)
        if not accept(actual, baseline[0]-cost[0]):
            return False
        plan, best = alternative, cost
        return True

    def same_allocation():
        return compare(original.reuse)

    guarded(graph, scale, lambda: straighten(graph, scale), same_allocation)
    guarded(graph, scale, lambda: reunite(graph, rings, original.reuse, scale), same_allocation)

    tried = {frozenset(plan.reuse.items())}
    offers = list(_offers(graph, rings, original.pens, scale))
    for reuse in _plans(graph, offers):
        key = frozenset(reuse.items())
        if key not in tried:
            tried.add(key)
            compare(reuse)
    return plan

"""Cubic render paths and polygon samples for fixed SVG paint contours."""
from math import atan2, ceil, cos, hypot, pi, radians, sin, sqrt, tan

if __package__:
    from .paint_topology import Side
else:
    from paint_topology import Side


def cubics(side):
    """SVG endpoint arc -> cubic pieces. Flutter's ArcCurve is circular only."""
    if len(side.params) != 5:
        yield side
        return
    rx, ry, angle, large, sweep = side.params
    if side.a == side.b:
        return
    if not rx or not ry:
        yield Side(side.a, side.b)
        return
    # Work in unit-circle coordinates, correcting undersized SVG radii.
    rx, ry = abs(rx), abs(ry)
    u, v = cos(radians(angle)), sin(radians(angle))
    dx, dy = ((a-b)/2 for a, b in zip(side.a, side.b))
    x, y = (u*dx+v*dy)/rx, (u*dy-v*dx)/ry
    length = hypot(x, y)
    if length > 1:
        rx, ry = rx*length, ry*length
        x, y, length = x/length, y/length, 1.
    k = sqrt(1-length**2)/length * (-1 if large == sweep else 1)
    cx, cy = k*y, -k*x
    start = atan2(y-cy, x-cx)
    turn = atan2(-y-cy, -x-cx) - start
    if sweep and turn < 0:
        turn += 2*pi
    if not sweep and turn > 0:
        turn -= 2*pi
    steps = max(1, ceil(abs(turn)/(pi/3)))
    delta = turn/steps
    handle = (4/3)*tan(delta/4)

    def transform(a, b):
        return u*rx*a-v*ry*b, v*rx*a+u*ry*b

    start_point = side.a
    for i in range(steps):
        t = start + i*delta
        s, e = transform(-sin(t), cos(t)), transform(-sin(t+delta), cos(t+delta))
        shift = transform(cos(t+delta)+cx-x, sin(t+delta)+cy-y)
        end = side.b if i == steps-1 else tuple(a+b for a, b in zip(side.a, shift))
        c1 = tuple(a+handle*b for a, b in zip(start_point, s))
        c2 = tuple(a-handle*b for a, b in zip(end, e))
        yield Side(start_point, end, c1+c2)
        start_point = end


def flatten(a, b, c, d, tolerance):
    """Subdivide until both controls are close to the equivalent straight cubic."""
    if max(abs(3*b-2*a-d), abs(3*c-2*d-a)) <= 3*tolerance:
        yield (d.real, d.imag)
        return
    ab, bc, cd = (a+b)/2, (b+c)/2, (c+d)/2
    left, right = (ab+bc)/2, (bc+cd)/2
    mid = (left+right)/2
    yield from flatten(a, ab, left, mid, tolerance)
    yield from flatten(mid, right, cd, d, tolerance)

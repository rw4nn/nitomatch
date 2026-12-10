"""Court models: the geometry each sport is played on.

Court coordinates are in metres and shared by every sport:
    x : across the court, 0 .. width (doubles width)
    y : along the court,  0 .. length (baseline of side A -> baseline of side B)
The net stands at y = length / 2, z points up. Side A (y < net) is the half whose
baseline was clicked first during calibration, usually the camera side.

A `CourtSpec` is what changes from one sport to another: dimensions, the height of the
net (constant, or sagging between the posts), the painted lines, and whether the court
has service boxes. Everything that stays the same (homography, camera, tracking, HUD
layout) reads the numbers from here instead of the module constants of one sport.

The spec itself belongs to every sport and lives in `nitomatch.core.court`; this module
re-exports it and holds the badminton court, the sport the engine is built on.
"""

from __future__ import annotations

from nitomatch.core.court import CourtSpec, Segment


# --------------------------------------------------------------------- badminton
def _badminton_lines() -> tuple[Segment, ...]:
    w, l = 6.10, 13.40
    net = l / 2
    si = 0.46  # singles sideline, inside the doubles one
    short = 1.98  # short service line, from the net
    long_d = 0.76  # doubles long service line, from the back boundary
    cx = w / 2
    return (
        ((0, 0), (w, 0)),
        ((0, l), (w, l)),  # baselines
        ((0, 0), (0, l)),
        ((w, 0), (w, l)),  # doubles sidelines
        ((si, 0), (si, l)),
        ((w - si, 0), (w - si, l)),  # singles sidelines
        ((0, long_d), (w, long_d)),
        ((0, l - long_d), (w, l - long_d)),  # doubles long service lines
        ((0, net - short), (w, net - short)),
        ((0, net + short), (w, net + short)),  # short service lines
        ((cx, 0), (cx, net - short)),
        ((cx, net + short), (cx, l)),  # centre lines
    )


BADMINTON = CourtSpec(
    id="badminton",
    length=13.40,
    width=6.10,
    net_post_h=1.55,  # BWF: 1.55 m at the posts
    net_center_h=1.524,  # ... 1.524 m at the centre. Holds for a shuttle: a taut net
    singles_inset=0.46,
    lines=_badminton_lines(),
)

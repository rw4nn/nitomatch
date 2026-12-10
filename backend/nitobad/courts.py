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


# ----------------------------------------------------------------- beach tennis
def _beach_tennis_lines(width: float, length: float, singles_inset: float) -> tuple[Segment, ...]:
    """Four boundary lines and the singles sidelines: no service line, no centre line
    (ITF Rules of Beach Tennis, Rule 1 and Appendix I: no additional lines in the court)."""
    si = singles_inset
    return (
        ((0, 0), (width, 0)),
        ((0, length), (width, length)),  # baselines
        ((0, 0), (0, length)),
        ((width, 0), (width, length)),  # doubles sidelines
        ((si, 0), (si, length)),
        ((width - si, 0), (width - si, length)),  # singles sidelines
    )


BEACH_TENNIS = CourtSpec(
    id="beach_tennis",
    length=16.0,
    width=8.0,  # doubles; singles is 4.5 m wide -> inset 1.75 m
    net_post_h=1.70,  # ITF: 1.70 m women, mixed and U18 girls
    net_center_h=1.70,  # the same across the whole width: beach tennis nets do not sag
    singles_inset=1.75,
    lines=_beach_tennis_lines(8.0, 16.0, 1.75),
    service_boxes=False,
)

# Men's events and U18 boys play over a 1.80 m net (Rule 1); the court is the same.
BEACH_TENNIS_MEN = BEACH_TENNIS.with_net(1.80, id="beach_tennis_men")

SPORTS: dict[str, CourtSpec] = {spec.id: spec for spec in (BADMINTON, BEACH_TENNIS, BEACH_TENNIS_MEN)}

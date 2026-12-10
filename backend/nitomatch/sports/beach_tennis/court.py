"""The beach tennis court: 16 x 8 m, a taut net, and the lines the ITF rules paint."""

from __future__ import annotations

from nitomatch.core.court import CourtSpec, Segment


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

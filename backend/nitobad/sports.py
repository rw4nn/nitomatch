"""The sports the engine can analyse: a court, what is followed, and how points are scored.

A sport is a small profile the pipeline asks for by id, instead of testing
`if sport == "badminton"` all over the engine:

    court    the geometry (courts.py): dimensions, net, painted lines
    object   what the tracker follows: a shuttle, a ball
    scoring  which score model applies: "rally21" (scoring.py, badminton) or "tennis"
             (tennis_scoring.py: no-ad games, tie-break sets, match tie-break)

Badminton is the default everywhere, so a job that names no sport is analysed exactly as
before.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import tennis_scoring
from .courts import BADMINTON as BADMINTON_COURT
from .courts import BEACH_TENNIS as BEACH_TENNIS_COURT
from .courts import BEACH_TENNIS_MEN as BEACH_TENNIS_MEN_COURT
from .courts import CourtSpec
from .tennis_scoring import MatchFormat


@dataclass(frozen=True)
class FlightSpec:
    """How the object in play flies: a = g - |v| v / L, with L = vt^2 / g.

    Drag is the whole shape of a flight: a shuttle falls almost vertically after a smash,
    a depressurized ball keeps its line. 4.6 m (vt 6.7 m/s) for a shuttle, about 49 m
    (vt 22 m/s) for a beach tennis ball — see the derivation in the flight model."""

    drag_l: float
    max_v0: float = 115.0  # m/s, above any hit worth believing

    @property
    def terminal_speed(self) -> float:
        return math.sqrt(9.81 * self.drag_l)

    def to_json(self) -> dict:
        return {"drag_l": self.drag_l, "terminal_speed": round(self.terminal_speed, 1)}


SHUTTLE = FlightSpec(drag_l=4.6)
BALL = FlightSpec(drag_l=49.0)


@dataclass(frozen=True)
class Sport:
    """One sport: its court, the object in play and the way a match is scored."""

    id: str
    court: CourtSpec
    object: str  # "shuttle" | "ball": what the tracker looks for
    scoring: str  # "rally21" | "tennis"
    match: MatchFormat | None = None  # the tennis-family format (None: rally points)
    flight: FlightSpec = SHUTTLE  # how the object flies (drag)
    formats: tuple[str, ...] = ("singles", "doubles")

    def players_per_side(self, mode: str) -> int:
        """How many players stand on each side in `mode` (singles or doubles)."""
        if mode not in self.formats:
            raise ValueError(f"{self.id} is not played as {mode!r} (formats: {', '.join(self.formats)})")
        return 1 if mode == "singles" else 2

    def to_json(self) -> dict:
        c = self.court
        return {
            "id": self.id,
            "object": self.object,
            "scoring": self.scoring,
            "formats": list(self.formats),
            "court": {
                "length": c.length,
                "width": c.width,
                "singles_width": c.singles_width,
                "net_height": {"post": c.net_post_h, "centre": c.net_center_h},
                "service_boxes": c.service_boxes,
            },
            "flight": self.flight.to_json(),
        }


BADMINTON = Sport(id="badminton", court=BADMINTON_COURT, object="shuttle", scoring="rally21")
BEACH_TENNIS = Sport(
    id="beach_tennis",
    court=BEACH_TENNIS_COURT,
    object="ball",
    scoring="tennis",
    match=tennis_scoring.BEACH_TENNIS,
    flight=BALL,
)
BEACH_TENNIS_MEN = Sport(
    id="beach_tennis_men",
    court=BEACH_TENNIS_MEN_COURT,
    object="ball",
    scoring="tennis",
    match=tennis_scoring.BEACH_TENNIS,
    flight=BALL,
)

SPORTS: dict[str, Sport] = {s.id: s for s in (BADMINTON, BEACH_TENNIS, BEACH_TENNIS_MEN)}
DEFAULT = BADMINTON


def sport(sport_id: str | None) -> Sport:
    """The profile of `sport_id`, badminton when it is empty or missing."""
    if not sport_id:
        return DEFAULT
    try:
        return SPORTS[sport_id]
    except KeyError:
        raise ValueError(f"unknown sport {sport_id!r} (known: {', '.join(sorted(SPORTS))})") from None


def knows(sport_id: str | None) -> bool:
    return not sport_id or sport_id in SPORTS

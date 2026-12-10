"""nitomatch.core: the pieces every sport shares, and nothing else.

This package is sport-agnostic and imports no sport (nor `nitobad`, the badminton engine),
so it can be imported on its own; a sport profile imports it and registers itself.

    court    CourtSpec, Segment          the geometry of a court
    flight   FlightSpec                  how the object in play flies
    scoring  Score, MatchFormat, play    the tennis-family score state machine, and the
                                         points a match is made of
    sport    Sport, SPORTS, register()   the profiles, by id (`sport()` / `knows()` there)

```
from nitomatch.core import CourtSpec, FlightSpec, Sport, Score
from nitomatch.core.sport import SPORTS, knows, register, sport
```
"""

from __future__ import annotations

from . import court, flight, scoring, sport
from .court import CourtSpec, Segment
from .flight import FlightSpec
from .scoring import (
    DEFAULT_FORMAT,
    POINT_NAMES,
    MatchFormat,
    RallyPoint,
    Score,
    final_score,
    match_from_rallies,
    play,
)
from .sport import SPORTS, Sport, knows, register

__all__ = [
    "DEFAULT_FORMAT",
    "POINT_NAMES",
    "SPORTS",
    "CourtSpec",
    "FlightSpec",
    "MatchFormat",
    "RallyPoint",
    "Score",
    "Segment",
    "Sport",
    "court",
    "final_score",
    "flight",
    "knows",
    "match_from_rallies",
    "play",
    "register",
    "scoring",
    "sport",
]

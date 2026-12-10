"""The sports the engine can analyse: a court, what is followed, and how points are scored.

A sport is a small profile the pipeline asks for by id, instead of testing
`if sport == "badminton"` all over the engine:

    court    the geometry (courts.py): dimensions, net, painted lines
    object   what the tracker follows: a shuttle, a ball
    scoring  which score model applies: "rally21" (scoring.py, badminton) or "tennis"
             (nitomatch.core.scoring: no-ad games, tie-break sets, match tie-break)

The types and the registry are shared with every sport (`nitomatch.core.sport`); this module
holds the badminton profile and re-exports the rest, so the engine keeps calling
`sports.sport(...)`, `sports.SPORTS` and `sports.Sport` without knowing where they live. The
other sports register themselves from their own package (`nitomatch/sports/<sport>/`), which
the registry imports the first time a profile is asked for.

Badminton is the default everywhere, so a job that names no sport is analysed exactly as
before.
"""

from __future__ import annotations

from nitomatch.core.flight import FlightSpec
from nitomatch.core.sport import SPORTS, Sport, knows, register, sport

from .courts import BADMINTON as BADMINTON_COURT

SHUTTLE = FlightSpec(drag_l=4.6)

BADMINTON = Sport(id="badminton", court=BADMINTON_COURT, object="shuttle", scoring="rally21", flight=SHUTTLE)

register(BADMINTON)

DEFAULT = BADMINTON

__all__ = ["BADMINTON", "DEFAULT", "FlightSpec", "SHUTTLE", "SPORTS", "Sport", "knows", "sport"]

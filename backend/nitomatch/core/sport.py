"""The sports the engine can analyse: a court, what is followed, and how points are scored.

A sport is a small profile the pipeline asks for by id, instead of testing
`if sport == "badminton"` all over the engine:

    court    the geometry (core/court.py): dimensions, net, painted lines
    object   what the tracker follows: a shuttle, a ball
    scoring  which score model applies: "rally21" (badminton, nitobad/scoring.py) or
             "tennis" (core/scoring.py: no-ad games, tie-break sets, match tie-break)

Badminton is the default everywhere, so a job that names no sport is analysed exactly as
before. A profile registers itself when its module is imported: the badminton engine does it
in `nitobad.sports`, a sport package in its own `__init__.py`. This module knows no sport and
imports none of them at module level, so `nitomatch.core` imports on its own; the sport
packages are loaded lazily, the first time a profile is asked for. A process that imports the
core alone therefore sees the packages it loads and nothing of badminton: `sport(None)` is
badminton once the engine is imported, which every caller of the pipeline does.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .court import CourtSpec
from .flight import FlightSpec
from .scoring import MatchFormat

DEFAULT_ID = "badminton"


@dataclass(frozen=True)
class Sport:
    """One sport: its court, the object in play and the way a match is scored."""

    id: str
    court: CourtSpec
    object: str  # "shuttle" | "ball": what the tracker looks for
    scoring: str  # "rally21" | "tennis"
    flight: FlightSpec  # how the object flies (drag)
    match: MatchFormat | None = None  # the tennis-family format (None: rally points)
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


class _Registry(Mapping):
    """The profiles registered so far, by id, loaded from the sport packages on first read.

    Read-only and lazy: a plain dict would force this module to import the sport packages
    when it is imported, and they import it back. Reading the registry is what loads them,
    once; `register()` writes to the dict behind it.
    """

    def __getitem__(self, key: str) -> Sport:
        _load_packages()
        return _REGISTRY[key]

    def __iter__(self):
        _load_packages()
        return iter(_REGISTRY)

    def __len__(self) -> int:
        _load_packages()
        return len(_REGISTRY)


# The profiles, by id. Each sport module adds its own when imported.
_REGISTRY: dict[str, Sport] = {}
SPORTS: Mapping[str, Sport] = _Registry()

_LOADED = False


def _load_packages() -> None:
    """Import the sport packages, which register their profiles when imported.

    Lazy on purpose: `nitomatch.core` must import alone (the packages import it back), so
    they are only imported when a profile is actually asked for. The flag is set before the
    imports, so a package reading the registry while it loads does not come back here.
    """
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    from nitomatch.sports import beach_tennis  # noqa: F401  (registers its profiles on import)


def register(profile: Sport) -> None:
    """Add a profile to the registry, replacing the one of the same id (idempotent)."""
    _REGISTRY[profile.id] = profile


def sport(sport_id: str | None) -> Sport:
    """The profile of `sport_id`, badminton when it is empty or missing."""
    if not sport_id:
        sport_id = DEFAULT_ID
    try:
        return SPORTS[sport_id]
    except KeyError:
        raise ValueError(f"unknown sport {sport_id!r} (known: {', '.join(sorted(SPORTS))})") from None


def knows(sport_id: str | None) -> bool:
    return not sport_id or sport_id in SPORTS

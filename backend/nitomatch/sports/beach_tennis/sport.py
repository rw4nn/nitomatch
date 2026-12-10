"""The beach tennis profiles: the ball, and the two nets the rules allow.

The ball is a depressurized one: it barely feels the air (L ~ 49 m, terminal speed ~22 m/s),
which is what makes its flight so different from a shuttle's and why it carries its own
`FlightSpec` instead of borrowing the badminton one.
"""

from __future__ import annotations

from nitomatch.core.flight import FlightSpec
from nitomatch.core.sport import Sport

from .court import BEACH_TENNIS as COURT
from .court import BEACH_TENNIS_MEN as COURT_MEN
from .match import BEACH_TENNIS as MATCH

BALL = FlightSpec(drag_l=49.0)

SPORT = Sport(id="beach_tennis", court=COURT, object="ball", scoring="tennis", flight=BALL, match=MATCH)
SPORT_MEN = Sport(id="beach_tennis_men", court=COURT_MEN, object="ball", scoring="tennis", flight=BALL, match=MATCH)

"""Beach tennis: the profile the shared engine plays when the ball may not bounce.

This is **not** an application of its own, unlike `nitomatch/sports/football/`. Football
brought a pipeline of its own (several cameras fused in one pitch, ten players named once per
match, its own app and routes) because little of the badminton engine fitted it. Beach tennis
is the opposite case: the engine's court calibration, pose, tracking, movement stats, HUD
video, 3D replay and job handling are exactly what the sport needs, and what differs fits in
a profile — a 16 x 8 m court with a taut 1.70 m net, a ball with almost no drag, the rule
that the first ground contact ends the point (the ball is volleyed), and a tennis score.

There is no ball tracker for it yet, which is the other reason not to fork the pipeline: the
ball comes from a track (or from a simulation, as the tests do), so there is no per-sport
pipeline to carry. When a tracker exists, it plugs into the shared ball step.

What the package holds is therefore only what is beach tennis:

    court.py     the court and the lines the ITF rules paint
    match.py     the ITF beach tennis format, and the tennis variant of it
    rally.py     the point rule: where the ball came down decides it
    contacts.py  the rackets on the ball, read from a ball track
    sport.py     the profile itself (the ball, the two nets the rules allow)

Importing the package registers both profiles in `nitomatch.core.sport`, so
`sports.sport("beach_tennis")` resolves without anybody importing this module first.

The hard rule of the package: it imports `nitomatch.core`, numpy and the standard library,
and **never `nitobad`**. The badminton engine imports the core and the core loads this
package, so an import the other way would be the cycle that this layout exists to avoid.
"""

from __future__ import annotations

from nitomatch.core import sport as _sport

from .court import BEACH_TENNIS as COURT
from .court import BEACH_TENNIS_MEN as COURT_MEN
from .match import BEACH_TENNIS as MATCH
from .sport import BALL, SPORT, SPORT_MEN

for _profile in (SPORT, SPORT_MEN):
    _sport.register(_profile)

__all__ = ["BALL", "COURT", "COURT_MEN", "MATCH", "SPORT", "SPORT_MEN"]

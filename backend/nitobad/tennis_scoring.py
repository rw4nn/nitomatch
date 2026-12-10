"""Tennis-family scoring — kept as a re-export of `nitomatch.core.scoring`.

The score state machine is the same for every sport played like tennis, so it lives in the
shared core; this module stays so existing imports (`from nitobad.tennis_scoring import
Score`) keep working until they are moved.
"""

from __future__ import annotations

from nitomatch.core.scoring import (
    DECIDING,
    DEFAULT_FORMAT,
    DEUCE,
    POINT_NAMES,
    MatchFormat,
    Score,
    final_score,
    match_from_rallies,
    play,
)

# beach tennis is the default format of a tennis-family score; tennis plays its last set out
BEACH_TENNIS = DEFAULT_FORMAT
TENNIS = MatchFormat(final_tiebreak=False)

__all__ = [
    "BEACH_TENNIS",
    "DECIDING",
    "DEFAULT_FORMAT",
    "DEUCE",
    "MatchFormat",
    "POINT_NAMES",
    "Score",
    "TENNIS",
    "final_score",
    "match_from_rallies",
    "play",
]

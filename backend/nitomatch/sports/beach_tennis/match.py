"""How a beach tennis match is scored: the tennis state machine with the ITF beach format.

`TENNIS` is the same machine with the deciding set played out instead of a match tie-break;
keeping it here means a second tennis-family sport changes the format and nothing else.
"""

from __future__ import annotations

from nitomatch.core.scoring import MatchFormat

BEACH_TENNIS = MatchFormat()  # 2 tie-break sets, then a 10-point match tie-break
TENNIS = MatchFormat(final_tiebreak=False)  # a deciding set is played out

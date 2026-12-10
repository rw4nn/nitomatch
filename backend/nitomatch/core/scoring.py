"""Score in a tennis-family match: points, games, sets and tie-breaks.

Beach tennis is the format these defaults implement, and tennis or padel are the same state
machine with another `MatchFormat`. The rules are the ITF Rules of Beach Tennis (2026):

  * Rule 6 — a match is the best of 3 sets;
  * Rule 7 — a set is a "tie-break set": 6 games with 2 games of margin, and a tie-break
    game (to 7 points, 2 clear) at 6 games all; at one set all a match tie-break to 10
    points replaces the deciding set;
  * Rule 8a — a standard game is no-ad: 15, 30, 40, and at 40-40 one deciding point;
  * Rule 8b — in a tie-break the first server serves one point, then each side serves two
    points in turn, and the side that served second serves first in the next set;
  * Rule 15 — the receiver serves the next game, and the partners of a doubles team serve
    alternately game after game, until the end of the set.

Badminton's rally-point scoring is NOT this: `nitobad.scoring` decodes a badminton game from
observed rallies. This module is the state machine of a tennis score; a sport profile picks
one or the other and the pipeline never tests `if sport == ...`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol, Sequence

POINT_NAMES = ("0", "15", "30", "40")  # Rule 8a, in the order the points are won
DEUCE = "40-40"
DECIDING = "DECIDING POINT"


@dataclass(frozen=True)
class MatchFormat:
    """How a match is scored. The defaults are beach tennis (ITF 2026)."""

    best_of: int = 3  # odd: sets_to_win = best_of // 2 + 1
    games_per_set: int = 6  # a set is won at this many games ...
    set_margin: int = 2  # ... with this margin
    tiebreak_at: int = 6  # games all: the set ends with a tie-break game
    tiebreak_points: int = 7  # tie-break game: first to this, 2 clear
    final_tiebreak: bool = True  # the deciding set is a match tie-break ...
    final_tiebreak_points: int = 10  # ... to this many points
    no_ad: bool = True  # 40-40 is a deciding point (no advantage)

    def __post_init__(self) -> None:
        if self.best_of < 1 or self.best_of % 2 == 0:
            raise ValueError("best_of must be an odd number of sets")
        if self.games_per_set < 1 or self.set_margin < 1:
            raise ValueError("a set needs at least one game and a margin of one")
        if self.tiebreak_points < 1 or self.final_tiebreak_points < 1:
            raise ValueError("a tie-break needs a positive number of points")

    @property
    def sets_to_win(self) -> int:
        return self.best_of // 2 + 1


# The format the defaults below fall back to: beach tennis (2 tie-break sets, then a 10-point
# match tie-break). A sport with a tennis score names its own, so this one is only the default.
DEFAULT_FORMAT = MatchFormat()


@dataclass(frozen=True)
class Score:
    """Where a match stands.

    `points` are the points of the game in play, `games` the games of the set in play.
    `last_set` holds the games of the set that just finished (the HUD shows "6-4 2-1"),
    `sets` the sets won by each side. `tiebreak` marks the game in play as a tie-break,
    `match_tiebreak` the deciding match tie-break that replaces the last set.
    """

    points: tuple[int, int] = (0, 0)
    games: tuple[int, int] = (0, 0)
    sets: tuple[int, int] = (0, 0)
    last_set: tuple[int, int] | None = None
    server: int = 0
    tiebreak: bool = False
    match_tiebreak: bool = False
    tb_first_server: int | None = None  # who served the first point of the tie-break in play
    over: bool = False

    # ------------------------------------------------------------------ playing
    def point(self, winner: int, fmt: MatchFormat | None = None) -> "Score":
        """The score after `winner` (0 or 1) wins the point in play."""
        fmt = fmt or DEFAULT_FORMAT
        if self.over:
            raise ValueError("the match is over")
        if winner not in (0, 1):
            raise ValueError(f"winner must be 0 or 1, not {winner!r}")
        points = list(self.points)
        points[winner] += 1
        is_tb = self.tiebreak or self.match_tiebreak
        if not _game_won(points, self.tiebreak, self.match_tiebreak, fmt):
            # a tie-break changes server every two points, a normal game only at its end
            if is_tb:
                first = self.tb_first_server if self.tb_first_server is not None else self.server
                server = _tb_server(sum(points), first)
            else:
                server = self.server
            return replace(self, points=(points[0], points[1]), server=server)
        return self._game(winner, points, fmt)

    def _game(self, winner: int, points: list[int], fmt: MatchFormat) -> "Score":
        """A game has been won: count it, then see about the set and the match."""
        if self.tiebreak or self.match_tiebreak:
            games = list(self.games)
            games[winner] += 1  # the set is won 7-6
            return self._set(winner, fmt, games)
        games = list(self.games)
        games[winner] += 1
        if games[winner] >= fmt.games_per_set and games[winner] - games[1 - winner] >= fmt.set_margin:
            return self._set(winner, fmt, games)
        tiebreak = games[0] == games[1] == fmt.tiebreak_at
        server = 1 - self.server  # Rule 15: the receiver serves next
        return replace(
            self,
            points=(0, 0),
            games=(games[0], games[1]),
            tiebreak=tiebreak,
            server=server,
            tb_first_server=server if tiebreak else None,
        )

    def _set(self, winner: int, fmt: MatchFormat, games: list[int]) -> "Score":
        """A set (or the match tie-break that replaces one) is won."""
        sets = list(self.sets)
        sets[winner] += 1
        finished = (games[0], games[1])
        if sets[winner] >= fmt.sets_to_win:
            return replace(
                self,
                points=(0, 0),
                games=(0, 0),
                sets=(sets[0], sets[1]),
                last_set=finished,
                tiebreak=False,
                match_tiebreak=False,
                tb_first_server=None,
                over=True,
            )
        deciding = fmt.final_tiebreak and sets[0] + sets[1] + 1 == fmt.best_of
        # Rule 8b: whoever served second in the tie-break serves first in the next set
        base = (
            self.tb_first_server
            if (self.tiebreak or self.match_tiebreak) and self.tb_first_server is not None
            else self.server
        )
        server = 1 - base
        return replace(
            self,
            points=(0, 0),
            games=(0, 0),
            sets=(sets[0], sets[1]),
            last_set=finished,
            tiebreak=False,
            match_tiebreak=deciding,
            server=server,
            tb_first_server=server if deciding else None,
        )

    # ------------------------------------------------------------------ reading
    def game_points(self, fmt: MatchFormat | None = None) -> str:
        """The score of the game in play: '30-15', 'DECIDING POINT', '4-2' in a tie-break."""
        fmt = fmt or DEFAULT_FORMAT
        a, b = self.points
        if self.tiebreak or self.match_tiebreak:
            return f"{a}-{b}"
        if fmt.no_ad and a >= 3 and b >= 3:
            return DECIDING
        na = POINT_NAMES[min(a, 3)]
        nb = POINT_NAMES[min(b, 3)]
        if a == b == 3:
            return DEUCE
        return f"{na}-{nb}"

    def label(self, fmt: MatchFormat | None = None) -> dict:
        """Everything the HUD needs, in one small dict."""
        return {
            "points": self.game_points(fmt),
            "games": list(self.games),
            "sets": list(self.sets),
            "last_set": list(self.last_set) if self.last_set else None,
            "server": self.server,
            "tiebreak": self.tiebreak,
            "match_tiebreak": self.match_tiebreak,
            "over": self.over,
        }


def _game_won(points: list[int], tiebreak: bool, match_tiebreak: bool, fmt: MatchFormat) -> bool:
    a, b = points
    if tiebreak or match_tiebreak:
        target = fmt.final_tiebreak_points if match_tiebreak else fmt.tiebreak_points
        return max(a, b) >= target and abs(a - b) >= 2
    if fmt.no_ad and a >= 3 and b >= 3:
        return max(a, b) >= 4  # 40-40: the deciding point ends the game
    return max(a, b) >= 4 and abs(a - b) >= 2


def _tb_server(points_played: int, first_server: int) -> int:
    """Who serves the point after `points_played` points of a tie-break: the first server
    serves one point, then each side serves two in turn (Rule 8b)."""
    k = points_played + 1  # 1-based index of the point about to be played
    if k == 1:
        return first_server
    return first_server if ((k - 2) // 2) % 2 == 1 else 1 - first_server


def play(winners, fmt: MatchFormat | None = None, start: Score | None = None) -> list[Score]:
    """The score after each point, from the sequence of points won (0 / 1 per point).

    Raises ValueError when a point is played after the match is over: a video that keeps
    playing past the end says the score was decoded wrongly, and silence would hide it.
    """
    fmt = fmt or DEFAULT_FORMAT
    score = start or Score()
    out = [score]
    for w in winners:
        score = score.point(int(w), fmt)
        out.append(score)
    return out


def final_score(winners, fmt: MatchFormat | None = None, start: Score | None = None) -> Score:
    return play(winners, fmt, start)[-1]


class RallyPoint(Protocol):
    """What `match_from_rallies` needs of a point: which side won it, or -1 for nobody.

    Badminton rallies (`nitobad.events.Rally`) and the points a sport reads from its own
    contacts both answer it, which is why this function can live in the shared core.
    """

    winner_side: int


def match_from_rallies(rallies: Sequence[RallyPoint], fmt: MatchFormat, start: Score | None = None) -> list[Score]:
    """The score of a tennis-family match, point by point, from the rallies that decided a
    winner. A rally the video could not decide (`winner_side` < 0) is skipped: it is not a
    point, and the score of the points around it does not move.

    Badminton scores differently (rally points to 21, decoded together with the service
    courts by scoring.decode); this is the tennis-family path, where each rally is one point
    and the rules of the game chain them into games, sets and the match.
    """
    winners = [r.winner_side for r in rallies if r.winner_side in (0, 1)]
    return play(winners, fmt, start)

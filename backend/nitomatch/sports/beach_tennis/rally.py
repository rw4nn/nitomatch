"""Points in a sport where the ball may not bounce: beach tennis.

The ball is struck out of the air; the first contact with the ground ends the point
(ITF Rules of Beach Tennis 2026, Rule 24b: the ball hits the ground on your side; Rule 24c:
your return hits the ground outside the court). There is therefore **no bounce phase** to
model: a ground contact *is* the landing, exactly as a shuttle landing is in badminton. That
is why beach tennis is closer to badminton than to tennis on the rally side, and only the
ball, the court and the score differ.

What this module decides, from contacts and a landing:
  * the ball lands inside the opponent's court            -> the last hitter wins the point;
  * it lands outside the court                             -> the last hitter loses it;
  * it does not cross the net, or comes down on the
    hitter's own side (the tape, a mishit)                 -> the last hitter loses it.

A serve is judged by the same rule as any other shot: beach tennis has no service box
(Rule 1 and Appendix I: four boundary lines only), so `in` means inside the 16 x 8 m
rectangle in doubles, the 4.5 m strip in singles.

The contacts and the landing come from the ball track and the 3D camera (the same fitted
flight as the shuttle uses, with the ball's own drag); this module is the rule on top of
them, so it can be tested without a video.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nitomatch.core.court import CourtSpec

# Two contacts further apart than this are not the same point. A beach tennis rally is
# short and fast (the ball is volleyed), so this only splits genuinely different points.
HIT_GAP_S = 4.0

# Reasons a point ended, as the HUD says them.
WINNER = "winner"  # the last shot landed in the opponent's court
OUT = "out"  # the last shot landed outside it
NET = "net"  # the last shot did not cross the net
UNDECIDED = "undecided"  # no landing was seen or could be extrapolated


@dataclass
class Point:
    """One point of the match: the contacts that made it and how it ended."""

    index: int
    start: int  # first contact frame
    end: int  # last contact, or the landing, frame
    hits: list[int] = field(default_factory=list)  # contact frames, in order
    hitter_side: int = -1  # side of the last contact
    landing: tuple[float, float] | None = None  # court metres
    in_court: bool | None = None
    winner_side: int = -1
    reason: str = UNDECIDED

    def to_json(self, fps: float) -> dict:
        return {
            "index": self.index,
            "start_t": round(self.start / fps, 2),
            "end_t": round(self.end / fps, 2),
            "shots": len(self.hits),
            "hitter_side": self.hitter_side,
            "winner_side": self.winner_side,
            "reason": self.reason,
            "landing": None if self.landing is None else [round(v, 2) for v in self.landing],
            "landing_in": self.in_court,
        }


def decide(
    landing, hitter_side: int, spec: CourtSpec, crossed_net: bool = True, singles: bool = False
) -> tuple[int, str]:
    """Who won the point the last shot of side `hitter_side` ended: (winner, reason).

    `landing` is a court point in metres, `crossed_net` False when the ball never reached
    the other side (net, or a mishit that came back down on the hitter's own side).
    """
    if hitter_side not in (0, 1):
        raise ValueError(f"hitter_side must be 0 or 1, not {hitter_side!r}")
    own_side = spec.side_of(landing[1])
    if not crossed_net or own_side == hitter_side:
        return 1 - hitter_side, NET
    if spec.inside(landing, margin=0.0, singles=singles):
        return hitter_side, WINNER
    return 1 - hitter_side, OUT


def from_contacts(
    hits: list[tuple[int, int]], spec: CourtSpec, landings=(), fps: float = 30.0, singles: bool = False
) -> list[Point]:
    """The points of a video, from its contacts and where each ball came down.

    `hits` are (frame, side) contacts in time order. `landings` are the ends of the flights,
    each (frame, court point) or (frame, court point, crossed_net): the landing that follows
    the last contact of a point belongs to it, and a point whose landing was neither seen nor
    extrapolated stays `undecided` rather than guessed.
    """
    if not hits:
        return []
    gap = int(round(HIT_GAP_S * fps))
    groups: list[list[tuple[int, int]]] = [[hits[0]]]
    for prev, cur in zip(hits, hits[1:]):
        if cur[0] - prev[0] > gap:
            groups.append([cur])
        else:
            groups[-1].append(cur)

    ends = sorted(landings, key=lambda e: e[0])

    points = []
    for k, group in enumerate(groups):
        frames = [f for f, _ in group]
        p = Point(index=k, start=frames[0], end=frames[-1], hits=frames, hitter_side=group[-1][1])
        stop = groups[k + 1][0][0] if k + 1 < len(groups) else float("inf")
        for end in ends:
            if frames[-1] < end[0] < stop:
                crossed = bool(end[2]) if len(end) > 2 else True
                p.end = int(end[0])
                p.landing = (float(end[1][0]), float(end[1][1]))
                p.winner_side, p.reason = decide(p.landing, p.hitter_side, spec, crossed, singles)
                p.in_court = spec.inside(p.landing, singles=singles)
                break
        points.append(p)
    return points


def winners(points: list[Point]) -> list[int]:
    """The winner of each decided point, in order: what a tennis-family score consumes."""
    return [p.winner_side for p in points if p.winner_side in (0, 1)]


def score_arrays(points: list[Point], scores, n_frames: int) -> dict:
    """Per-frame score, in the shape the HUD draws: points of the game, games of the set,
    sets won, who serves.

    `scores` is what `nitomatch.core.scoring.play` returns for these points: one state
    before the first point, one after each of them. During a point the score is the one that
    point started from; once it is over, the screen shows the score it produced.
    """
    n = max(0, int(n_frames))
    out = {
        "match": np.zeros((n, 6), np.int16),  # points A/B, games A/B, sets A/B
        "server": np.zeros(n, np.int8),
        "tiebreak": np.zeros(n, bool),
        "over": np.zeros(n, bool),
    }
    if n == 0 or not scores:
        return out
    ends = np.array([p.end for p in points], dtype=np.int64)
    frames = np.arange(n)
    # how many points are finished at each frame = the index of the score in play
    idx = np.searchsorted(ends, frames, side="right") if len(ends) else np.zeros(n, np.int64)
    for k in np.unique(idx):
        s = scores[min(int(k), len(scores) - 1)]
        m = idx == k
        out["match"][m] = (*s.points, *s.games, *s.sets)
        out["server"][m] = s.server
        out["tiebreak"][m] = bool(s.tiebreak or s.match_tiebreak)
        out["over"][m] = bool(s.over)
    return out

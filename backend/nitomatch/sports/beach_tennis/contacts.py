"""Contacts between a racket and the ball, read from a ball track.

The physics does the work. Between two contacts the ball only feels gravity and air drag,
and a beach tennis ball barely feels the air at all (L ~ 49 m, see `sport.BALL`): its image
speed goes on almost unchanged, so **a change of speed that free flight cannot explain is a
racket (or the sand)**. Each candidate is then given to the player whose feet it is nearest,
within a racket's reach, and two contacts of the same side in a row mean one of them was not
a contact (the ball was not touched twice by the same side).

This is the same idea as the shuttle's contact detector of the badminton engine, without the
badminton odds and ends: no service setup, no shot taxonomy, no rebound. It takes a track and
the players, so it can be tested on a synthetic flight — which is what the tests do, until a
real ball track exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# A change of image speed (in px/frame of a 1080p image) that the air cannot explain. The
# ball loses almost nothing to the air; the shuttle loses most of its speed, which is why
# the shuttle detector compares against its drag instead of using a flat threshold.
CONTACT_PX = 1.8
# Frames over which an image direction is measured (~0.1 s, as in events.py).
DIRECTION_S = 0.1
# Racket reach, in player heights, measured from the feet: a smash is taken 2.5 m up for a
# 1.7 m player, a low volley a metre to the side.
REACH_HEIGHTS = 1.5
MIN_GAP_S = 0.25  # two contacts of one rally are never closer than this
PLAYER_HEIGHT_M = 1.7  # to turn a body height in pixels into a scale


@dataclass
class Body:
    """A player, as the detector needs it: where the feet are, how tall the player looks."""

    pid: int
    side: int
    foot: np.ndarray  # (n, 2) image pixels, NaN when the player was not tracked
    height_px: np.ndarray  # (n,) pixels, NaN when unknown

    def at(self, frame: int) -> tuple[np.ndarray, float] | None:
        """Foot point and height at `frame`, or None when the player was not seen."""
        if not (0 <= frame < len(self.foot)):
            return None
        foot, height = self.foot[frame], float(self.height_px[frame])
        if not np.all(np.isfinite(foot)) or not np.isfinite(height) or height <= 0:
            return None
        return foot, height


@dataclass
class Contact:
    """One racket on the ball."""

    frame: int
    pid: int
    side: int
    strength: float  # px/frame of speed change, at 1080p
    distance: float  # px from the player's feet, at 1080p

    def to_json(self, fps: float) -> dict:
        return {
            "frame": self.frame,
            "t": round(self.frame / fps, 2),
            "pid": self.pid,
            "side": self.side,
            "strength": round(self.strength, 1),
            "distance": round(self.distance, 1),
        }


def clean(track: np.ndarray, fps: float, max_step_fraction: float = 0.06) -> tuple[np.ndarray, np.ndarray]:
    """Drop detections that teleport from their neighbours: a ball cannot jump, a bad
    detection does. Positions stay NaN where nothing was seen."""
    raw = np.asarray(track, dtype=np.float64)
    xy = raw[:, :2].copy()
    vis = raw[:, 2] > 0
    span = max(1.0, float(np.ptp(xy[vis], axis=0).max()) if vis.any() else 1.0)
    step = max_step_fraction * span * max(1.0, fps / 30.0)
    for f in np.nonzero(vis)[0]:
        gaps = [np.linalg.norm(xy[f] - xy[g]) for g in (f - 1, f + 1) if 0 <= g < len(xy) and vis[g]]
        if gaps and min(gaps) > step:
            vis[f] = False
    xy[~vis] = np.nan
    return xy, vis


def _residual(xy: np.ndarray, vis: np.ndarray, k: int) -> np.ndarray:
    """|observed - predicted| at each frame, the prediction being a quadratic through the
    2k frames before it. A ball in flight follows such a curve (perspective included), so a
    large residual is a change of trajectory the air cannot produce: a racket, or the sand."""
    n = len(xy)
    r = np.full(n, np.nan)
    for f in range(2 * k, n):
        idx = [g for g in range(f - 2 * k, f) if vis[g]]
        if len(idx) < k or not vis[f]:
            continue
        t = np.asarray(idx, dtype=np.float64) - f
        A = np.stack([np.ones_like(t), t, t * t], axis=1)
        coef, *_ = np.linalg.lstsq(A, xy[idx], rcond=None)
        r[f] = float(np.linalg.norm(xy[f] - coef[0]))
    return r


def detect_contacts(
    track: np.ndarray,
    bodies: list[Body],
    fps: float,
    contact_px: float = CONTACT_PX,
    reach_heights: float = REACH_HEIGHTS,
    min_gap_s: float = MIN_GAP_S,
) -> list[Contact]:
    """Every racket that touched the ball, in time order, with the player who played it.

    A change of speed nobody on the court can explain (the sand, a player standing under the
    ball, a bad detection) is dropped rather than attributed: no contact is better than a
    wrong one, because the rally rule reads the side of the last contact.
    """
    xy, vis = clean(track, fps)
    k = max(2, int(round(DIRECTION_S * fps)))
    delta = _residual(xy, vis, k)
    px = _pixel_scale(bodies)

    candidates = []
    for f in range(len(delta)):
        d = delta[f]
        if not np.isfinite(d) or d < contact_px * px:
            continue
        # a local maximum only: the same contact lasts a few frames
        around = [delta[g] for g in range(max(0, f - k), min(len(delta), f + k + 1)) if np.isfinite(delta[g])]
        if d < max(around):
            continue
        near = _nearest_body(bodies, f, xy[f], reach_heights)
        if near is None:
            continue
        pid, side, dist = near
        candidates.append(Contact(frame=f, pid=pid, side=side, strength=d / px, distance=dist / px))

    return _alternate(candidates, fps, min_gap_s)


def _pixel_scale(bodies: list[Body]) -> float:
    """Pixels per pixel of a 1080p image: the thresholds are written for 1080p."""
    heights = [float(np.nanmedian(b.height_px)) for b in bodies if np.isfinite(b.height_px).any()]
    if not heights:
        return 1.0
    # a player is about 1.7 m for 250 px in a 1080p frame wide enough to hold a court
    return max(0.5, float(np.median(heights)) / 250.0)


def _nearest_body(
    bodies: list[Body], frame: int, ball: np.ndarray, reach_heights: float
) -> tuple[int, int, float] | None:
    """The player whose racket can have reached the ball at `frame`, nearest first.

    The distance is measured to the player's body — the axis from the feet to the top of the
    racket's reach above the head — not to the feet alone: a ball at head height is right
    next to the player, while a ball two courts away is not close to a player merely because
    it is low. Both the distance and the reach are in pixels, so the test is independent of
    the resolution of the video.
    """
    best = None
    for b in bodies:
        seen = b.at(frame)
        if seen is None:
            continue
        foot, height = seen
        top = foot + np.array([0.0, -reach_heights * height])
        d = _point_segment_distance(ball, foot, top)
        if d <= 0.8 * height and (best is None or d < best[2]):
            best = (b.pid, b.side, d)
    return best


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom < 1e-9 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _alternate(contacts: list[Contact], fps: float, min_gap_s: float) -> list[Contact]:
    """Two contacts of the same side in a row cannot both be contacts: keep the stronger,
    unless they are far apart in time, in which case the ball was only touched once and the
    weaker one was sand or noise anyway. A ball cannot be played twice by one side without
    the other side touching it in between."""
    out: list[Contact] = []
    for c in contacts:
        if out and c.frame - out[-1].frame < min_gap_s * fps:
            continue  # the same contact, seen twice
        if out and c.side == out[-1].side:
            if c.strength > out[-1].strength:
                out[-1] = c
            continue
        out.append(c)
    return out


def bodies_from_analysis(analysis) -> list[Body]:
    """The players of an analysis, in the shape the detector wants.

    `analysis.players` holds image foot points and a per-frame height in pixels, which is
    exactly what a contact needs to be attributed (see analysis.PlayerTrack)."""
    bodies = []
    for p in analysis.players:
        foot = getattr(p, "foot_img", None)
        height = getattr(p, "height_px", None)
        if foot is None or height is None:
            continue
        bodies.append(
            Body(
                pid=p.pid,
                side=p.side,
                foot=np.asarray(foot, dtype=np.float64),
                height_px=np.asarray(height, dtype=np.float64),
            )
        )
    return bodies

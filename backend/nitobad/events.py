"""Rally understanding from the shuttle trajectory: hits, rallies, landings,
points, score, shuttle speed and stroke type.

Everything here is rule based and explainable on purpose (see knowledge/):
  * a hit = sharp change of the shuttle's image direction while the shuttle
    is within racket reach of a player; consecutive hits must alternate sides.
    Between two contacts a shuttle only feels gravity and air drag: a change of
    speed they cannot explain (several g) is a contact, the top of a lob is not;
  * a rally = consecutive hits less than ~2.6 s apart; it ends when the
    shuttle lands or disappears;
  * the landing is the first touch of the floor: a contact where the shuttle
    loses its speed and stays down (a hard smash then slides on, often across
    a line), else the place where it comes to rest. That point lies on the
    floor, so the court homography gives its exact court position: in / out /
    net decides who wins the point;
  * shuttle speed: a shuttlecock has a terminal velocity of ~6.8 m/s, so its
    horizontal motion follows x(t) = L ln(1 + v0 t / L), L = vt^2/g ~ 4.6 m.
    From the distance d covered in time t we get v0 = L (e^(d/L) - 1) / t;
  * stroke type: hitter zone, contact height (vs. the hitter's keypoints),
    direction after contact, depth reached and speed; then how it was played
    (forehand / backhand / around the head for the player's racket hand,
    straight / middle / cross, contact height against the net tape, jump) and
    the finer names read from the flight (half smash, slices, spinning net shot);
  * with a 3D camera (camera.py), every flight between two hits is fitted
    with a drag + gravity model (trajectory.py): this gives the landing point
    of the last shot even when the landing is not visible, the height over
    the net, the apex and the true initial speed and elevation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from .rally import Point

from .analysis import Analysis
from .camera import Camera
from .court import COURT_LENGTH, COURT_WIDTH, NET_Y, SINGLES_INSET
from .detect import L_ANK, L_HIP, L_SHO, NOSE, R_ANK, R_HIP, R_SHO
from .scoring import Candidate, decode, game_over
from . import tennis_scoring
from .tennis_scoring import MatchFormat, Score
from .trajectory import CONTACT_Z, Flight, FlightFitter, simulate

L_WR, R_WR = 9, 10  # COCO wrists

DRAG_L = 4.6  # m, vt^2 / g for a feather/nylon shuttle (vt ~ 6.7 m/s)
# The six families of shots (a clear is a high lob, a net shot or a block a soft drop...):
# what the smash radar and the smash speeds count.
KIND = {
    "serve_short": "serve_short",
    "serve_long": "serve_long",
    "serve": "serve",
    "smash": "smash",
    "net_kill": "smash",
    "drop": "drop",
    "net_shot": "drop",
    "block": "drop",
    "lift": "lift",
    "clear": "lift",
    "drive": "drive",
    "push": "drive",
}
# What the app shows: the stroke the rules found (`Hit.shot`, which the coaching reasons on),
# renamed when a finer reading of it (`Hit.variant`) is a shot of its own for players.
VARIANT_LABEL = {
    ("smash", "half"): "half_smash",
    ("drop", "slice"): "slice",
    ("drop", "reverse_slice"): "reverse_slice",
    ("net_shot", "spin"): "net_spin",
}
# ... and back: the stroke and the reading a name shown stands for (a correction of the owner gives the name)
LABEL_SHOT = {label: pair for pair, label in VARIANT_LABEL.items()}
# the names the owner can give a shot (the app's list)
SHOT_NAMES = (
    "serve_short",
    "serve_long",
    "smash",
    "half_smash",
    "net_kill",
    "clear",
    "drop",
    "slice",
    "reverse_slice",
    "drive",
    "push",
    "block",
    "lift",
    "net_shot",
    "net_spin",
)
SMASH_KMH = 140  # an overhead shot leaving the racket faster than this is a smash
HALF_SMASH_KMH = 150  # a smash slower than this, or than HALF_SMASH_SHARE of the hitter's best, is a half smash
HALF_SMASH_SHARE = 0.7
STRAIGHT_M = 1.3  # a shot that moves less than this across the court is straight
CROSS_M = 2.4  # one that moves more than this, or ends on a side of the court, is cross-court
MIDDLE_M = 0.8  # ... unless it ends this close to the centre line: played to the middle
TAPE_M = 1.5  # contact above this is above the net tape (1.524 m at the centre)
SPIN_NET_M = 1.3  # a straight net shot that falls this close to the net is played tight: a spinning net shot
DEPTH_SLACK_M = 0.8  # how far in front of or behind the body a racket meets the shuttle (see _lateral)
MAX_RALLY_GAP_S = 2.6
REACH = 0.55  # racket reach, in player heights, around the player's bbox
MIN_HIT_GAP_S = 0.3
MAX_SHUTTLE_KMH = 350  # above this the estimate is a timing / position error
SERVE_Z = (1.0, 0.25)  # m: the whole shuttle must be below 1.15 m at the serve
MIN_SERVE_GAP_S = 4.0  # a new rally never starts (serve) sooner than this after a point
MIN_POINT_GAP_S = 5.0  # two points are never given less than this apart
GAME_BREAK_S = 30.0  # between two games players rest and change ends: no play this soon after
SINGLES_SETUP_DEPTH_M = (1.2, 5.6)  # from the net: a singles receiver waits in the middle of his court
SINGLES_SETUP_STILL_S = 1.0  # both players still this long before a singles serve
CENTRE_DOUBT_M = 0.2  # a player this close to the centre line may be in either service court
LONELY_SINGLES_SETUP_P = 0.9  # a singles setup with no shuttle seen after it is a point this often
LATE_FIRST_HIT_S = 1.2  # a first hit seen later than this after a singles serve says nothing of the server
NEAR_NET_M = 0.6  # a shuttle at rest this close to the net line: which side it fell is unclear
GRAVITY = 9.81
PLAYER_HEIGHT_M = 1.7  # to turn a player's height on the image into a scale (px per metre)
CONTACT_G = 3.0  # a change of speed that free flight cannot explain: racket or floor (see _contact_strength)
CARRY_M = 3.5  # a shuttle that would come down further than this past the net carries to the mid / rear court
RACKET_REACH_M = 1.4  # how far from his feet (on the floor plan) a player's racket gets


@dataclass
class Hit:
    frame: int
    pid: int
    side: int
    score: float
    shot: str = ""
    speed_kmh: float = 0.0
    contact: str = ""  # overhead | body | low
    direction: str = ""  # up | flat | down
    hitter_depth: float = 0.0  # m from the net
    target_depth: float = -1.0
    serve: bool = False
    inferred: bool = False  # not seen: deduced from the alternation of sides
    # from the 3D flight fit (when reliable)
    flight_ok: bool = False
    contact_z: float = -1.0  # m, height of the shuttle at contact
    apex_m: float = -1.0  # m, highest point of the flight
    net_clear_m: float | None = None  # m above the net tape when crossing it
    elevation_deg: float | None = None
    # how it was played (empty when the picture does not tell)
    variant: str = ""  # half (smash) | slice | reverse_slice (drop) | spin (net shot)
    stroke: str = ""  # forehand | backhand | around_head: the side of the body it was taken on
    course: str = ""  # straight | middle | cross: where it was sent, across the court
    height: str = ""  # high | mid | low | very_low: contact height against the net tape
    jump_m: float = 0.0  # how high the hitter's feet were off the floor (overhead strokes)
    reviewed: bool = False  # its name or its player comes from the owner (hit_overrides), not from the rules

    @property
    def kind(self) -> str:
        return KIND.get(self.shot, self.shot)

    @property
    def label(self) -> str:
        return VARIANT_LABEL.get((self.shot, self.variant), self.shot)

    def to_json(self, fps: float) -> dict:
        d = asdict(self)
        d["shot"], d["detail"] = self.label, self.shot  # the name shown, and the stroke the rules reason on
        d["jump_m"] = round(self.jump_m, 2)
        d["t"] = round(self.frame / fps, 2)
        for k in ("contact_z", "apex_m", "net_clear_m", "elevation_deg"):
            if d[k] is not None:
                d[k] = round(d[k], 2)
        d["score"] = round(self.score, 2)
        d["speed_kmh"] = round(self.speed_kmh, 1)
        d["hitter_depth"] = round(self.hitter_depth, 2)
        d["target_depth"] = round(self.target_depth, 2)
        return d


@dataclass
class Rally:
    index: int
    start: int
    end: int
    hits: list[Hit] = field(default_factory=list)
    landing_frame: int = -1
    landing_court: tuple[float, float] | None = None
    landing_in: bool | None = None
    winner_side: int = -1
    reason: str = ""  # winner | out | net | serve (next server) | undetermined | cut | manual
    score_after: tuple[int, int] = (0, 0)
    confident: bool = True
    landing_source: str = ""  # seen | 3d | serve (decided by the next serve) | "" (unknown)
    auto_winner: int = -1  # what the detection said before a manual correction
    auto_reason: str = ""
    floor_seen: bool = False  # the landing is the first touch of the floor (not where the shuttle came to rest)
    server_side: int = -1  # who served, from the rules (winner of the previous point)
    setup_seen: bool = False  # a point whose shuttle was never seen, only the serve setup

    def to_json(self, fps: float) -> dict:
        return {
            "index": self.index,
            "key": str(self.start),
            "start_t": round(self.start / fps, 2),
            "end_t": round(self.end / fps, 2),
            "duration_s": round((self.end - self.start) / fps, 2),
            "shots": len(self.hits),
            "winner_side": self.winner_side,
            "auto_winner_side": self.auto_winner,  # what the detection said, under a manual correction
            "reason": self.reason,
            "confident": self.confident,
            "landing": None if self.landing_court is None else [round(v, 2) for v in self.landing_court],
            "landing_in": self.landing_in,
            "landing_t": round(self.landing_frame / fps, 2) if self.landing_frame >= 0 else None,
            "landing_source": self.landing_source,
            "score_after": list(self.score_after),
            "hits": [h.to_json(fps) for h in self.hits],
        }


# -------------------------------------------------------------- shuttle track
def clean_shuttle(raw: np.ndarray, width: int, height: int, fps: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Drop isolated / teleporting detections and fill tiny gaps (~0.1 s)."""
    n = len(raw)
    short = max(3, int(round(0.1 * fps)))
    xy = raw[:, :2].astype(np.float64).copy()
    vis = raw[:, 2] > 0
    max_step = 0.12 * max(width, height)
    bad = np.zeros(n, bool)
    for i in range(n):
        if not vis[i]:
            continue
        dp = np.linalg.norm(xy[i] - xy[i - 1]) if i > 0 and vis[i - 1] else np.inf
        dn = np.linalg.norm(xy[i] - xy[i + 1]) if i < n - 1 and vis[i + 1] else np.inf
        if min(dp, dn) > max_step:
            bad[i] = True
    vis &= ~bad
    # remove runs shorter than 3 frames
    i = 0
    while i < n:
        if not vis[i]:
            i += 1
            continue
        j = i
        while j < n and vis[j]:
            j += 1
        if j - i < short:
            vis[i:j] = False
        i = j
    # fill gaps of up to 3 frames
    i = 0
    while i < n:
        if vis[i]:
            i += 1
            continue
        j = i
        while j < n and not vis[j]:
            j += 1
        if 0 < i and j < n and j - i <= short:
            for k in range(i, j):
                a = (k - i + 1) / (j - i + 1)
                xy[k] = xy[i - 1] * (1 - a) + xy[j] * a
            vis[i:j] = True
        i = j
    xy[~vis] = np.nan
    return xy, vis


def shuttle_speed(v0: float, t: float) -> float:
    """Horizontal speed (m/s) t seconds after leaving the racket at v0 (quadratic drag)."""
    return v0 / (1 + v0 * t / DRAG_L)


def initial_speed(dist_m: float, dt: float) -> float:
    if dt <= 0 or dist_m <= 0:
        return 0.0
    return DRAG_L * (np.exp(min(dist_m, 30) / DRAG_L) - 1) / dt


# ----------------------------------------------------------------- analyser
class EventAnalyzer:
    def __init__(
        self,
        analysis: Analysis,
        shuttle_raw: np.ndarray,
        score_start=(0, 0),
        overrides: dict | None = None,
        camera: Camera | None = None,
        score_final: tuple[int, int] | None = None,
        score_sequence: list | None = None,
        hit_overrides: dict | None = None,
        handed: dict | None = None,
        drag_l: float = DRAG_L,
    ):
        self.a = analysis
        # racket hand chosen by the user for some players: {pid: "left" | "right"}
        self.chosen_hands = {int(k): v for k, v in (handed or {}).items() if v in ("left", "right")}
        self.cam = camera
        self.fitter = FlightFitter(camera, analysis.fps, drag_l) if camera is not None else None
        self.flights: dict[int, Flight] = {}  # hit frame -> fitted flight
        self._contacts: dict[int, str] = {}
        self._feat: dict[int, dict] = {}  # hit frame -> shot features measured on its plane
        self._opts: dict[int, dict] = {}  # hit frame -> {side: (pid, cost)} players within reach
        self.fps = analysis.fps
        self.n = analysis.n_frames
        raw = shuttle_raw[: self.n]
        if len(raw) < self.n:
            raw = np.concatenate([raw, np.zeros((self.n - len(raw), 3))])
        self.raw = raw
        self.xy, self.vis = clean_shuttle(raw, analysis.width, analysis.height, self.fps)
        # Image speeds are compared in pixels per frame of a 1080p, 30 fps video, and
        # short windows are durations, so the rules do not depend on the resolution
        # or the frame rate of the video (they were tuned on 1080p30).
        self.vs = (1080.0 / analysis.height) * (self.fps / 30.0)  # px/frame -> 1080p30 px/frame
        self.k = max(3, int(round(0.1 * self.fps)))  # frames over which a direction is measured
        self.rest_n = max(4, int(round(0.12 * self.fps)))  # frames that show a shuttle at rest
        self.score_start = tuple(int(v) for v in score_start)
        self.score_final = tuple(int(v) for v in score_final) if score_final else None
        self.score_sequence = [tuple(int(v) for v in sc) for sc in (score_sequence or [])] or None
        # {str(rally start frame): winner side (0, 1) or -1 for "no point"}
        self.overrides = {str(k): int(v) for k, v in (overrides or {}).items()}
        # {str(hit frame): {"shot": name shown, "pid": player}}: what the owner says of a shot (see _review)
        self.hit_overrides = {str(k): dict(v) for k, v in (hit_overrides or {}).items() if v}
        # image direction pointing from side A towards side B (court long axis)
        ca = analysis.court.to_image(np.array([COURT_WIDTH / 2, NET_Y - 3.0]))
        cb = analysis.court.to_image(np.array([COURT_WIDTH / 2, NET_Y + 3.0]))
        self.toward_b = (cb - ca) / max(np.linalg.norm(cb - ca), 1e-6)
        self.foreign_frames = self._drop_foreign_shuttles()
        # is court +x the right-hand side of a side-A player facing the net? (the
        # corners can be clicked in either direction; the image is a view from above)
        p0, pf, pr = analysis.court.to_image(np.array([[3.05, 3.0], [3.05, 4.0], [4.05, 3.0]]))
        fwd = pf - p0
        self.x_right_a = bool(np.dot(pr - p0, np.array([-fwd[1], fwd[0]])) > 0)
        self.handed: dict[int, str] = {}  # pid -> "right" | "left" (racket hand, see _handedness)
        self.decoded = None

    # ------------------------------------------------------ other courts
    def _tracklets(self) -> list[np.ndarray]:
        """Continuous pieces of the shuttle track (small jumps, gaps under ~0.1 s)."""
        step = 0.08 * self.a.height * 30.0 / self.fps  # max image move per frame
        gap = max(3, int(round(0.1 * self.fps)))
        out, cur = [], []
        for f in np.nonzero(self.vis)[0]:
            if cur and f - cur[-1] <= gap and np.linalg.norm(self.xy[f] - self.xy[cur[-1]]) <= step * (f - cur[-1]):
                cur.append(f)
            else:
                if cur:
                    out.append(np.array(cur))
                cur = [f]
        if cur:
            out.append(np.array(cur))
        return out

    def _drop_foreign_shuttles(self) -> int:
        """Forget the shuttles of the other courts seen in the background.

        One camera cannot tell a shuttle high above our court from one lower down
        on the next court, so the decision is made per piece of track: it is ours
        if it comes within racket reach of one of our players, comes to rest on
        our court, or continues (in time and in the image) a piece that is ours."""
        tr = self._tracklets()
        if not tr:
            return 0
        court = self.a.court
        ours = np.zeros(len(tr), bool)
        back = int(0.25 * self.fps)
        for k, idx in enumerate(tr):
            for f in idx[::2]:
                if self._near(int(f), self.xy[f], REACH * 1.5):
                    ours[k] = True
                    break
            if ours[k] or len(idx) < 3:
                continue
            # it left one of our rackets just before (or reaches one just after) the
            # frames where it is seen: follow its own motion a quarter of a second
            for seg, sign, f0 in ((idx[: self.k], -1, idx[0]), (idx[-self.k :], 1, idx[-1])):
                if len(seg) < 3:
                    continue
                v = (self.xy[seg[-1]] - self.xy[seg[0]]) / float(seg[-1] - seg[0])
                for dt in range(2, back + 1, 2):
                    f = int(f0 + sign * dt)
                    if 0 <= f < self.n and self._near(f, self.xy[f0] + sign * v * dt, REACH * 1.5):
                        ours[k] = True
                        break
                if ours[k]:
                    break
            if not ours[k] and len(idx) >= self.rest_n:
                tail = self.xy[idx[-self.rest_n :]]
                if np.max(np.linalg.norm(tail - tail[0], axis=1)) < 0.006 * self.a.height:
                    x, y = court.to_court(tail[-1])
                    ours[k] = bool(-1.0 <= x <= COURT_WIDTH + 1.0 and -1.0 <= y <= COURT_LENGTH + 1.0)
        # a piece that continues one of ours is ours too (the shuttle high in the air).
        # When two shuttles are in view the detector flips between them, so the
        # pieces of our flight are interleaved with pieces of the other one: link
        # to any piece of ours that ends shortly before (or starts shortly after).
        link_t = int(0.6 * self.fps)
        H, xy = self.a.height, self.xy
        starts = np.array([t[0] for t in tr])
        ends = np.array([t[-1] for t in tr])

        def vel(idx: np.ndarray, at_end: bool):
            seg = idx[-self.k :] if at_end else idx[: self.k]
            if len(seg) < 3:
                return None
            return (xy[seg[-1]] - xy[seg[0]]) / float(seg[-1] - seg[0])

        def linked(ka: int, kb: int) -> bool:
            """Does piece kb continue piece ka (motion extrapolated across the gap)?"""
            a, b = tr[ka], tr[kb]
            dt = float(b[0] - a[-1])
            if not 0 < dt <= link_t:
                return False
            pa, pb = xy[a[-1]], xy[b[0]]
            tol = 0.04 * H
            va, vb = vel(a, True), vel(b, False)
            if va is not None and np.linalg.norm(pa + va * dt - pb) <= tol + 0.3 * np.linalg.norm(va) * dt:
                return True
            if vb is not None and np.linalg.norm(pb - vb * dt - pa) <= tol + 0.3 * np.linalg.norm(vb) * dt:
                return True
            return dt <= max(3, 0.1 * self.fps) and np.linalg.norm(pb - pa) <= 0.06 * H

        changed = True
        while changed:
            changed = False
            for k in np.nonzero(~ours)[0]:
                before = np.nonzero(ours & (ends < starts[k]) & (ends >= starts[k] - link_t))[0]
                after = np.nonzero(ours & (starts > ends[k]) & (starts <= ends[k] + link_t))[0]
                if any(linked(j, k) for j in before) or any(linked(k, j) for j in after):
                    ours[k] = changed = True
        dropped = 0
        for k, idx in enumerate(tr):
            if not ours[k]:
                self.vis[idx] = False
                self.xy[idx] = np.nan
                dropped += len(idx)
        return dropped

    # ------------------------------------------------------------ helpers
    def _player_box(self, p, f: int) -> tuple[np.ndarray, float]:
        b = p.bbox[f]
        if np.isnan(b).any():
            fx, fy = p.foot_img[f]
            h = p.height_px[f]
            b = np.array([fx - 0.25 * h, fy - h, fx + 0.25 * h, fy])
        return b, max(float(b[3] - b[1]), 1.0)

    def _near(self, f: int, pt: np.ndarray, reach: float) -> list[tuple[int, float]]:
        """Players whose racket could reach `pt`: [(pid, distance in player heights)]."""
        out = []
        for p in self.a.players:
            b, h = self._player_box(p, f)
            dx = max(0.0, b[0] - pt[0], pt[0] - b[2])
            dy = max(0.0, b[1] - pt[1], pt[1] - b[3])
            d = float(np.hypot(dx, dy)) / h
            if d < reach:
                out.append((p.pid, d))
        return out

    def _side_evidence(self, vin: np.ndarray, vout: np.ndarray) -> float:
        """> 0: the shuttle came from side B and leaves towards B -> hit by side A; < 0: side B."""

        def comp(v):
            nv = np.linalg.norm(v)
            return 0.0 if nv * self.vs < 1.5 else float(np.dot(v, self.toward_b) / nv)

        return float(np.clip(comp(vout) - 0.5 * comp(vin), -1, 1))

    def _side_options(self, f: int, pt: np.ndarray, vin, vout, reach: float) -> dict[int, tuple[int, float]]:
        """Best player of each side within reach of a hit, with a cost (distance, and the
        direction of travel: a shuttle sent towards side B was hit by side A)."""
        ev = self._side_evidence(vin, vout)
        out: dict[int, tuple[int, float]] = {}
        for pid, d in self._near(f, pt, reach):
            side = self.a.players[pid].side
            match = 0.0 if abs(ev) < 0.25 else (1.0 if (side == 0) == (ev > 0) else -1.0)
            cost = d / reach - 0.6 * match + (1.0 if abs(ev) >= 0.5 and match < 0 else 0.0)
            if side not in out or cost < out[side][1]:
                out[side] = (pid, cost)
        return out

    def _pick_hitter(self, f: int, pt: np.ndarray, vin, vout, reach: float) -> tuple[int, float]:
        """Choose the hitter among players in reach, using the direction of travel to
        separate near and far players that overlap in the image."""
        near = self._near(f, pt, reach)
        if not near:
            return -1, np.inf
        ev = self._side_evidence(vin, vout)
        best, best_cost = -1, np.inf
        for pid, d in near:
            side = self.a.players[pid].side
            match = 0.0 if abs(ev) < 0.25 else (1.0 if (side == 0) == (ev > 0) else -1.0)
            cost = d / reach - 0.6 * match
            if cost < best_cost:
                best, best_cost = pid, cost
        if abs(ev) >= 0.5:
            side = self.a.players[best].side
            if (side == 0) != (ev > 0):
                return -1, np.inf  # nobody of the right side can reach it
        d = next(d for pid, d in near if pid == best)
        return best, d

    def _runs(self) -> list[tuple[int, int]]:
        """Visible stretches of the shuttle track, as (first, last) frames."""
        runs, i, n = [], 0, self.n
        while i < n:
            if not self.vis[i]:
                i += 1
                continue
            j = i
            while j < n and self.vis[j]:
                j += 1
            runs.append((i, j - 1))
            i = j
        return runs

    def _stops_after(self, t: int) -> bool:
        """Does the shuttle come to rest within ~0.25 s after frame t?"""
        span = max(4, int(0.25 * self.fps))
        seen = [u for u in range(t, min(self.n, t + span)) if self.vis[u]]
        if len(seen) < self.rest_n:
            return False
        tail = self.xy[seen[-self.rest_n :]]
        return float(np.max(np.linalg.norm(tail - tail[0], axis=1))) < 0.006 * self.a.height

    def _px_per_m(self, f: int, pt: np.ndarray) -> float:
        """Image scale near a point: from the height of the player closest to it on the image."""
        best, best_d = 60.0 * self.a.height / 1080.0, np.inf
        for p in self.a.players:
            b, h = self._player_box(p, f)
            d = float(np.hypot(pt[0] - (b[0] + b[2]) / 2, pt[1] - (b[1] + b[3]) / 2))
            if d < best_d:
                best, best_d = h / PLAYER_HEIGHT_M, d
        return max(best, 1.0)

    def _contact_strength(self, f: int) -> float | None:
        """How hard the shuttle was pushed at frame f, in g: the part of its change of speed
        that free flight cannot explain. Between two contacts a shuttle only feels gravity
        (it falls: image down) and air drag (it slows down along its own path), so the top
        of a lob, however sharp it looks on the image, scores ~0-1.5 g; a racket or the
        floor score 5 g and (much) more. None when the frames around f were not all seen."""
        k = self.k
        if f - k < 0 or f + k >= self.n or not self.vis[f - k : f + k + 1].all():
            return None
        fps = self.fps
        vin = (self.xy[f] - self.xy[f - k]) * fps / k  # px/s
        vout = (self.xy[f + k] - self.xy[f]) * fps / k
        s = self._px_per_m(f, self.xy[f])
        acc = (vout - vin) / (k / fps) / s  # m/s^2
        acc[1] -= GRAVITY
        nin = float(np.linalg.norm(vin))
        u = vin / nin if nin > 1e-6 else np.array([0.0, 1.0])
        along = float(np.dot(acc, u))
        perp = float(np.linalg.norm(acc - along * u))
        drag = 1.5 * (nin / s) ** 2 / DRAG_L  # slowing down this much is the air
        extra = along if along > 0 else min(0.0, along + drag)
        return float(np.hypot(perp, extra)) / GRAVITY

    @staticmethod
    def _angle(v1: np.ndarray, v2: np.ndarray) -> float:
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1))))

    # ------------------------------------------------------------- hits
    def detect_hits(self) -> list[Hit]:
        xy = self.xy
        k = self.k
        vs = self.vs
        cands: list[Hit] = []
        runs = self._runs()
        # (a) sharp turns inside a visible stretch
        for s0, e0 in runs:
            for t in range(s0 + k, e0 - k + 1):
                vin = (xy[t] - xy[t - k]) / k
                vout = (xy[t + k] - xy[t]) / k
                sin, sout = np.linalg.norm(vin) * vs, np.linalg.norm(vout) * vs
                if max(sin, sout) < 3.0:
                    continue  # shuttle (almost) still
                turn = self._angle(vin, vout) if min(sin, sout) > 1.0 else 90.0
                ratio = sout / max(sin, 1e-6)
                s_turn = min(turn / 90.0, 2.0) + (0.4 if ratio > 2.2 else 0.0)
                if s_turn < 0.5:
                    continue
                if sout < 3.0 or self._stops_after(t):
                    continue  # the shuttle falls dead next to a player: a landing, not a hit
                # the top of a lob turns sharply on the image without anybody touching it
                push = [p for p in (self._contact_strength(u) for u in range(t - 2, t + 3)) if p is not None]
                if push and max(push) < CONTACT_G:
                    continue
                pid, d = self._pick_hitter(t, xy[t], vin, vout, REACH)
                if pid < 0:
                    continue
                cands.append(Hit(frame=t, pid=pid, side=self.a.players[pid].side, score=s_turn + (1 - d / REACH)))
                self._opts[t] = self._side_options(t, xy[t], vin, vout, REACH * 1.3)
        # (b) the shuttle is often hidden at contact (body, racket blur): compare
        #     its motion just before and just after a short gap
        max_gap = int(0.8 * self.fps)
        for (s1, e1), (s2, e2) in zip(runs, runs[1:]):
            if s2 - e1 > max_gap or e1 - s1 < 2 or e2 - s2 < 2:
                continue
            a1, b2 = max(s1, e1 - k), min(e2, s2 + k)
            v1 = (xy[e1] - xy[a1]) / (e1 - a1)
            v2 = (xy[b2] - xy[s2]) / (b2 - s2)
            if np.linalg.norm(v2) * vs < 3.0 or self._stops_after(s2):
                continue
            turn = self._angle(v1, v2)
            if turn < 50:
                continue
            tm = (e1 + s2) // 2
            pid, d = self._pick_hitter(tm, (xy[e1] + xy[s2]) / 2, v1, v2, REACH * 1.6)
            if pid < 0:
                # the shuttle was last seen reaching a player: hit there, then hidden
                # (racket, body) until it reappears on its way to the other side
                pid, d = self._pick_hitter(e1, xy[e1], v1, v2, REACH * 1.6)
                tm = min(e1 + 2, s2 - 1)
            if pid < 0:
                continue
            score = min(turn / 90.0, 2.0) + (1 - d / (REACH * 1.6)) - 0.2
            cands.append(Hit(frame=tm, pid=pid, side=self.a.players[pid].side, score=score))
            self._opts[tm] = self._side_options(tm, (xy[e1] + xy[s2]) / 2, v1, v2, REACH * 1.6)
        # temporal non-maximum suppression
        gap = int(MIN_HIT_GAP_S * self.fps)
        cands.sort(key=lambda h: -h.score)
        kept: list[Hit] = []
        for h in cands:
            if all(abs(h.frame - o.frame) > gap for o in kept):
                kept.append(h)
        kept.sort(key=lambda h: h.frame)
        # the moment of the hit: right after it the detector sometimes follows the racket
        # for a few frames, which shows as several contacts in a row; the first one is the
        # hit (a late hit makes the flight shorter than it was, so the shot looks faster)
        for i, h in enumerate(kept):
            t = self._first_contact(h.frame)
            if (
                t < h.frame
                and (i == 0 or t - kept[i - 1].frame > gap)
                and any(pid == h.pid for pid, _ in self._near(t, xy[t], REACH * 2))
            ):
                if h.frame in self._opts:
                    self._opts[t] = self._opts.pop(h.frame)
                h.frame = t
        return kept

    def _first_contact(self, f: int) -> int:
        """First of the contacts that follow one another closely (under 0.2 s) up to frame f."""
        lo = max(self.k, f - int(0.35 * self.fps))
        st = {u: self._contact_strength(u) for u in range(lo, f + 1)}
        peaks = [
            u
            for u in range(lo + 1, f)
            if st[u] is not None
            and st[u] >= 2 * CONTACT_G
            and all(st.get(w) is None or st[w] <= st[u] for w in range(u - 3, u + 4))
        ]
        t = f
        for u in reversed(peaks):
            if t - u > int(0.2 * self.fps):
                break
            t = u
        return t

    # --------------------------------------------------------- landings
    def _held(self, f: int, pt: np.ndarray) -> bool:
        """Is the shuttle in a player's hand (inside the silhouette, above the feet)?"""
        for p in self.a.players:
            b, h = self._player_box(p, f)
            # the lower part of the silhouette can hide a shuttle lying on the floor behind
            if b[0] - 0.1 * h <= pt[0] <= b[2] + 0.1 * h and b[1] <= pt[1] <= b[3] - 0.3 * h:
                return True
        return False

    def _landing_after(self, f0: int, f_max: int) -> tuple[int, np.ndarray | None, bool]:
        """First moment after frame f0 where the shuttle lies still on the floor.

        Only a still shuttle is on the floor, so only then is its homography
        projection a true court position. Returns (frame, image point, found)."""
        xy, vis = self.xy, self.vis
        f_max = min(f_max, self.n - 1)
        still_len = max(4, int(0.15 * self.fps))
        for t in range(f0 + 2, f_max):
            if not vis[t]:
                continue
            seg = [u for u in range(t, min(t + still_len, self.n)) if vis[u]]
            if len(seg) < still_len - 1:
                continue
            pts = xy[seg]
            if np.max(np.linalg.norm(pts - pts[0], axis=1)) >= 0.006 * self.a.height:
                continue
            if self._held(t, xy[t]):
                continue
            c = self.a.court.to_court(xy[t])
            if not (-3 <= c[0] <= COURT_WIDTH + 3 and -4 <= c[1] <= COURT_LENGTH + 4):
                continue
            return t, xy[t].copy(), True
        return -1, None, False

    def _floor_contact_at(self, f: int) -> tuple[int, np.ndarray] | None:
        """Is the contact around frame f the floor rather than a racket? (frame, image point).

        From a racket the shuttle leaves faster than it came, or goes back where it came
        from; on the floor it loses most of its speed and stays down: its positions read
        on the floor (homography) stay within a few metres, while a shuttle hit back up
        into the air reads further and further away."""
        k, vs, xy = self.k, self.vs, self.xy
        best, t = CONTACT_G, -1
        for u in range(max(k, f - k), min(self.n - k, f + k + 1)):
            st = self._contact_strength(u)
            if st is not None and st >= best:
                best, t = st, u
        if t < 0:
            return None
        vin, vout = (xy[t] - xy[t - k]) / k, (xy[t + k] - xy[t]) / k
        sin, sout = float(np.linalg.norm(vin)) * vs, float(np.linalg.norm(vout)) * vs
        if sin < 3.0:
            return None
        # the corner of the path: where the way in and the way out meet
        pt = xy[t].copy()
        p1, p2, q1, q2 = xy[t - k], xy[t - 2], xy[t + 2], xy[t + k]
        dp, dq = p2 - p1, q2 - q1
        den = dp[0] * dq[1] - dp[1] * dq[0]
        if sout <= sin and abs(den) > 1e-6 * max(1.0, float(np.linalg.norm(dp) * np.linalg.norm(dq))):
            a = ((q1[0] - p1[0]) * dq[1] - (q1[1] - p1[1]) * dq[0]) / den
            c = p1 + a * dp
            if np.linalg.norm(c - xy[t]) <= 0.6 * np.linalg.norm(xy[t] - p1) + 0.003 * self.a.height:
                pt = c
        spot = self.a.court.to_court(pt)
        if not (-3 <= spot[0] <= COURT_WIDTH + 3 and -4 <= spot[1] <= COURT_LENGTH + 4):
            return None
        # what it does next. The detector may follow a racket for a few frames at that
        # moment, so most of the frames decide, not all of them.
        after = np.array([u for u in range(t + 2, min(self.n, t + int(0.6 * self.fps))) if self.vis[u]])
        if len(after) < 4:
            return None
        down = np.linalg.norm(self.a.court.to_court(xy[after]) - spot, axis=1) <= 3.5
        if down.mean() < 0.7:
            return None
        late = after[down & (after - t >= int(0.15 * self.fps))]
        if len(late) < 3:
            return None
        moved = float(np.linalg.norm(np.median(xy[late], axis=0) - pt)) / float(np.median(late) - t)
        if moved * vs > 0.6 * sin:
            return None  # it is still travelling: hit, not landed
        near = min(range(max(0, t - k), t + k + 1), key=lambda u: float(np.linalg.norm(xy[u] - pt)))
        return int(near), pt

    def _racket_height(self, f: int, pt: np.ndarray, pid: int) -> float | None:
        """Height (m) at which the shuttle seen at image point `pt` would be if it were at
        this player's racket: where its viewing ray passes closest to the player. None when
        the ray never comes within arm and racket reach of him. Below ~0.3 m it is on the
        floor at his feet, not on his strings."""
        if self.cam is None:
            return None
        pos = self.a.players[pid].pos[min(max(f, 0), self.n - 1)]
        if np.isnan(pos).any():
            return None
        c, d = self.cam.ray(pt)
        dh = d[:2]
        den = float(dh @ dh)
        if den < 1e-9:
            return None
        s = max(0.0, float((pos - c[:2]) @ dh) / den)
        if float(np.linalg.norm(c[:2] + s * dh - pos)) > RACKET_REACH_M:
            return None
        return float(c[2] + s * d[2])

    def _could_be_hit(self, f: int, pt: np.ndarray, pids) -> bool:
        """Could one of these players have had his racket where the shuttle is seen at
        frame f? Not when the shuttle then comes to rest on that very spot of the floor:
        seen from one camera a shuttle on the floor far behind a player and one at his
        knees are the same pixel, but only the first one stays there."""
        lf, lpt, _ = self._landing_after(f, f + int(1.5 * self.fps))
        if lpt is not None and np.linalg.norm(self.a.court.to_court(lpt) - self.a.court.to_court(pt)) <= 1.0:
            return False
        for pid in pids:
            z = self._racket_height(f, pt, pid)
            if z is not None and 0.3 <= z <= 3.3:
                return True
        return False

    def _floor_impact(self, f0: int, f_max: int) -> tuple[int, np.ndarray] | None:
        """Where the shuttle first touches the floor after the hit at f0. A hard smash then
        slides or bounces on for a metre or two: where it comes to rest is not where it
        landed. None when the first thing that breaks the flight is not the floor, or when
        it happens where a player may have played it (a reply that was not detected)."""
        if self.cam is None:
            return None
        f_max = min(f_max, self.n - self.k - 1)
        for t in range(f0 + max(self.k + 1, int(0.15 * self.fps)), f_max):
            st = self._contact_strength(t)
            if st is not None and st >= CONTACT_G:
                spot = self._floor_contact_at(t + self.k // 2)
                if spot is not None and self._could_be_hit(spot[0], spot[1], range(len(self.a.players))):
                    return None
                return spot
        return None

    # ----------------------------------------------------------- rallies
    def build(self) -> list[Rally]:
        hits = self.detect_hits()
        fps = self.fps
        max_gap = int(MAX_RALLY_GAP_S * fps)
        groups: list[list[Hit]] = []
        for h in hits:
            if groups and h.frame - groups[-1][-1].frame <= max_gap:
                # stop the rally if the shuttle landed in between
                prev = groups[-1][-1]
                lf, _, conf = self._landing_after(prev.frame, h.frame)
                if lf < 0 or not conf or h.frame - lf < int(0.25 * fps):
                    groups[-1].append(h)
                    continue
            groups.append([h])
        cleaned = [self._alternate(g) for g in groups]
        rallies = [r for r in (self._make_rally(g) for g in cleaned if g) if r is not None]
        rallies = self._consolidate(rallies)
        for k, r in enumerate(rallies):
            r.index = k
        # a rally that starts at the very beginning of the video was cut: no point
        cut = bool(rallies and rallies[0].hits[0].frame < int(0.5 * fps))
        rallies = self._decode_points(rallies[1:] if cut else rallies)
        for k, r in enumerate(rallies):
            r.index = k
        score = list(self.score_start)
        for r in rallies:
            # manual correction from the UI, keyed by the rally's start frame
            key = str(r.start)
            r.auto_winner, r.auto_reason = r.winner_side, r.reason
            if key in self.overrides:
                r.winner_side, r.reason, r.confident = int(self.overrides[key]), "manual", True
            if r.winner_side >= 0:
                score[r.winner_side] += 1
                if game_over(*score):
                    r.score_after = (score[0], score[1])
                    score = [0, 0]
                    continue
            r.score_after = (score[0], score[1])
        prev_winner = None
        for r in rallies:
            if prev_winner is not None:
                r.server_side = prev_winner
            if r.winner_side >= 0:
                prev_winner = r.winner_side
        self.handed = self._handedness(rallies)
        for r in rallies:
            self._classify(r)
        self._variants(rallies)
        self._review(rallies)
        return rallies

    def _review(self, rallies: list[Rally]) -> None:
        """What the owner says of a shot wins over the rules: its name (one of SHOT_NAMES) and who played it.
        A correction is kept under the frame of the hit, which the same video always gives back. What was
        measured on the flight (speed, heights, where it went) stays as it was read."""
        if not self.hit_overrides:
            return
        for r in rallies:
            for h in r.hits:
                said = self.hit_overrides.get(str(h.frame))
                if not said:
                    continue
                name = said.get("shot")
                if name in SHOT_NAMES:
                    h.shot, h.variant = LABEL_SHOT.get(name, (name, ""))
                    h.reviewed = True
                pid = said.get("pid")
                if pid is not None and 0 <= int(pid) < len(self.a.players):
                    h.pid, h.side = int(pid), self.a.players[int(pid)].side
                    h.reviewed = True

    def _alternate(self, g: list[Hit]) -> list[Hit]:
        """The sides must alternate. The hitters of a rally are chosen together (dynamic
        programming): each detected hit is given to the best player of one side within reach
        (image distance + direction of travel), or dropped as a false hit; two hits of the
        same side in a row mean the opponents' shot in between was not seen, which needs the
        time for two flights: impossible under 0.8 s, unlikely under 1.2 s. So a near and a
        far player overlapping on the image no longer make a player reply to his partner."""
        if not g:
            return g
        fps = self.fps
        n = len(g)
        INF = 1e9

        def options(h: Hit) -> dict[int, tuple[int, float]]:
            o = dict(self._opts.get(h.frame) or {})
            if h.side not in o:
                o[h.side] = (h.pid, 0.0)
            return o

        opts = [options(h) for h in g]
        drop = [0.8 * h.score + 0.3 for h in g]

        def trans(i: int, si: int, j: int, sj: int) -> float:
            gap = (g[j].frame - g[i].frame) / fps
            if si != sj:
                return 1.5 if gap < 0.25 else 0.0
            # the same side again: the opponents' shot in between was missed. That takes the
            # time of two flights, and a shuttle that was sent back: when it was watched all
            # the way and never came back, nobody replied, and one of the two hits is not
            # this side's (or is no hit at all)
            if gap < 0.8 or self._never_came_back(g[i].frame, g[j].frame, si):
                return INF
            return 2.5 if gap < 1.2 else 1.0

        # best[(j, side)] = cost of the best sequence whose last kept hit is j, given to side
        best: dict[tuple[int, int], float] = {}
        back: dict[tuple[int, int], tuple[int, int] | None] = {}
        dropped_before = np.concatenate([[0.0], np.cumsum(drop)])  # sum of drop[0:i]
        for j in range(n):
            for sj, (_, cj) in opts[j].items():
                c_best, arg = dropped_before[j] + cj, None
                for (i, si), ci in best.items():
                    if i >= j:
                        continue
                    t = trans(i, si, j, sj)
                    if t >= INF:
                        continue
                    c = ci + (dropped_before[j] - dropped_before[i + 1]) + t + cj
                    if c < c_best:
                        c_best, arg = c, (i, si)
                best[(j, sj)], back[(j, sj)] = c_best, arg
        end, c_end = None, dropped_before[n]
        for (j, sj), cj in best.items():
            c = cj + dropped_before[n] - dropped_before[j + 1]
            if c < c_end:
                end, c_end = (j, sj), c
        chain = []
        while end is not None:
            chain.append(end)
            end = back[end]
        chain.reverse()
        out: list[Hit] = []
        for j, sj in chain:
            h = g[j]
            if sj != h.side:
                pid = opts[j][sj][0]
                h = Hit(frame=h.frame, pid=pid, side=sj, score=h.score)
            if out and out[-1].side == h.side:
                prev = out[-1]
                mid = (prev.frame + h.frame) // 2
                opp = [p for p in self.a.players if p.side != h.side]
                who = max(opp, key=lambda p: float(p.motion[max(0, mid - 5) : mid + 6].mean()))
                out.append(Hit(frame=mid, pid=who.pid, side=who.side, score=0.0, inferred=True))
            out.append(h)
        return out

    def _never_came_back(self, f0: int, f1: int, side: int) -> bool:
        """Between a hit by `side` at f0 and frame f1, was the shuttle watched (almost) all
        the way while it only travelled away from that side? Then the opponents did not send
        it back in between: the two partners of a side never hit twice in a row.

        Travel is read along the court on the image (towards the other side). A reply shows
        as the shuttle coming back by more than a quarter of what it had travelled; a lob
        seen from behind a baseline comes "back" on the image by itself, which only makes
        this test say "cannot tell" more often."""
        if f1 - f0 < 3:
            return False
        fr = np.arange(f0, f1 + 1)
        vis = self.vis[fr]
        if vis.mean() < 0.85:
            return False
        hole = cur = 0
        for v in vis:
            cur = 0 if v else cur + 1
            hole = max(hole, cur)
        if hole > 0.25 * self.fps:
            return False
        seen = fr[vis]
        away = (self.xy[seen] @ self.toward_b) * (1.0 if side == 0 else -1.0)
        away = away - away[0]
        top = float(away.max())
        if top < 0.06 * self.a.height:  # it hardly left: nothing to conclude
            return False
        # where it is when the second hit comes (the last frames before it)
        end = float(np.median(away[-max(2, self.k // 2) :]))
        return top - end <= max(0.25 * top, 0.02 * self.a.height)

    def _make_rally(self, g: list[Hit]) -> Rally | None:
        """Rally from its hits: how it ended (landing seen, flown on in 3D, or not seen)."""
        fps = self.fps
        # a last "hit" where the shuttle loses its speed and stays down on that player's
        # side, at a place his racket cannot have been (on the floor at his feet, or away
        # from him), is the shuttle reaching the floor: the landing
        floor = None
        if len(g) > 1 and not g[-1].inferred and self.cam is not None:
            spot = self._floor_contact_at(g[-1].frame)
            if (
                spot is not None
                and (0 if self.a.court.to_court(spot[1])[1] < NET_Y else 1) == g[-1].side
                and not self._could_be_hit(spot[0], spot[1], [g[-1].pid])
            ):
                floor, g = spot, g[:-1]
                while len(g) > 1 and g[-1].inferred:  # an unseen reply assumed between two hits of that side
                    g = g[:-1]
        last = g[-1]
        lf, lpt, conf = self._landing_after(last.frame, last.frame + int(3.0 * fps))
        # the first touch of the floor, when it was seen, rather than where the shuttle
        # stops; at the foot of the net the resting place says more (it fell from the tape)
        at_net = lpt is not None and abs(self.a.court.to_court(lpt)[1] - NET_Y) < NEAR_NET_M
        if floor is None and not at_net:
            floor = self._floor_impact(last.frame, lf if lf >= 0 else last.frame + int(3.0 * fps))
        if floor is not None and not at_net:
            lf, lpt, conf = floor[0], floor[1], True
        # a "hit" followed at once by the shuttle dropping dead on the same
        # side is the landing bounce (or a frame next to the receiver), not a hit
        while (
            lpt is not None
            and len(g) > 1
            and lf - last.frame < int(0.4 * fps)
            and self._direction(last.frame) != "up"
            and (0 if self.a.court.to_court(lpt)[1] < NET_Y else 1) == last.side
        ):
            g = g[:-1]
            # an unseen reply was only assumed to separate the two hits of that side
            while len(g) > 1 and g[-1].inferred:
                g = g[:-1]
            last = g[-1]
        r = Rally(index=0, start=max(0, g[0].frame - int(0.3 * fps)), end=last.frame, hits=g)
        if lpt is not None:
            court_pt = self.a.court.to_court(lpt)
            r.landing_frame, r.landing_court = lf, (float(court_pt[0]), float(court_pt[1]))
            r.end = lf
            r.landing_in = self._inside(court_pt, serve=len(g) == 1)
            land_side = 0 if court_pt[1] < NET_Y else 1
            if land_side == last.side:
                r.winner_side, r.reason = 1 - last.side, "net"
            elif r.landing_in:
                r.winner_side, r.reason = last.side, "winner"
            else:
                r.winner_side, r.reason = 1 - last.side, "out"
            r.confident = bool(conf)
            r.landing_source = "seen"
            r.floor_seen = floor is not None and not at_net
        else:
            # landing not seen: fly the last shot on in 3D until it reaches the floor
            fl = self._landing_flight(g)
            if fl is not None:
                land = np.array(fl.landing)
                r.landing_court = (float(land[0]), float(land[1]))
                r.landing_frame = int(round(fl.landing_frame))
                r.end = min(self.n - 1, r.landing_frame)
                r.landing_in = self._inside(land, serve=len(g) == 1)
                if not fl.crosses_net:
                    r.winner_side, r.reason = 1 - last.side, "net"
                elif r.landing_in:
                    r.winner_side, r.reason = last.side, "winner"
                else:
                    r.winner_side, r.reason = 1 - last.side, "out"
                # a short extrapolation (seen down to ~1 m) is as good as seeing it land
                r.confident = bool(fl.last_obs_z < 1.0 and fl.rms_tail < 4.0)
                r.landing_source = "3d"
            else:
                r.end = min(self.n - 1, last.frame + int(1.0 * fps))
                r.winner_side, r.reason, r.confident = last.side, "undetermined", False
        # a single hit is a candidate only when it clearly lands in (ace) or out
        # (service fault); otherwise it is the shuttle being passed back to the
        # server between two points (tested: keeping them all adds more noise than points).
        # The return of a serve that was not seen itself (at a serve setup, the shuttle
        # comes from the other side) is a rally too: serve, return, an end that was missed.
        if len(g) == 1 and not (
            r.landing_court is not None
            and r.reason in ("winner", "out")
            and (r.landing_source == "seen" or r.confident)
        ):
            if not (self._is_return(g[0]) and self._setup_before(g[0].frame) is not None):
                return None
        return r

    def _consolidate(self, rallies: list[Rally]) -> list[Rally]:
        """A "rally" that starts right after the end of another one with several
        hits is the same rally going on after a false landing (a shuttle at rest
        near the tape, in a hand...): merged. Short ones (the shuttle picked up or
        sent back to the server) are left to the decoding, as unlikely points."""
        fps = self.fps
        out: list[Rally] = []
        for r in rallies:
            if out:
                prev = out[-1]
                gap = (r.hits[0].frame - prev.end) / fps
                real = sum(not h.inferred for h in r.hits)
                if gap < MAX_RALLY_GAP_S and real >= 3:
                    merged = self._make_rally(self._alternate(prev.hits + r.hits))
                    if merged is not None:
                        out[-1] = merged
                        continue
            out.append(r)
        return out

    def _court_of(self, pid: int, f: int) -> str:
        """Service court (right / left, from the player's own point of view) a player stands in."""
        p = self.a.players[pid]
        plus_x = p.pos[f][0] > COURT_WIDTH / 2
        on_right = plus_x == self.x_right_a if p.side == 0 else plus_x != self.x_right_a
        return "right" if on_right else "left"

    def _depth(self, pid: int, f: int) -> float:
        return float(abs(self.a.players[pid].pos[f][1] - NET_Y))

    def _serve_setups(self) -> list[tuple[int, int]]:
        """Serve setups seen from the players alone (the shuttle is not needed), as
        (first frame, first frame after it). Every point starts with one, also the points
        where the shuttle is never seen."""
        if getattr(self, "_setups", None) is None:
            singles = sorted(p.side for p in self.a.players) == [0, 1]
            self._setups = self._singles_setups() if singles else self._doubles_setups()
        return self._setups

    def _doubles_setups(self) -> list[tuple[int, int]]:
        """On each side one player near the short service line (1.2-4.2 m from the net)
        and the partner at least 0.5 m behind, everybody (almost) still for 0.4 s."""
        P, fps, n = self.a.players, self.fps, self.n
        speed = np.stack([p.motion for p in P])
        form = np.ones(n, bool)
        staggered = np.zeros(n, bool)
        doubles = False
        for side in (0, 1):
            idx = [k for k, p in enumerate(P) if p.side == side]
            d = np.stack([np.abs(P[k].pos[:, 1] - NET_Y) for k in idx])
            front, back = d.min(0), d.max(0)
            form &= (front > 1.2) & (front < 4.2)
            if len(idx) > 1:
                doubles = True
                staggered |= back - front > 0.5
        if doubles:  # the partner behind on at least one side (the receiver's partner may stand beside)
            form &= staggered
        # everybody still, one player may still be drifting a little
        still = (speed < 0.8).sum(0) >= max(1, len(P) - 1)
        ok = form & still & (speed < 1.6).all(0)
        w = max(1, int(0.4 * fps))
        out, f = [], 0
        while f < n:
            if ok[f : f + w].all():
                e = f
                while e < n and ok[e]:
                    e += 1
                out.append((f, min(e, n - 1)))  # e: first frame after the setup
                f = e + int(3 * fps)
            else:
                f += 1
        return out

    def _singles_setups(self) -> list[tuple[int, int]]:
        """Serve setups of a singles game, from the two players alone.

        The receiver waits in the middle of his court, further from the net than in
        doubles, and the laws put server and receiver in diagonally opposite service
        courts: on either side of the centre line. A setup is a stretch where this holds
        and nobody really moves, with both players still for a full second in it; it ends
        when one of them moves off, at the serve. Somebody picking up the shuttle while the
        other one waits is not one: they are not in diagonal courts, or not for a second.

        Measured on two games watched serve by serve (37 serves, a wide-angle camera in a
        corner, the shuttle seen on less than 20 % of the frames): 35 serves found, the
        setup ending within 0.7 s of the serve for 34 of them, 1 setup that was not a
        serve. The rule shared with doubles found 18 serves and 40 setups that were not."""
        fps, n = self.fps, self.n
        pair = [next(p for p in self.a.players if p.side == side) for side in (0, 1)]
        depth = np.stack([np.abs(p.pos[:, 1] - NET_Y) for p in pair])
        x = np.stack([p.pos[:, 0] - COURT_WIDTH / 2 for p in pair])
        speed = np.stack([p.motion for p in pair])
        lo, hi = SINGLES_SETUP_DEPTH_M
        with np.errstate(invalid="ignore"):
            form = ((depth > lo) & (depth < hi)).all(0)
            form &= ~((x > CENTRE_DOUBT_M).all(0) | (x < -CENTRE_DOUBT_M).all(0))
            calm = form & (speed < 1.6).all(0)
            still = calm & (speed < 0.8).all(0)
        w = max(1, int(SINGLES_SETUP_STILL_S * fps))
        self._setup_still = {}  # end of a setup -> last frame where both players were still
        out, f = [], 0
        while f < n:
            if not calm[f]:
                f += 1
                continue
            e = f
            while e < n and calm[e]:
                e += 1
            run, last = 0, None
            for u in range(f, e):
                run = run + 1 if still[u] else 0
                if run >= w:
                    last = u
            if last is not None:
                out.append((f, min(e, n - 1)))
                self._setup_still[min(e, n - 1)] = last
            f = e
        return out

    def _setup_before(self, f1: int) -> tuple[int, int] | None:
        """The serve setup that ends just before frame f1 (a rally's first hit), if any."""
        for f, e in self._serve_setups():
            if self._from_setup(e, f1):
                return f, e
        return None

    def _from_setup(self, e: int, f1: int) -> bool:
        """Does a rally whose first hit is at frame f1 start at the setup that ends at e?
        A singles setup may end up to 2 s after the serve, when nobody runs at once."""
        early = 2.5 if e in getattr(self, "_setup_still", {}) else 1.0
        return -early * self.fps <= f1 - e <= 4.0 * self.fps

    def _serve_frame(self, r: Rally) -> int:
        """The serve setup: last moment before the first hit where everybody stands
        (almost) still; a little before the first hit when there is none."""
        still = getattr(self, "_setup_still", {})  # singles: where the players stood still in the setup
        if not r.hits:  # a setup with no rally seen after it
            return still.get(r.start, r.start)
        f1 = r.hits[0].frame
        setup = self._setup_before(f1)
        if setup is not None and setup[1] in still:
            return min(still[setup[1]], max(0, f1 - 1))
        sp = np.stack([p.motion for p in self.a.players])
        for f in range(f1 - int(0.3 * self.fps), max(0, f1 - int(4 * self.fps)), -1):
            if np.all(sp[:, f] < 0.6):
                return f
        return max(0, f1 - int(0.15 * self.fps))

    def _serve_clues(self, r: Rally) -> tuple[str | None, float, float, tuple]:
        """(service court, confidence, P(first hit seen is the serve)) at the start of a rally.

        Server and receiver stand near the short service line, in diagonally
        opposite courts: both in their own right court, or both in their own
        left court. They often stand right next to the centre line, so the
        court is read from where they stand relative to their partner behind
        them (further right than the partner = right court), on both sides."""
        first = r.hits[0] if r.hits else None
        f0 = self._serve_frame(r)
        votes = []
        right_obs = [None, None]  # per side: which of its players (0 / 1, by id) is in its right court
        for side in (0, 1):
            pids = sorted((p.pid for p in self.a.players if p.side == side), key=lambda q: self._depth(q, f0))
            if len(pids) == 1:  # singles: the player's own position
                x = self.a.players[pids[0]].pos[f0][0] - COURT_WIDTH / 2
                if abs(x) > 0.3:
                    right = (x > 0) == (self.x_right_a if side == 0 else not self.x_right_a)
                    votes.append(("right" if right else "left", min(1.0, abs(x))))
                continue
            front, back = pids[0], pids[1]
            if self._depth(back, f0) - self._depth(front, f0) < 0.6:
                continue  # not a serve formation on this side
            dx = self.a.players[front].pos[f0][0] - self.a.players[back].pos[f0][0]
            if abs(dx) < 0.15:
                continue
            right = (dx > 0) == (self.x_right_a if side == 0 else not self.x_right_a)
            votes.append(("right" if right else "left", min(1.0, abs(dx))))
            # the front player (server or receiver) is in that court, the partner in the other one
            in_right = front if right else back
            right_obs[side] = sorted(p.pid for p in self.a.players if p.side == side).index(in_right)
        if not votes:
            court, conf = None, 0.5
        elif len(votes) == 2 and votes[0][0] == votes[1][0]:
            court, conf = votes[0][0], 0.95
        elif len(votes) == 2:
            court, w = max(votes, key=lambda v: v[1])
            conf = 0.6
        else:
            court, conf = votes[0][0], 0.8
        if first is None:
            return court, conf, 0.5, tuple(right_obs)
        # the shuttle seen coming from the other side just before: the first hit is the return
        serve_p = 0.05 if self._is_return(first) else 0.74
        # singles, where the setup ends at the serve: a first hit seen well after it is neither
        # the serve nor its return, shots were missed before it (watched: the server told
        # right for 16 rallies of 17 within this delay, for 1 of 6 after it)
        setup = self._setup_before(first.frame)
        if (
            setup is not None
            and setup[1] in getattr(self, "_setup_still", {})
            and first.frame - setup[1] > LATE_FIRST_HIT_S * self.fps
        ):
            serve_p = 0.5
        return court, conf, serve_p, tuple(right_obs)

    def _is_return(self, h: Hit) -> bool:
        """Was the shuttle seen coming from the other side just before this hit?"""
        back_f = [u for u in range(max(0, h.frame - int(0.6 * self.fps)), h.frame - 1) if self.vis[u]]
        if len(back_f) < 3:
            return False
        mv = self.xy[back_f[-1]] - self.xy[back_f[0]]
        toward_me = float(np.dot(mv, self.toward_b)) * (1 if h.side == 1 else -1)
        return toward_me > 0.02 * self.a.height

    def _shuttle_holder(self, r: Rally) -> int | None:
        """Side whose front player has the shuttle in hand before the first hit: the
        server (the shuttle is held, then served, at waist height; the serve itself
        is often too short to be detected as a hit). Raw detections are used: a
        shuttle held still is dropped from the cleaned track. Measured on a full
        game: 27 right, 0 wrong, 7 without a clue out of 34 serves."""
        f0 = self._serve_frame(r)
        f1 = r.hits[0].frame - 2 if r.hits else r.start + int(1.5 * self.fps)
        still = 0.006 * self.a.height * 30.0 / self.fps  # px per frame (~2 m/s)
        near = [0, 0]
        for side in (0, 1):
            pids = sorted((p.pid for p in self.a.players if p.side == side), key=lambda q: self._depth(q, f0))
            if not pids:
                continue
            K = self.a.players[pids[0]].kpts
            for f in range(max(1, f0 - int(1.0 * self.fps)), min(f1, self.n)):
                if self.raw[f, 2] <= 0:
                    continue
                # in a hand it hardly moves; a serve flying past the receiver's wrist is not held
                if self.raw[f - 1, 2] > 0 and float(np.hypot(*(self.raw[f, :2] - self.raw[f - 1, :2]))) > still:
                    continue
                k = K[f]
                wrists = [j for j in (L_WR, R_WR) if k[j, 2] > 0.2]  # NaN (player not seen) fails the test
                if not wrists:
                    continue
                torso = max(8.0, float(k[L_HIP, 1] + k[R_HIP, 1] - k[L_SHO, 1] - k[R_SHO, 1]) / 2)
                d = min(float(np.hypot(*(self.raw[f, :2] - k[j, :2]))) for j in wrists)
                if d < 0.6 * torso:
                    near[side] += 1
        if near[0] == near[1]:
            return None
        return 0 if near[0] > near[1] else 1

    def _candidate(self, r: Rally, prev: Rally | None) -> Candidate:
        fps = self.fps
        if not r.hits:  # a serve setup with no rally seen after it: a point whose shuttle was not seen?
            court, court_p, _, right_obs = self._serve_clues(r)
            # a singles setup is told from the diagonal courts: almost always a serve (35 of 36 watched)
            real_p = LONELY_SINGLES_SETUP_P if r.start in getattr(self, "_setup_still", {}) else 0.55
            return Candidate(real_p=real_p, court=court, court_p=court_p, missed_p=0.01, right_obs=right_obs)
        holder = self._shuttle_holder(r)
        real = sum(not h.inferred for h in r.hits)
        gap = (r.hits[0].frame - prev.end) / fps if prev is not None else 99.0
        # measured on a full game: 3+ hits are points; 1-2 hits are points when they
        # come a while after the previous rally, not when right after it (the
        # shuttle picked up or sent back to the server)
        if real >= 3:
            real_p = 0.97
        elif gap >= MIN_POINT_GAP_S:
            real_p = 0.85 if real == 2 else 0.7
        elif gap >= MIN_SERVE_GAP_S - 0.5:
            real_p = 0.4
        else:
            real_p = 0.1
        # a serve setup just before: almost always a point; none: less likely
        # (measured: 29 of 33 points have one; the non-points that have one come
        # too soon after a rally to be a new serve)
        setup = self._setup_before(r.hits[0].frame)
        if setup is not None and gap >= MIN_SERVE_GAP_S - 0.5:
            # (a singles setup is surer: the 23 rallies watched that start at one are all points)
            few = 0.97 if setup[1] in getattr(self, "_setup_still", {}) else 0.9
            real_p = max(real_p, 0.995 if real >= 3 else few)
        elif real <= 2:
            real_p *= 0.5
        # how much the end of the rally says about the winner (also measured): a
        # landing read on the floor is right ~70 % of the time, a 3D flight ~80 %;
        # under the net it says nothing
        w = r.winner_side
        if r.reason == "undetermined" or w < 0 or self._near_net(r):
            q = 0.5
        elif r.landing_source == "seen":
            q = 0.72 if r.confident else 0.62
            # the first touch of the floor, well away from the lines and the net: no doubt
            # about the side it fell on, nor about in / out
            if r.floor_seen:
                x, y = r.landing_court
                x0, x1 = (
                    (0.0, COURT_WIDTH) if self.a.mode == "doubles" else (SINGLES_INSET, COURT_WIDTH - SINGLES_INSET)
                )
                margin = min(abs(x - x0), abs(x - x1), abs(y), abs(y - COURT_LENGTH), abs(y - NET_Y))
                q = 0.92 if margin >= 0.6 else 0.82 if margin >= 0.3 else q
        else:
            q = 0.8 if r.confident else 0.65
        win_p = (q, 1 - q) if w == 0 else (1 - q, q) if w == 1 else (0.5, 0.5)
        court, court_p, serve_p, right_obs = self._serve_clues(r)
        missed_p = 0.25 if gap > 30 else 0.08 if gap > 18 else 0.02
        # a short exchange right after a rally: the shuttle sent back to the next server
        pass_to = 1 - r.hits[0].side if real <= 2 and gap < MIN_POINT_GAP_S else None
        return Candidate(
            real_p=real_p,
            court=court,
            court_p=court_p,
            first_side=r.hits[0].side,
            first_is_serve_p=serve_p,
            win_p=win_p,
            missed_p=missed_p,
            pass_to=pass_to,
            right_obs=right_obs,
            holder=holder,
        )

    def _decode_points(self, rallies: list[Rally]) -> list[Rally]:
        """Which rallies are points and who won them, decoded over the whole match
        (see scoring.py); points that were not detected at all are added as rallies
        without hits so that the score stays right."""
        if not rallies:
            return rallies
        # serve setups followed by no rally: points whose shuttle was never seen
        # (a singles setup seen while a rally is said to go on is the next serve: that rally was over)
        starts = [r.hits[0].frame for r in rallies]
        sure = getattr(self, "_setup_still", {})
        lonely = [
            Rally(index=0, start=e, end=e, hits=[])
            for f, e in self._serve_setups()
            if not any(self._from_setup(e, s0) for s0 in starts)
            and (e in sure or not any(r.start <= e <= r.end for r in rallies))
        ]
        rallies = sorted(rallies + lonely, key=lambda r: r.start)
        cands = [self._candidate(r, self._prev_with_hits(rallies, k)) for k, r in enumerate(rallies)]
        # a game never ends with play going on right after it (players change ends, rest)
        played = [k for k, (r, c) in enumerate(zip(rallies, cands)) if r.hits and c.real_p >= 0.4]
        brk = int(GAME_BREAK_S * self.fps)
        for k, (r, c) in enumerate(zip(rallies, cands)):
            if any(j > k and 0 <= rallies[j].hits[0].frame - r.end < brk for j in played):
                c.game_end_p = 0.02
            if r.hits and any(j < k and 0 <= r.hits[0].frame - rallies[j].end < brk for j in played):
                c.break_before_p = 0.02
        dec = decode(cands, start=self.score_start, final=self.score_final, sequence=self.score_sequence)
        self.decoded = dec
        out: list[Rally] = []
        fps = self.fps
        for k, r in enumerate(rallies):
            prev_end = out[-1].end if out else max(0, r.start - int(10 * fps))
            for j, w in enumerate(dec.missed_before[k]):
                f = int(prev_end + (r.start - prev_end) * (j + 1) / (len(dec.missed_before[k]) + 1))
                out.append(Rally(index=0, start=f, end=f, hits=[], winner_side=w, reason="missed", confident=False))
            if not dec.real[k]:
                continue
            if not r.hits:  # a point seen only through its serve setup
                end = r.start + int(4 * fps)
                out.append(
                    Rally(
                        index=0,
                        start=r.start,
                        end=min(self.n - 1, end),
                        hits=[],
                        winner_side=dec.winner[k],
                        reason="missed",
                        confident=False,
                        setup_seen=True,
                    )
                )
                continue
            self._set_winner(r, dec.winner[k])
            r.server_side = int(dec.server[k])
            out.append(r)
        if dec.missed_after:
            f = min(self.n - 1, out[-1].end + int(5 * fps)) if out else 0
            for w in dec.missed_after:
                out.append(Rally(index=0, start=f, end=f, hits=[], winner_side=w, reason="missed", confident=False))
        return out

    @staticmethod
    def _prev_with_hits(rallies: list[Rally], k: int) -> Rally | None:
        for j in range(k - 1, -1, -1):
            if rallies[j].hits:
                return rallies[j]
        return None

    def _set_winner(self, r: Rally, w: int) -> None:
        """Winner decided by the decoding: keep how the rally ended when it agrees,
        otherwise explain it from the last shot."""
        if w == r.winner_side and r.reason != "undetermined" and not self._near_net(r):
            r.confident = True
            return
        last = r.hits[-1]
        seen_end = r.reason != "undetermined"
        r.winner_side, r.confident = w, True
        if not seen_end:
            r.reason = "serve"
        elif w == last.side:
            r.reason = "winner"  # it did land in (or the opponents could not return it)
        elif self._near_net(r) or last.inferred or self._direction(last.frame) != "up":
            r.reason = "net"  # an attack into the net, e.g. a smash
        else:
            r.reason = "out"
        if seen_end and not (r.reason == "net" and self._near_net(r)):
            r.landing_court, r.landing_in = None, None  # the landing that was read is not where it ended
        if r.landing_court is None:
            r.landing_source = "serve"

    def _near_net(self, r: Rally) -> bool:
        return r.landing_court is not None and abs(r.landing_court[1] - NET_Y) < NEAR_NET_M

    # ------------------------------------------------------------ 3D flights
    def _contact_of(self, h: Hit) -> str:
        if h.frame not in self._contacts:
            self._contacts[h.frame] = self._contact(h)
        return self._contacts[h.frame]

    def _flight_obs(self, f_start: int, f_stop: int) -> np.ndarray:
        """Visible shuttle frames of one flight; an open flight (last shot) stops
        at the first long gap or when the shuttle comes to rest."""
        fr = np.arange(f_start, max(f_start, f_stop))
        fr = fr[self.vis[fr]] if len(fr) else fr
        if len(fr) < 2:
            return fr
        cut = len(fr)
        gaps = np.diff(fr)
        big = np.nonzero(gaps > int(0.35 * self.fps))[0]
        if len(big):
            cut = int(big[0]) + 1
        # at rest: 4 consecutive positions within a few pixels
        xy = self.xy[fr[:cut]]
        tol = 0.006 * self.a.height
        w = self.rest_n
        for j in range(w - 1, len(xy)):
            if np.max(np.linalg.norm(xy[j - w + 1 : j + 1] - xy[j - w + 1], axis=1)) < tol:
                cut = j - w + 2
                break
        return fr[:cut]

    def _fit(self, hits: list[Hit], i: int) -> Flight | None:
        """3D flight of hits[i] (cached). The next hit gives the end of the flight;
        the last shot of a rally flies on until it reaches the floor."""
        if self.fitter is None:
            return None
        h = hits[i]
        if h.inferred:
            return None
        if h.frame in self.flights:
            return self.flights[h.frame]
        p = self.a.players[h.pid]
        cz = SERVE_Z if i == 0 else CONTACT_Z.get(self._contact_of(h), CONTACT_Z[""])
        start = (p.pos[h.frame], cz[0], 0.9, cz[1])
        fl = None
        if i + 1 < len(hits):
            nx = hits[i + 1]
            if not nx.inferred:  # an unseen next hit: its timing is a guess
                q = self.a.players[nx.pid]
                ez = CONTACT_Z.get(self._contact_of(nx), CONTACT_Z[""])
                end = (q.pos[nx.frame], ez[0], 1.0, max(ez[1], 0.5))
                obs = self._flight_obs(h.frame + 2, nx.frame - 1)
                fl = self.fitter.fit(h.frame, nx.frame, obs, self.xy[obs], start, end, q.pos[nx.frame] - p.pos[h.frame])
        else:
            obs = self._flight_obs(h.frame + 2, min(self.n, h.frame + int(3.0 * self.fps)))
            if len(obs) >= 2:
                toward = np.array([0.0, 1.0 if p.side == 0 else -1.0])
                fl = self.fitter.fit(h.frame, int(obs[-1]), obs, self.xy[obs], start, None, toward)
        self.flights[h.frame] = fl
        return fl

    def _landing_flight(self, hits: list[Hit]) -> Flight | None:
        """Best 3D flight of the last shot for its landing point, or None if the
        descent was not seen well enough."""
        if self.fitter is None or hits[-1].inferred:
            return None
        h = hits[-1]
        cands = [self._fit(hits, len(hits) - 1)]
        p = self.a.players[h.pid]
        obs = self._flight_obs(h.frame + 2, min(self.n, h.frame + int(3.0 * self.fps)))
        if len(obs) >= 6:
            toward = np.array([0.0, 1.0 if p.side == 0 else -1.0])
            cands.append(self.fitter.fit_from_first_obs(obs, self.xy[obs], p.pos[h.frame], toward))
        good = [c for c in cands if c is not None and c.landing_ok and c.landing is not None]
        if not good:
            return None
        return min(good, key=lambda c: c.rms_tail)

    def _inside(self, pt, serve: bool) -> bool:
        x, y = pt
        tol = 0.06  # the line is "in"
        x0, x1 = (0.0, COURT_WIDTH) if self.a.mode == "doubles" else (SINGLES_INSET, COURT_WIDTH - SINGLES_INSET)
        return bool((x0 - tol <= x <= x1 + tol) and (-tol <= y <= COURT_LENGTH + tol))

    # ------------------------------------------------------ classification
    def _contact(self, hit: Hit) -> str:
        p = self.a.players[hit.pid]
        k = p.kpts[hit.frame]
        sy = self.xy[hit.frame][1]
        b, h = self._player_box(p, hit.frame)
        if not np.isnan(k).any() and k[NOSE, 2] > 0.3 and (k[[L_HIP, R_HIP], 2] > 0.3).all():
            head_y = k[NOSE, 1] - 0.05 * h
            hip_y = k[[L_HIP, R_HIP], 1].mean()
            sho_y = k[[L_SHO, R_SHO], 1].mean() if (k[[L_SHO, R_SHO], 2] > 0.3).all() else head_y + 0.1 * h
        else:
            head_y, sho_y, hip_y = b[1] + 0.08 * h, b[1] + 0.2 * h, b[1] + 0.5 * h
        if sy < min(head_y, sho_y - 0.08 * h):
            return "overhead"
        if sy > hip_y:
            return "low"
        return "body"

    def _direction(self, f: int) -> str:
        fps = self.fps
        ahead = [u for u in range(f + 1, min(self.n, f + int(0.2 * fps) + 1)) if self.vis[u]]
        if not ahead:
            return "flat"
        dy = self.xy[ahead[-1]][1] - self.xy[f][1]
        thr = 0.02 * self.a.height
        return "up" if dy < -thr else "down" if dy > thr else "flat"

    # Shot types (knowledge/shots.yaml). The shuttle's flight says the most about a stroke
    # (smash: steep down; drop: down into the front; clear / lift: up and deep; drive: flat
    # and fast; block: a soft reply to an attack, into the front). It is read in 3D: from
    # the fitted flight when it is reliable, else from the 2D track put on the vertical plane
    # of the shot (hitter -> where it went). Reading "up" / "down" on the image is biased by
    # perspective (a shot towards the camera moves down on screen, one away from it moves
    # up), so the image is only the last resort.
    def _front_player(self, side: int, f: int):
        f = min(max(f, 0), self.n - 1)
        ps = [p for p in self.a.players if p.side == side]
        return min(ps, key=lambda p: abs(p.pos[f][1] - NET_Y) if not np.isnan(p.pos[f]).any() else 99.0)

    def _arm_up(self, h: Hit) -> bool:
        """Overhead stroke from the posture: the racket hand (the wrist nearest the shuttle;
        the free arm often goes up for balance) above the head around the hit."""
        p = self.a.players[h.pid]
        votes = 0
        for f in range(max(0, h.frame - 3), min(self.n, h.frame + 3)):
            k = p.kpts[f]
            if not self.vis[f] or np.isnan(k).any() or k[NOSE, 2] < 0.3:
                continue
            ws = [w for w in (L_WR, R_WR) if k[w, 2] > 0.3]
            if not ws:
                continue
            w = min(ws, key=lambda j: float(np.hypot(*(k[j, :2] - self.xy[f]))))
            if k[w, 1] < k[NOSE, 1]:
                votes += 1
        return votes >= 2

    # ------------------------------------------------- how a shot was played
    # Side of the stroke, where it was sent, contact height and jump: read from where the
    # shuttle and the hitter's joints are on the picture. Nothing here sees the racket: a
    # value is left empty when the camera cannot tell, rather than guessed.
    def _contact_px(self, h: Hit) -> np.ndarray | None:
        """Image point of the shuttle at the hit: where it was seen then, else where it was
        seen closest to it (the racket or the body often hides it at contact)."""
        f = h.frame
        if self.vis[f]:
            return self.xy[f]
        for d in range(1, int(0.2 * self.fps) + 1):
            for u in (f - d, f + d):
                if 0 <= u < self.n and self.vis[u]:
                    return self.xy[u]
        return None

    def _racket_wrist(self, h: Hit) -> int | None:
        """The wrist (L_WR / R_WR) that holds the racket on this hit: the one nearest to the
        shuttle, when both are seen and one is clearly nearer."""
        p = self.a.players[h.pid]
        votes = [0, 0]
        for f in range(max(0, h.frame - 2), min(self.n, h.frame + 3)):
            k = p.kpts[f]
            if not self.vis[f] or np.isnan(k).any() or min(k[L_WR, 2], k[R_WR, 2]) < 0.3:
                continue
            dl, dr = (float(np.hypot(*(k[w, :2] - self.xy[f]))) for w in (L_WR, R_WR))
            if abs(dl - dr) >= 0.12 * p.height_px[f]:
                votes[0 if dl < dr else 1] += 1
        if votes[0] == votes[1]:
            return None
        return L_WR if votes[0] > votes[1] else R_WR

    def _handedness(self, rallies: list[Rally]) -> dict[int, str]:
        """Racket hand of every player: the wrist nearest to the shuttle on their hits. Right
        unless the left hand clearly wins (nine players in ten are right-handed, and a few
        hits seen from afar prove little)."""
        votes = {p.pid: [0, 0] for p in self.a.players}
        for r in rallies:
            for h in r.hits:
                if not h.inferred:
                    w = self._racket_wrist(h)
                    if w is not None:
                        votes[h.pid][0 if w == L_WR else 1] += 1
        self.hand_votes = votes
        return racket_hands(votes, self.chosen_hands)

    def _right_of(self, pid: int) -> float:
        """Sign of court x towards the right hand of this player when he faces the net."""
        return 1.0 if self.x_right_a == (self.a.players[pid].side == 0) else -1.0

    def _lateral(self, h: Hit, fl: Flight | None) -> float | None:
        """How far to the hitter's right the shuttle was when it was hit (m; negative: to the
        left), for a player facing the net. One camera pins the shuttle down across its line
        of sight only: where its viewing ray passes the player gives the offset across that
        line, and the racket may be DEPTH_SLACK_M nearer or further along it. A camera behind
        a baseline therefore sees left and right well; one on the side of the court does
        not: there the answer comes from the fitted 3D flight, or is not given."""
        pos = self.a.players[h.pid].pos[h.frame]
        if np.isnan(pos).any():
            return None
        right = self._right_of(h.pid)
        pt = self._contact_px(h)
        if self.cam is not None and pt is not None:
            c, d = self.cam.ray(pt)
            dh = d[:2]
            n = float(np.linalg.norm(dh))
            if n > 1e-6:
                s = max(0.0, float((pos - c[:2]) @ dh) / (n * n))
                off = c[:2] + s * dh - pos
                if DEPTH_SLACK_M * abs(dh[0]) / n <= 0.3 and float(np.linalg.norm(off)) <= RACKET_REACH_M + 0.4:
                    return float(off[0] * right)
        if fl is not None and fl.ok:
            return float((fl.p0[0] - pos[0]) * right)
        return None

    def _back_to_net(self, h: Hit) -> bool:
        """The hitter has turned his back to the net (an overhead backhand): his shoulders
        are seen the other way round. Only read where the camera sees the players' left
        and right, i.e. where their shoulder line runs across the picture."""
        p = self.a.players[h.pid]
        pos = p.pos[h.frame]
        if np.isnan(pos).any():
            return False
        a, b = self.a.court.to_image(np.array([pos, pos + np.array([self._right_of(h.pid), 0.0])]))
        r_img = b - a
        nr = float(np.linalg.norm(r_img))
        if nr < 1e-6 or abs(r_img[0]) / nr < 0.7:
            return False
        r_img = r_img / nr
        votes = 0
        for f in range(max(0, h.frame - 2), min(self.n, h.frame + 3)):
            k = p.kpts[f]
            if np.isnan(k).any() or min(k[L_SHO, 2], k[R_SHO, 2]) < 0.4:
                continue
            across = float((k[R_SHO, :2] - k[L_SHO, :2]) @ r_img)
            if abs(across) >= 0.08 * p.height_px[f]:
                votes += 1 if across < 0 else -1
        return votes >= 2

    def _stroke(self, h: Hit, fl: Flight | None) -> str:
        """Forehand, backhand or around the head: the side of the body the shuttle was taken
        on, for the hand that holds the racket. Above the head, a shuttle on the other side
        is played around the head (facing the net) or with a backhand (back to the net); a
        shuttle in front of the body is a backhand, which is how the racket covers it."""
        lat = self._lateral(h, fl)
        if lat is None:
            return ""
        if self.handed.get(h.pid) == "left":
            lat = -lat
        # above the head only when the contact was not measured below the net tape (the
        # posture alone sometimes says "overhead" for a shuttle taken at arm's length)
        if h.contact == "overhead" and h.height in ("high", ""):
            if lat >= -0.15:
                return "forehand"
            return "backhand" if self._back_to_net(h) else "around_head"
        return "forehand" if lat >= 0.2 else "backhand"

    @staticmethod
    def _course(start: np.ndarray, target: np.ndarray | None) -> str:
        """Straight, to the middle or cross-court: how far across the court the shuttle went,
        from where it was hit to where it was taken (or landed)."""
        if target is None or np.isnan(target).any() or np.isnan(start).any():
            return ""
        dx = abs(float(target[0] - start[0]))
        if dx < STRAIGHT_M:
            return "straight"
        if dx < CROSS_M and abs(float(target[0]) - COURT_WIDTH / 2) <= MIDDLE_M:
            return "middle"
        return "cross"

    def _height(self, h: Hit, fl: Flight | None) -> str:
        """Contact height against the net tape: high (above it), mid, low, very low (near the
        floor). From the fitted flight, else from where the shuttle's viewing ray passes the
        hitter (see _racket_height)."""
        z = None
        if fl is not None and fl.ok:
            z = float(fl.p0[2])
        else:
            pt = self._contact_px(h)
            if pt is not None:
                z = self._racket_height(h.frame, pt, h.pid)
        if z is None or not 0.0 <= z <= 3.6:
            return ""
        return "high" if z >= TAPE_M else "mid" if z >= 1.0 else "low" if z >= 0.5 else "very_low"

    def _jump(self, h: Hit) -> float:
        """How high the hitter's feet are off the floor around the hit (m): the lower ankle
        seen, against an ankle standing where the player is on the floor (jumps are taken
        out of that track, see analysis.ground_contact). Under 15 cm it is not a jump."""
        if self.cam is None:
            return 0.0
        p = self.a.players[h.pid]
        rises = []
        for f in range(max(0, h.frame - int(0.12 * self.fps)), min(self.n, h.frame + int(0.08 * self.fps) + 1)):
            k, pos = p.kpts[f], p.pos[f]
            if np.isnan(k).any() or np.isnan(pos).any():
                continue
            ank = k[[L_ANK, R_ANK]]
            seen = ank[ank[:, 2] > 0.35]
            if not len(seen):
                continue
            stand, up = self.cam.project(np.array([[pos[0], pos[1], 0.08], [pos[0], pos[1], 1.08]]))
            ppm = float(np.linalg.norm(up - stand))
            if ppm > 1.0:
                rises.append((float(stand[1]) - float(seen[:, 1].max())) / ppm)
        if len(rises) < 2:
            return 0.0
        rise = float(np.median(rises))
        return round(rise, 2) if 0.15 <= rise <= 1.3 else 0.0

    def _variants(self, rallies: list[Rally]) -> None:
        """Finer names on top of the stroke found by the rules (see VARIANT_LABEL).

        * half smash: a smash well below the hitter's own best (HALF_SMASH_SHARE of the speed
          of his fastest ones), or below HALF_SMASH_KMH: hit down, but placed rather than hit
          through;
        * slice / reverse slice: a drop sent cross-court. The racket face is not seen; a drop
          only goes across the court when the strings cut across the shuttle, from the
          forehand side with a slice, around the head with a reverse slice;
        * spinning net shot: a net shot played straight that falls right behind the net
          (SPIN_NET_M): that tight, the shuttle is brushed and tumbles over the tape."""
        hits = [h for r in rallies for h in r.hits if not h.inferred]
        best: dict[int, float] = {}
        for p in self.a.players:
            v = sorted(h.speed_kmh for h in hits if h.pid == p.pid and h.shot == "smash" and h.speed_kmh > 0)
            if len(v) >= 3:
                best[p.pid] = float(np.mean(v[-2:]))  # the fastest two: one reading alone may be an error
        for h in hits:
            f = self._feat.get(h.frame, {})
            if h.shot == "smash" and h.speed_kmh > 0:
                if h.speed_kmh < max(HALF_SMASH_KMH, HALF_SMASH_SHARE * best.get(h.pid, 0.0)):
                    h.variant = "half"
            elif h.shot == "drop" and h.contact == "overhead" and h.course == "cross":
                if h.stroke == "forehand":
                    h.variant = "slice"
                elif h.stroke == "around_head":
                    h.variant = "reverse_slice"
            elif h.shot == "net_shot" and h.course == "straight" and h.hitter_depth < 2.6:
                land = f.get("land")
                if land is not None and 0.0 < land <= SPIN_NET_M and (f.get("apex") is None or f["apex"] < 2.2):
                    h.variant = "spin"

    def _restore_serve(self, r: Rally) -> None:
        """The rules say who served (the winner of the previous point). When the first hit
        seen belongs to the other side, the serve itself was missed (a far serve hidden by
        the net, a small shuttle): it is added, short or long from how it was returned
        (a long serve is returned overhead, a short one from below)."""
        if r.server_side not in (0, 1) or r.reason == "cut":
            return
        if not r.hits:
            # a point whose shuttle was never seen: the serve still happened, right after
            # the setup (its length is unknown)
            if r.setup_seen:
                f = min(self.n - 1, r.start + int(0.2 * self.fps))
                server = self._front_player(r.server_side, f)
                r.hits.append(
                    Hit(frame=f, pid=server.pid, side=server.side, score=0.0, inferred=True, serve=True, shot="serve")
                )
            return
        first = r.hits[0]
        if first.side == r.server_side:
            return
        f = max(0, first.frame - int(0.8 * self.fps))
        server = self._front_player(r.server_side, f)
        r.hits.insert(
            0, Hit(frame=f, pid=server.pid, side=server.side, score=0.0, inferred=True, serve=True, shot="serve_short")
        )

    def _serve_length(self, r: Rally, h: Hit, nxt: Hit | None, f: dict) -> str:
        """Short or long serve. Its flight height when it was measured (a short serve skims the
        net, a long one flies above ~2.5 m); otherwise the receiver: on a long serve he moves
        back about a metre or more and plays it overhead from the back, on a short one he stays
        or steps in towards the net."""
        apex = f.get("apex")
        if apex is not None and f.get("src") == "3d":
            return "serve_short" if apex < 2.4 else "serve_long"
        if nxt is None or nxt.inferred:
            if apex is not None:
                return "serve_short" if apex < 2.4 else "serve_long"
            return "serve_short" if h.target_depth < 0 or h.target_depth < 3.3 else "serve_long"
        q = self.a.players[nxt.pid]
        f_set = h.frame if not h.inferred else max(0, nxt.frame - int(1.2 * self.fps))
        back = abs(q.pos[nxt.frame][1] - NET_Y) - abs(q.pos[f_set][1] - NET_Y)
        if back >= 0.6:
            return "serve_long"
        if apex is not None and apex >= 2.6 and back > -0.3:
            return "serve_long"
        over = nxt.contact == "overhead" or self._arm_up(nxt)
        if over and nxt.hitter_depth >= 4.0 and back > -0.2:
            return "serve_long"
        return "serve_short"

    def _plane_features(self, h: Hit, a: np.ndarray, target: np.ndarray, f_end: int) -> dict | None:
        """Launch angle, height near the racket and highest point of a flight, from its 2D
        track on the vertical plane of the shot."""
        if self.cam is None or np.isnan(a).any() or np.isnan(target).any():
            return None
        fps = self.fps
        pts = []
        for f in range(h.frame + 1, min(f_end, self.n - 1, h.frame + int(2.5 * fps))):
            if not self.vis[f]:
                continue
            p = self.cam.point_on_vertical_plane(self.xy[f], a, target)
            if p is not None:
                pts.append(((f - h.frame) / fps, float(np.hypot(*(p[:2] - a))), float(p[2])))
        if len(pts) < 3:
            return None
        P = np.array(pts)
        # isolated jumps (a bad detection) would bend the angle
        med = np.array([np.median(P[max(0, i - 2) : i + 3, 2]) for i in range(len(P))])
        P = P[np.abs(P[:, 2] - med) < 0.6]
        early = P[P[:, 0] <= 0.3]
        if len(P) < 3 or len(early) < 2 or np.ptp(early[:, 1]) < 0.4:
            return None
        slope = np.polyfit(early[:, 1], early[:, 2], 1)[0]
        z0 = np.polyfit(early[:, 0], early[:, 2], 1)[1] if len(early) >= 3 else early[0, 2]
        out = {
            "elev": float(np.degrees(np.arctan(slope))),
            "z0": float(np.clip(z0, 0.0, 4.0)),
            "apex": float(P[:, 2].max()),
            "src": "plane",
        }
        # speed at the end of the flight (last ~0.3 s seen before the reply / the floor): a
        # smash still flies fast when it is returned, a drop arrives slowly
        late = P[P[:, 0] >= P[-1, 0] - 0.3]
        if len(late) >= 3 and late[-1, 0] - late[0, 0] >= 0.1 and P[-1, 0] >= 0.25:
            path = float(np.sum(np.hypot(np.diff(late[:, 1]), np.diff(late[:, 2]))))
            out["v_end"] = path / float(late[-1, 0] - late[0, 0]) * 3.6
        # speed off the racket: the distance flown along the path during the first ~0.25 s,
        # with the drag law s(t) = L ln(1 + v0 t / L) (t counted from the hit)
        e = P[P[:, 0] <= 0.27]
        if len(e) >= 3 and e[-1, 0] - e[0, 0] >= 0.06:
            ta, tb = float(e[0, 0]), float(e[-1, 0])
            dist = float(np.sum(np.hypot(np.diff(e[:, 1]), np.diff(e[:, 2]))))

            def flown(v0: float) -> float:
                return DRAG_L * np.log((1 + v0 * tb / DRAG_L) / (1 + v0 * ta / DRAG_L))

            if dist > 0.3 and flown(1.0) < dist < flown(110.0):
                lo, hi = 1.0, 110.0
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if flown(mid) < dist else (lo, mid)
                out["v0"] = 0.5 * (lo + hi) * 3.6
        return out

    def _free_landing(
        self, h: Hit, hp: np.ndarray, target: np.ndarray | None, feat: dict, fl: Flight | None
    ) -> float | None:
        """How far past the net the shuttle would come down if nobody touched it (m, negative
        when it would not cross). This is what tells a drive from a drop: a drop falls in the
        forecourt, a drive carries to the middle or the back of the court, also when the
        player in front cuts it off near the net (where it was taken then says nothing).
        From the fitted 3D flight, else from the launch angle, height and speed read on the
        plane of the shot."""
        own = np.sign(hp[1] - NET_Y) or 1.0
        if fl is not None and fl.ok and fl.landing is not None:
            return float((fl.landing[1] - NET_Y) * -own)
        el, z0 = feat.get("elev"), feat.get("z0")
        v = feat.get("v_plane") or h.speed_kmh
        if el is None or z0 is None or not v or target is None or np.isnan(target).any():
            return None
        way = target - hp
        dist = float(np.hypot(*way))
        if dist < 0.5:
            return None
        a = np.radians(el)
        path = simulate(
            np.array([0.0, 0.0, max(z0, 0.05)]),
            v / 3.6 * np.array([np.cos(a), 0.0, np.sin(a)]),
            int(4.0 * self.fps),
            self.fps,
        )[0]
        below = np.nonzero(path[1:, 2] <= 0)[0]
        if not len(below):
            return None
        land = hp + way / dist * float(path[int(below[0]) + 1, 0])
        return float((land[1] - NET_Y) * -own)

    def _classify(self, r: Rally) -> None:
        fps = self.fps
        self._restore_serve(r)
        for i, h in enumerate(r.hits):
            p = self.a.players[h.pid]
            hp = p.pos[h.frame]
            h.hitter_depth = float(abs(hp[1] - NET_Y))
            h.serve = i == 0 and r.reason != "cut"
            if h.inferred:
                continue
            h.contact = self._contact_of(h)
            h.direction = self._direction(h.frame)
            # where / when the shuttle got to
            nxt = r.hits[i + 1] if i + 1 < len(r.hits) else None
            f_end = min(self.n - 1, h.frame + int(2.0 * fps))
            if nxt is not None:
                target = self.a.players[nxt.pid].pos[nxt.frame]
                dt = (nxt.frame - h.frame) / fps
                f_end = nxt.frame
            elif r.landing_court is not None and r.landing_frame > h.frame:
                target = np.array(r.landing_court)
                dt = (r.landing_frame - h.frame) / fps
                f_end = r.landing_frame
            else:
                target, dt = None, 0.0
            # the time of an unseen hit is a guess: no speed or flight time from it
            timed = target is not None and not (nxt is not None and nxt.inferred)
            feat: dict = {"dt": dt if timed else None, "reply": nxt is not None and not nxt.inferred}
            if target is not None:
                h.target_depth = float(abs(target[1] - NET_Y))
                if timed:
                    dist = float(np.linalg.norm(target - hp))
                    v = initial_speed(dist, dt) * 3.6
                    h.speed_kmh = float(v) if 10 <= v <= MAX_SHUTTLE_KMH else 0.0
                    if h.speed_kmh:
                        feat["v_dt"] = h.speed_kmh
            # the 3D flight, when reliable, gives the true direction and speed
            fl = self._fit(r.hits, i)
            pf = self._plane_features(h, hp, target, f_end) if target is not None else None
            if pf and pf.get("v0") is not None:
                # speed off the racket read at the start of the flight: less precise than the
                # 3D fit or the flight to the next hit (missed first frames), so only a fallback
                feat["v_plane"] = pf["v0"]
                if not h.speed_kmh and 10 <= pf["v0"] <= MAX_SHUTTLE_KMH:
                    h.speed_kmh = float(pf["v0"])
            if fl is not None and fl.ok:
                h.flight_ok = True
                h.contact_z = float(fl.p0[2])
                h.apex_m = float(fl.apex)
                h.net_clear_m = fl.net_clearance
                if nxt is not None and h.net_clear_m is not None and h.net_clear_m < 0:
                    # the rally went on, so the shuttle did clear the net: a slightly
                    # negative value is measurement error, a large one a bad fit
                    h.net_clear_m = 0.0 if h.net_clear_m > -0.3 else None
                h.elevation_deg = fl.elevation_deg
                if fl.speed_ok and 10 <= fl.speed_kmh <= MAX_SHUTTLE_KMH:
                    feat["v_fit"] = fl.speed_kmh
                    h.speed_kmh = fl.speed_kmh
                if target is None and fl.landing is not None:
                    h.target_depth = float(abs(fl.landing[1] - NET_Y))
                feat.update(elev=fl.elevation_deg, z0=float(fl.p0[2]), apex=float(fl.apex), src="3d")
                if fl.path is not None:
                    e = min(len(fl.path) - 1, (f_end - h.frame) if f_end > h.frame else len(fl.path) - 1)
                    k = max(1, int(0.1 * fps))
                    if e - k >= 0:
                        feat["v_end"] = float(np.linalg.norm(fl.path[e] - fl.path[e - k])) * fps / k * 3.6
            elif pf:
                feat.update(pf)
            feat["land"] = self._free_landing(h, hp, target, feat, fl)
            # contact height: measured in 3D, else from the posture (arm raised)
            if feat.get("src") == "3d":
                z0 = feat["z0"]
                h.contact = "overhead" if z0 >= 1.95 else "low" if z0 < 0.95 else "body"
            elif h.contact != "overhead" and self._arm_up(h):
                h.contact = "overhead"
            if feat.get("elev") is not None:
                el = feat["elev"]
                h.direction = "up" if el > 12 else "down" if el < -3 else "flat"
                # the angle on the plane is read over a short stretch: a shuttle that then
                # climbs a metre above where it was hit was going up
                if feat.get("src") == "plane" and feat["apex"] - feat["z0"] >= 1.0:
                    h.direction = "up"
            # how it was played (an unseen next hit says nothing reliable about where it went)
            went = target if nxt is None or not nxt.inferred else None
            if went is None and nxt is None and fl is not None and fl.ok and fl.landing is not None:
                went = np.asarray(fl.landing[:2], dtype=np.float64)
            h.height = self._height(h, fl)
            h.stroke = self._stroke(h, fl)
            h.course = self._course(hp, went)
            h.jump_m = self._jump(h) if h.contact == "overhead" else 0.0
            self._feat[h.frame] = feat
        for i, h in enumerate(r.hits):
            prev = r.hits[i - 1] if i else None
            nxt = r.hits[i + 1] if i + 1 < len(r.hits) else None
            if h.inferred:
                if h.serve and nxt is not None:
                    h.shot = self._serve_length(r, h, nxt, {})
                    if h.shot == "serve_long":  # a long serve flies longer before the return
                        h.frame = max(0, nxt.frame - int(1.3 * fps))
                elif not h.serve:
                    h.shot = self._rule_unseen(prev, nxt)
                continue
            h.shot = self._rule(h, prev, nxt, r, self._feat.get(h.frame, {}))
            if h.shot != "smash" and h.speed_kmh > 220:
                h.speed_kmh = 0.0  # implausible for a non-smash: timing/position error

    def _rule(self, h: Hit, prev: Hit | None, nxt: Hit | None, r: Rally, f: dict) -> str:
        td = h.target_depth if h.target_depth >= 0 else None
        v = h.speed_kmh
        dt = f.get("dt") or None
        apex = f.get("apex")
        z0 = f.get("z0")
        up, down = h.direction == "up", h.direction == "down"
        if h.serve:
            return self._serve_length(r, h, nxt, f)
        measured = f.get("elev") is not None  # direction read in 3D, not on the image
        if h.contact == "overhead":
            if h.hitter_depth < 2.2 and not up:
                return "net_kill"
            if nxt is None and r.reason == "net":
                return "smash" if dt is None or dt <= 1.0 else "drop"  # an attack into the net
            # smash or drop: the cues of the whole flight vote (see _smash_score). A clear
            # also leaves the racket fast, but upwards.
            quick = (dt is not None and dt <= 0.62) or v >= 230
            if not up or quick:
                sc = self._smash_score(h, f)
                if sc > 0 or (sc == 0 and dt is not None and dt <= 0.62):
                    # a smash goes down; fast and flat from below 2.2 m is a drive
                    if measured and not down and z0 is not None and z0 < 2.2:
                        return "drive"
                    return "smash"
            # flat and fast, carrying to the middle or the back of the court: it does not go
            # down like a smash, nor fall in the forecourt like a drop. "Carrying" is where it
            # was taken, or where it would have come down had the player in front not cut it
            # off.
            land = f.get("land")
            carries = (td is not None and td >= CARRY_M) or (land is not None and land >= CARRY_M)
            if measured and h.direction == "flat" and v >= 100 and carries and dt is not None and dt <= 0.75:
                return "drive"
            # a clear flies high (3 m and more) towards the back; drops and smashes only
            # go down from the racket, a clear rises well above it
            high = apex is None or apex >= 3.0
            if up and high and (measured or td is None or td >= 4.5):
                return "clear"
            if measured and apex is not None and z0 is not None and apex >= 3.0 and apex - z0 >= 0.8 and not down:
                return "clear"
            if td is not None and td >= 5.0 and not down and high and (dt is None or dt >= 1.0):
                return "clear"
            return "drop"
        # body / low contact: a soft reply to an attack, into the front court, is a block
        # (a lift after a smash flies high and deep, a drive fast and flat)
        attack = prev is not None and (
            prev.shot in ("smash", "net_kill") or (prev.shot == "drop" and prev.speed_kmh >= 100)
        )
        low_flight = apex is None or apex < 2.6
        if attack and nxt is None and r.winner_side == h.side and low_flight:
            return "block"  # a winning reply to a smash: blocked into the front
        if (
            attack
            and low_flight
            and ((td is not None and td < 3.5 and v < 110) or (not up and dt is not None and dt >= 1.1))
        ):
            return "block"
        if up:
            # a lift rises well above the net and goes deep. A fast shot that leaves slightly
            # upwards and never climbs is a drive (a flat return of serve, a flat exchange)
            if measured and apex is not None and apex < 2.3 and f["elev"] < 20 and v >= 75:
                return "drive"
            # the last shot of the rally, seen landing short: played to the net, however high
            if nxt is None and r.floor_seen and td is not None and td < 2.5 and (apex is None or apex < 3.5):
                return "net_shot"
            deep = (apex is not None and apex >= 2.6) or (td is not None and td >= 3.4) or (apex is None and td is None)
            return "lift" if deep else "net_shot"
        if attack and (td is None or td < 3.5):
            return "block"
        if h.contact == "low" and h.hitter_depth < 2.6 and (td is None or td < 3.0):
            return "net_shot"
        if td is not None and td < 2.6 and v < 70:
            return "net_shot"
        # a soft shot that would come down in the forecourt is played short, not driven: a
        # net shot from the front, a drop from further back (3D flights only: the landing of
        # a flight read on the plane is too rough to overrule its speed)
        land = f.get("land")
        if f.get("src") == "3d" and land is not None and land < 2.5 and 0 < v < 80:
            return "net_shot" if h.hitter_depth < 3.2 else "drop"
        if v >= 60 or (dt is not None and dt <= 0.8):
            return "drive"
        return "push"

    @staticmethod
    def _smash_score(h: Hit, f: dict) -> float:
        """> 0: a smash, < 0: a drop. A smash leaves the racket fast and goes straight down;
        it is returned quickly and still flies fast then. A drop is slower, slightly arched,
        and arrives at the shuttle's terminal speed (~6.7 m/s, ~24 km/h). No single cue is
        enough (a smash sent deep takes as long as a drop), so they vote; the speed of a
        reliable 3D flight counts double."""
        s = 0.0
        v, dt = h.speed_kmh, f.get("dt")
        if v > 0:
            w = 2.0 if f.get("v_fit") else 1.0
            s += w * (2 if v >= 170 else 1 if v >= SMASH_KMH else -2 if v < 110 else -1)
        if dt is not None:
            s += 2 if dt <= 0.5 else 1 if dt <= 0.62 else -2 if dt >= 0.9 else -1 if dt >= 0.75 else 0
        ve = f.get("v_end")
        if ve is not None and f.get("reply") and dt is not None:
            s += 1 if ve >= 35 else -1 if ve < 25 else 0
        el = f.get("elev")
        if el is not None:
            s += 1 if el <= -4 else -1 if el >= 1 else 0
        if f.get("src") == "3d" and f.get("apex") is not None and f["apex"] - f["z0"] >= 0.05:
            s -= 1  # it rose a little before falling: a drop's arch
        return s

    def _rule_unseen(self, prev: Hit | None, nxt: Hit | None) -> str:
        """A hit that was not seen (deduced from the sides alternating): the most likely
        shot given what came before and how it was returned."""
        if prev is None:
            return "unknown"
        n_over = nxt is not None and not nxt.inferred and (nxt.contact == "overhead")
        n_front = nxt is not None and not nxt.inferred and nxt.hitter_depth < 3.2 and nxt.contact != "overhead"
        if prev.shot in ("lift", "clear", "serve_long"):  # played from the back
            if n_front:
                return "drop"
            return "clear" if n_over else "drop"
        if prev.shot in ("smash", "net_kill"):
            return "lift" if n_over else "block"
        if prev.shot in ("drop", "net_shot", "block", "serve_short", "push"):  # played from the front
            if n_over:
                return "lift"
            return "net_shot" if n_front else "push"
        if prev.shot == "drive":
            return "drive"
        return "unknown"

    # ------------------------------------------------------- per-frame state
    def timeline(self, rallies: list[Rally]) -> dict:
        n, fps = self.n, self.fps
        rally_idx = np.full(n, -1, np.int32)
        shots = np.zeros(n, np.int32)
        last_hit = np.full(n, -1, np.int32)  # index into flat hit list
        score = np.zeros((n, 2), np.int32)
        flat: list[Hit] = []
        cur = list(self.score_start)
        f_prev = 0
        for r in rallies:
            score[f_prev : r.start] = cur
            for f in range(r.start, min(n, r.end + 1)):
                rally_idx[f] = r.index
            for h in r.hits:
                flat.append(h)
                hi = len(flat) - 1
                shots[h.frame : min(n, r.end + 1)] += 1
                last_hit[h.frame : min(n, r.end + int(1.5 * fps))] = hi
            score[r.start : min(n, r.end + 1)] = cur
            cur = list(r.score_after)
            f_prev = min(n, r.end + 1)
        score[f_prev:] = cur
        # 3D shuttle position and predicted landing of the flight in progress
        pos3d = np.full((n, 3), np.nan, np.float32)
        land = np.full((n, 3), np.nan, np.float32)  # x, y, 1 = in / 0 = out
        for r in rallies:
            for i, h in enumerate(r.hits):
                fl = self.flights.get(h.frame)
                if fl is None or not fl.ok or fl.path is None:
                    continue
                last = i + 1 == len(r.hits)
                stop = r.end if last else r.hits[i + 1].frame
                stop = min(stop, h.frame + len(fl.path) - 1, n - 1)
                if stop <= h.frame:
                    continue
                pos3d[h.frame : stop + 1] = fl.path[: stop + 1 - h.frame]
                # the landing is shown only when it is known: the rally's actual
                # landing, or a flight whose descent was seen low enough
                if last and r.landing_court is not None:
                    tgt = r.landing_court
                elif fl.landing is not None and fl.landing_ok:
                    tgt = fl.landing
                else:
                    tgt = None
                if tgt is not None:
                    is_in = self._inside(np.array(tgt), serve=i == 0) and fl.crosses_net
                    land[h.frame : stop + 1] = (tgt[0], tgt[1], 1.0 if is_in else 0.0)
        return {
            "rally_idx": rally_idx,
            "shots": shots,
            "last_hit": last_hit,
            "score": score,
            "hits": flat,
            "pos3d": pos3d,
            "landing3d": land,
        }


def racket_hands(votes: dict[int, list[int]], chosen: dict[int, str] | None = None) -> dict[int, str]:
    """Racket hand of every player from the votes of their hits ({pid: [left, right]}): right
    unless the left hand clearly wins. A hand the user chose wins over the votes (a left-hander
    seen from afar, whose wrists are hard to tell apart)."""
    hands = {pid: "left" if left >= 4 and left >= 1.5 * right else "right" for pid, (left, right) in votes.items()}
    for pid, hand in (chosen or {}).items():
        if pid in hands and hand in ("left", "right"):
            hands[pid] = hand
    return hands


def analyze_events(
    analysis: Analysis,
    shuttle_raw: np.ndarray,
    score_start=(0, 0),
    overrides: dict | None = None,
    camera: Camera | None = None,
    score_final=None,
    score_sequence=None,
    hit_overrides: dict | None = None,
    handed: dict | None = None,
    drag_l: float = DRAG_L,
) -> tuple[EventAnalyzer, list[Rally], dict]:
    ev = EventAnalyzer(
        analysis,
        shuttle_raw,
        score_start,
        overrides,
        camera,
        score_final,
        score_sequence,
        hit_overrides,
        handed,
        drag_l=drag_l,
    )
    rallies = ev.build()
    return ev, rallies, ev.timeline(rallies)


def tennis_match(rallies: Sequence[Rally | Point], fmt: MatchFormat, start: Score | None = None) -> list[Score]:
    """The score of a tennis-family match, point by point, from the rallies that decided a
    winner. A rally the video could not decide (`winner_side` < 0) is skipped: it is not a
    point, and the score of the points around it does not move.

    Badminton scores differently (rally points to 21, decoded together with the service
    courts by scoring.decode); this is the tennis-family path, where each rally is one point
    and the rules of the game chain them into games, sets and the match.
    """
    winners = [r.winner_side for r in rallies if r.winner_side in (0, 1)]
    return tennis_scoring.play(winners, fmt, start)


def events_stats(analysis: Analysis, ev: EventAnalyzer, rallies: list[Rally]) -> dict:
    fps = analysis.fps
    per_player = {
        p.pid: {
            "shots": 0,
            "by_type": {},
            "by_stroke": {},
            "smash_max_kmh": 0.0,
            "smash_speeds": [],
            "points_won": 0,
            "errors": 0,
            "handed": ev.handed.get(p.pid, "right"),
        }
        for p in analysis.players
    }
    for r in rallies:
        for h in r.hits:
            s = per_player[h.pid]
            s["shots"] += 1
            s["by_type"][h.label] = s["by_type"].get(h.label, 0) + 1
            if h.stroke:
                s["by_stroke"][h.stroke] = s["by_stroke"].get(h.stroke, 0) + 1
            if h.kind == "smash" and h.speed_kmh > 0:
                s["smash_speeds"].append(h.speed_kmh)
                s["smash_max_kmh"] = max(s["smash_max_kmh"], h.speed_kmh)
        if r.hits and r.winner_side >= 0:
            last = r.hits[-1]
            if r.reason == "winner":
                per_player[last.pid]["points_won"] += 1
            elif r.reason in ("out", "net"):
                per_player[last.pid]["errors"] += 1
    for s in per_player.values():
        sp = s.pop("smash_speeds")
        s["smash_avg_kmh"] = round(float(np.mean(sp)), 1) if sp else 0.0
        s["smash_max_kmh"] = round(s["smash_max_kmh"], 1)
    counted = [r for r in rallies if r.winner_side >= 0]
    real_hits = [h for r in rallies for h in r.hits if not h.inferred]
    ok3d = [h for h in real_hits if h.flight_ok]
    for pid, s in per_player.items():
        mine = [h for h in ok3d if h.pid == pid]
        nc = [
            h.net_clear_m
            for h in mine
            if h.net_clear_m is not None and h.shot in ("net_shot", "drive", "push", "block")
        ]
        s["net_clear_avg_m"] = round(float(np.mean(nc)), 2) if nc else None
        cz = [h.contact_z for h in mine if h.contact == "overhead"]
        s["overhead_contact_avg_m"] = round(float(np.mean(cz)), 2) if cz else None
    return {
        "camera": ev.cam.to_json() if ev.cam is not None else None,
        "flights_3d_pct": round(100.0 * len(ok3d) / len(real_hits), 1) if real_hits else 0.0,
        "landings_3d": sum(1 for r in rallies if r.landing_source == "3d"),
        "landings_seen": sum(1 for r in rallies if r.landing_source == "seen"),
        "shuttle_visible_pct": round(float(ev.vis.mean() * 100), 1),
        "score_start": list(ev.score_start),
        "score_end": list(rallies[-1].score_after) if rallies else list(ev.score_start),
        "rallies": [r.to_json(fps) for r in rallies],
        "rally_count": len(counted),
        "shots_total": int(sum(len(r.hits) for r in rallies)),
        "avg_shots_per_rally": round(float(np.mean([len(r.hits) for r in counted])), 1) if counted else 0.0,
        "longest_rally_shots": int(max((len(r.hits) for r in rallies), default=0)),
        "points": [sum(1 for r in counted if r.winner_side == s) for s in (0, 1)],
        "players": per_player,
    }

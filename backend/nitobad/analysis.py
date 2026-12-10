"""Turn raw per-frame tracks into smooth trajectories and movement statistics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import grey_closing, median_filter
from scipy.signal import savgol_filter

from .court import COURT_LENGTH, COURT_WIDTH, NET_Y, Court

# Movement constants (m/s)
REST_SPEED = 0.25  # below this, motion is treated as tracking jitter
SPRINT_SPEED = 3.5
INTENSITY_FULL_SPEED = 5.5
FRONT_DEPTH = 2.2  # metres from the net: front court (around the short service line)
BACK_DEPTH = 4.6  # beyond this: rear court

HEAT_X0, HEAT_X1 = -1.0, COURT_WIDTH + 1.0
HEAT_Y0, HEAT_Y1 = -2.0, COURT_LENGTH + 2.0
HEAT_CELL = 0.5


def fill_gaps(values: np.ndarray) -> np.ndarray:
    """Linear interpolation over NaN rows (edges are held)."""
    out = values.astype(np.float64).copy()
    flat = out.reshape(len(out), -1)
    idx = np.arange(len(out))
    for c in range(flat.shape[1]):
        col = flat[:, c]
        ok = ~np.isnan(col)
        if ok.sum() == 0:
            col[:] = 0.0
        elif ok.sum() < len(col):
            col[~ok] = np.interp(idx[~ok], idx[ok], col[ok])
    return out


def smooth(values: np.ndarray, fps: float, window_s: float = 0.4) -> np.ndarray:
    n = len(values)
    if n < 7:
        return values.copy()
    med = median_filter(values, size=(5,) + (1,) * (values.ndim - 1), mode="nearest")
    win = max(5, int(round(window_s * fps)) | 1)
    win = min(win, n if n % 2 else n - 1)
    return savgol_filter(med, win, 2, axis=0, mode="interp")


def reject_outliers(
    pos: np.ndarray, fps: float, window_s: float = 0.6, thresh_m: float = 0.6, passes: int = 2
) -> np.ndarray:
    """Drop raw positions far from a rolling median.

    The ground position comes from the feet projected through a floor
    homography: when a player jumps (smash, clear), the feet leave the floor
    and the projection shoots metres away from the camera for a few frames.
    Those samples are removed here and re-interpolated afterwards.
    """
    out = pos.astype(np.float64).copy()
    win = max(5, int(round(window_s * fps)) | 1)
    for _ in range(passes):
        if np.isnan(out).all():
            break
        filled = fill_gaps(out)
        base = median_filter(filled, size=(win, 1), mode="nearest")
        dev = np.linalg.norm(filled - base, axis=1)
        out[dev > thresh_m] = np.nan
    return out


def clamp_speed(pos: np.ndarray, fps: float, vmax: float = 7.0) -> np.ndarray:
    """Forward/backward speed limiter: no player covers more than ~7 m/s."""
    step = vmax / fps

    def run(p: np.ndarray) -> np.ndarray:
        q = p.copy()
        for i in range(1, len(q)):
            d = q[i] - q[i - 1]
            n = float(np.hypot(d[0], d[1]))
            if n > step:
                q[i] = q[i - 1] + d * (step / n)
        return q

    return (run(pos) + run(pos[::-1])[::-1]) / 2


def ground_contact(foot_img: np.ndarray, fps: float, window_s: float = 0.6) -> np.ndarray:
    """Remove jumps in image space before projecting to the floor.

    A jump makes the feet rise in the image for ~0.3-0.55 s (a jump smash) then
    come back down: a short dip of the image y coordinate. A grey closing (max then min
    filter) removes dips narrower than the window while keeping monotonic
    moves and longer excursions (lunges, real displacements) intact.
    """
    obs = ~np.isnan(foot_img[:, 0])
    if obs.sum() < 3:
        return foot_img
    filled = fill_gaps(foot_img)
    w = max(3, int(round(window_s * fps)) | 1)
    filled[:, 1] = grey_closing(filled[:, 1], size=w, mode="nearest")
    filled[~obs] = np.nan
    return filled


def stabilize(pos: np.ndarray, fps: float, v_still: float = 0.35, v_move: float = 1.2) -> np.ndarray:
    """Positions for display and movement stats: smoothed hard (1 s) while the player is
    (nearly) still, so a standing player neither shakes nor drifts, and lightly (0.3 s)
    as soon as he moves, so sprints keep their timing."""
    if len(pos) < 7:
        return pos.copy()
    heavy = smooth(pos, fps, 1.0)
    light = smooth(pos, fps, 0.3)
    v = np.linalg.norm(np.gradient(heavy, axis=0), axis=1) * fps
    v = smooth(v[:, None], fps, 0.5)[:, 0]
    w = np.clip((v - v_still) / (v_move - v_still), 0.0, 1.0)[:, None]
    return heavy * (1 - w) + light * w


def clean_trajectory(raw: np.ndarray, fps: float, vmax: float = 6.5) -> np.ndarray:
    """raw (n, 2) court positions with NaN gaps -> smooth, physically plausible trajectory."""
    pos = reject_outliers(raw, fps)
    pos = smooth(fill_gaps(pos), fps, 0.4)
    return clamp_speed(pos, fps, vmax)


def _mode_filter(labels: np.ndarray, win: int) -> np.ndarray:
    out = labels.copy()
    half = win // 2
    for i in range(len(labels)):
        seg = labels[max(0, i - half) : i + half + 1]
        vals, counts = np.unique(seg, return_counts=True)
        out[i] = vals[np.argmax(counts)]
    return out


@dataclass
class PlayerTrack:
    pid: int
    side: int  # 0 = side A, 1 = side B
    name: str
    team: str
    color: tuple[int, int, int]  # BGR
    pos: np.ndarray  # (n, 2) smoothed court position (m)
    observed: np.ndarray  # (n,) bool: detected on this frame
    bbox: np.ndarray  # (n, 4) raw bbox, NaN when not detected
    kpts: np.ndarray  # (n, 17, 3) raw keypoints, NaN when not detected
    foot_img: np.ndarray = field(default=None)  # (n, 2) pixels
    view: np.ndarray = field(default=None)  # (n, 2) court position for display / movement stats (steady)
    view_img: np.ndarray = field(default=None)  # (n, 2) pixels of `view`
    motion: np.ndarray = field(default=None)  # (n,) m/s, reactive: stillness tests of the event analysis
    height_px: np.ndarray = field(default=None)  # (n,) player height in pixels
    speed: np.ndarray = field(default=None)  # (n,) m/s
    dist_cum: np.ndarray = field(default=None)  # (n,) metres
    energy: np.ndarray = field(default=None)  # (n,) 0..100 (game-style gauge)

    def finalize(self, court: Court, fps: float) -> None:
        n = len(self.pos)
        dt = 1.0 / fps
        self.foot_img = court.to_image(self.pos)
        h = self.bbox[:, 3] - self.bbox[:, 1]
        self.height_px = smooth(fill_gaps(h[:, None]), fps, 0.6)[:, 0]
        if n > 2:
            vel = np.gradient(self.pos, axis=0) * fps
        else:
            vel = np.zeros_like(self.pos)
        speed = np.linalg.norm(vel, axis=1)
        self.motion = np.clip(smooth(speed[:, None], fps, 0.3)[:, 0], 0, 9.0)
        # shown speed, distance and energy: from the steady position, and 0 below the
        # noise of the foot detection (a player waiting on the spot is not moving)
        self.view = stabilize(self.pos, fps)
        self.view_img = court.to_image(self.view)
        vv = np.linalg.norm(np.gradient(self.view, axis=0), axis=1) * fps if n > 2 else np.zeros(n)
        speed = np.clip(smooth(vv[:, None], fps, 0.3)[:, 0], 0, 9.0)
        speed = np.where(speed < REST_SPEED, 0.0, speed)
        self.speed = speed
        moving = np.where(speed > REST_SPEED, speed, 0.0)
        self.dist_cum = np.cumsum(moving * dt)
        e = np.empty(n)
        cur = 100.0
        for i, s in enumerate(speed):
            if s > 0.4:  # drain grows faster than linearly with speed (sprints cost a lot)
                cur -= 0.9 * s**1.6 * dt
            if s < 0.9:  # recover when (almost) standing still
                cur += 1.8 * (1 - s / 0.9) * dt
            cur = float(np.clip(cur, 5.0, 100.0))
            e[i] = cur
        self.energy = e


@dataclass
class Analysis:
    fps: float
    n_frames: int
    width: int
    height: int
    mode: str  # "singles" | "doubles"
    court: Court
    players: list[PlayerTrack]
    team_names: list[str]
    init_frame: int
    formations: np.ndarray | None = None  # (2, n) int: 0 transition, 1 front-back, 2 side-by-side
    # phase 2 (shuttle): filled by events.analyze_events when the shuttle is tracked
    shuttle_xy: np.ndarray | None = None  # (n, 2) cleaned image positions (NaN when unseen)
    rallies: list | None = None  # list[events.Rally]
    timeline: dict | None = None  # per-frame rally state, see EventAnalyzer.timeline
    camera: object | None = None  # camera.Camera (3D calibration), when the shuttle is tracked
    coach: dict | None = None  # phase 3: coach.Coach.report() (point explanations, feedback)
    # a sport scored like tennis (sports.Sport.match): the format its score follows
    match_format: object | None = None  # tennis_scoring.MatchFormat | None (None: rally points)
    # edited videos (takes.py): frames shot by the main camera, and where the takes are
    on_air: np.ndarray | None = None  # (n,) bool; None: the whole video is one take of one camera
    takes: dict | None = None  # {"cuts": [s, ...], "off_air": [[s, s], ...]}

    FORMATION_KEYS = ("transition", "front_back", "side_by_side")

    def compute_formations(self) -> None:
        if self.mode != "doubles":
            return
        n = self.n_frames
        out = np.zeros((2, n), dtype=np.int8)
        for side in (0, 1):
            a, b = [p for p in self.players if p.side == side]
            dx = np.abs(a.pos[:, 0] - b.pos[:, 0])
            dy = np.abs(np.abs(a.pos[:, 1] - NET_Y) - np.abs(b.pos[:, 1] - NET_Y))
            lab = np.zeros(n, dtype=np.int8)
            lab[(dy > 1.3) & (dy > dx * 1.1)] = 1
            lab[(dx > 1.3) & (dx > dy * 1.1)] = 2
            # decimate before the mode filter to keep it cheap
            step = max(1, int(self.fps // 10))
            coarse = _mode_filter(lab[::step], max(3, int(0.8 * self.fps / step) | 1))
            out[side] = np.repeat(coarse, step)[:n]
        self.formations = out

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        fps = self.fps
        n = self.n_frames
        players = []
        for p in self.players:
            depth = np.abs(p.pos[:, 1] - NET_Y)
            zones = {
                "front": float(np.mean(depth < FRONT_DEPTH)),
                "mid": float(np.mean((depth >= FRONT_DEPTH) & (depth <= BACK_DEPTH))),
                "back": float(np.mean(depth > BACK_DEPTH)),
            }
            moving = p.speed > REST_SPEED
            sprint = p.speed > SPRINT_SPEED
            sprint_starts = int(np.sum(np.diff(sprint.astype(np.int8)) == 1))
            nx = int(round((HEAT_X1 - HEAT_X0) / HEAT_CELL))
            ny = int(round((HEAT_Y1 - HEAT_Y0) / HEAT_CELL))
            heat, _, _ = np.histogram2d(
                p.pos[:, 0], p.pos[:, 1], bins=[nx, ny], range=[[HEAT_X0, HEAT_X1], [HEAT_Y0, HEAT_Y1]]
            )
            heat = heat / max(heat.sum(), 1)
            step = max(1, int(round(fps / 5)))
            track = [
                [
                    round(i / fps, 2),
                    round(float(p.pos[i, 0]), 2),
                    round(float(p.pos[i, 1]), 2),
                    round(float(p.speed[i]), 2),
                ]
                for i in range(0, n, step)
            ]
            players.append(
                {
                    "pid": p.pid,
                    "name": p.name,
                    "team": p.team,
                    "side": p.side,
                    "color": "#%02x%02x%02x" % (p.color[2], p.color[1], p.color[0]),
                    "distance_m": round(float(p.dist_cum[-1]), 1),
                    "avg_speed_kmh": round(float(p.speed[moving].mean() * 3.6) if moving.any() else 0.0, 1),
                    "max_speed_kmh": round(float(np.percentile(p.speed, 99.5) * 3.6), 1),
                    "time_moving_pct": round(float(moving.mean() * 100), 1),
                    "sprints": sprint_starts,
                    "energy_min": round(float(p.energy.min()), 1),
                    "energy_end": round(float(p.energy[-1]), 1),
                    "detection_rate_pct": round(float(p.observed.mean() * 100), 1),
                    "zones": {k: round(v * 100, 1) for k, v in zones.items()},
                    "heatmap": {
                        "x0": HEAT_X0,
                        "y0": HEAT_Y0,
                        "cell": HEAT_CELL,
                        "nx": nx,
                        "ny": ny,
                        "values": np.round(heat, 5).tolist(),
                    },
                    "track": track,
                }
            )
        teams = []
        for side in (0, 1):
            members = [p for p in self.players if p.side == side]
            t = {
                "side": side,
                "name": self.team_names[side],
                "players": [p.pid for p in members],
                "distance_m": round(float(sum(p.dist_cum[-1] for p in members)), 1),
            }
            if self.formations is not None:
                f = self.formations[side]
                t["formations_pct"] = {
                    k: round(float(np.mean(f == i) * 100), 1) for i, k in enumerate(self.FORMATION_KEYS)
                }
            teams.append(t)
        return {
            "version": 1,
            "fps": fps,
            "n_frames": n,
            "duration_s": round(n / fps, 2),
            "width": self.width,
            "height": self.height,
            "mode": self.mode,
            "init_frame": self.init_frame,
            "court_corners": self.court.to_json(),
            "players": players,
            "teams": teams,
        }

    # ------------------------------------------------------------- persistence
    def save_arrays(self, path) -> None:
        arrays = {
            "pos": np.stack([p.pos for p in self.players]),
            "observed": np.stack([p.observed for p in self.players]),
            "bbox": np.stack([p.bbox for p in self.players]),
            "kpts": np.stack([p.kpts for p in self.players]).astype(np.float32),
            "speed": np.stack([p.speed for p in self.players]),
            "energy": np.stack([p.energy for p in self.players]),
        }
        if self.formations is not None:
            arrays["formations"] = self.formations
        np.savez_compressed(path, **arrays)

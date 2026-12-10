"""3D replay of a moment of the match: everything the analysis knows, in court metres.

What is measured vs estimated (one fixed camera):
- players: ground position from the ankles (homography, as everywhere else); the body is
  lifted to 3D by putting each keypoint on the vertical plane that faces the camera and
  goes through the player's feet (lift_keypoints). That is faithful as seen from the
  camera but flat. body_3d then gives it back some depth, moving joints along their own
  viewing ray only (so the picture seen from the camera does not change): the part of
  the shoulders and hips that the camera sees edge-on is put in depth, turned as for a
  player facing the net, and a foot on the floor goes where the floor is. It also drops
  keypoints that jump for a frame, puts back limbs exchanged left / right, smooths, and
  blends the pose across the moments where the player was not detected.
- shuttle: the fitted 3D flights (gravity + drag) where they are reliable. Elsewhere it
  flies the one free flight (same physics) that leaves the hitter's contact point and
  reaches the next contact, or the landing, in the time measured between the two: not
  measured, but continuous and plausible. Each frame says which it is.

The shuttle part needs the event analysis, so it is computed once at the end of the
pipeline and saved in scene.npz (with the camera); the players are read from tracks.npz.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from . import sports
from .camera import Camera
from .court import COURT_LENGTH, COURT_WIDTH
from .trajectory import CONTACT_Z, MAX_V0, simulate

SRC_NONE, SRC_FIT, SRC_PLANE, SRC_ROUGH, SRC_INTERP = 0, 1, 2, 3, 4
MAX_SPAN_S = 90.0  # longest interval served at once
KP_CONF = 0.3
# COCO keypoints: left / right pairs, arms (the fastest joints), and a standing body around
# the pelvis for a joint never seen (x to the right of a player facing +y, z up)
PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
ARMS = [7, 8, 9, 10]
DEFAULT_REL = np.array(
    [
        [0, 0.08, 0.66],
        [-0.03, 0.06, 0.69],
        [0.03, 0.06, 0.69],
        [-0.07, 0, 0.67],
        [0.07, 0, 0.67],
        [-0.19, 0, 0.5],
        [0.19, 0, 0.5],
        [-0.24, 0.05, 0.22],
        [0.24, 0.05, 0.22],
        [-0.24, 0.15, 0.02],
        [0.24, 0.15, 0.02],
        [-0.11, 0, 0],
        [0.11, 0, 0],
        [-0.13, 0.08, -0.45],
        [0.13, 0.08, -0.45],
        [-0.15, 0, -0.85],
        [0.15, 0, -0.85],
    ]
)
SHOULDER_W, HIP_W = (0.30, 0.46), (0.20, 0.34)  # plausible true widths (m)
ANKLE_Z = 0.08  # height of the ankle of a foot on the floor
FLOOR_SLOPE = 0.25  # the camera must look down at least this steeply (tan) to place a foot from the floor


# ------------------------------------------------------------------ shuttle in 3D
def bridge(p0, p1, n: int, fps: float) -> np.ndarray | None:
    """The free flight (gravity + air drag) from p0 to p1 in n frames: (n + 1, 3) positions.
    None when no plausible shuttle does it (too far for the time, or through the roof)."""
    if n < 1:
        return None
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    T = n / fps
    v = (p1 - p0) / T + np.array([0.0, 0.0, 0.5 * 9.81 * T])  # the answer without air
    eps = 0.05
    for _ in range(30):
        tries = np.stack([v, v + [eps, 0, 0], v + [0, eps, 0], v + [0, 0, eps]])
        end = simulate(np.repeat(p0[None], 4, axis=0), tries, n, fps)[:, -1]
        err = end[0] - p1
        if np.linalg.norm(err) < 0.02:
            break
        try:
            step = np.linalg.solve((end[1:] - end[0]).T / eps, err)
        except np.linalg.LinAlgError:
            return None
        size = float(np.linalg.norm(step))
        v = v - step * min(1.0, 25.0 / max(size, 1e-9))  # drag flattens the response: small steps
        if not np.isfinite(v).all() or np.linalg.norm(v) > 1.5 * MAX_V0:
            return None
    else:
        return None
    path = simulate(p0[None], v[None], n, fps)[0]
    if np.linalg.norm(v) > MAX_V0 or path[:, 2].max() > 9.0:
        return None
    return path


def _contact(players, h, n: int) -> np.ndarray:
    """Where a hit was played: above the hitter's feet, at the height the flight fit gave or
    the usual one for that kind of contact."""
    xy = players[h.pid].pos[min(h.frame, n - 1)]
    z = h.contact_z if h.flight_ok and h.contact_z > 0 else CONTACT_Z.get(h.contact, CONTACT_Z[""])[0]
    return np.array([xy[0], xy[1], z])


def shuttle_3d(analysis, ev, rallies, cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """(n, 3) shuttle position in court metres (NaN unknown) and (n,) source code per frame."""
    n = analysis.n_frames
    fps = analysis.fps
    pos = np.full((n, 3), np.nan, np.float32)
    src = np.zeros(n, np.int8)
    fitted = (analysis.timeline or {}).get("pos3d")
    players = {p.pid: p for p in analysis.players}
    for r in rallies:
        hits = list(r.hits)
        for i, h in enumerate(hits):
            last = i + 1 == len(hits)
            f1 = (r.landing_frame if r.landing_frame > h.frame else r.end) if last else hits[i + 1].frame
            f1 = min(f1, n - 1)
            if f1 <= h.frame:
                continue
            frames = np.arange(h.frame, f1 + 1)
            ok = np.isfinite(fitted[frames]).all(axis=1) if fitted is not None else np.zeros(len(frames), bool)
            if ok.mean() >= 0.6:
                # a reliable fit: what was measured, short holes filled
                pos[frames[ok]], src[frames[ok]] = fitted[frames[ok]], SRC_FIT
                _interp_gaps(pos, src, h.frame, f1, int(0.6 * fps))
                continue
            # no reliable fit: from where this flight starts (the end of the previous one when
            # it is known, so the path has no break) to where the shuttle is next touched
            start = pos[h.frame].astype(np.float64) if src[h.frame] != SRC_NONE else _contact(players, h, n)
            if last:
                end = (
                    None
                    if r.landing_court is None or r.landing_frame <= h.frame
                    else np.array([r.landing_court[0], r.landing_court[1], 0.0])
                )
            else:
                nxt = hits[i + 1]
                end = (
                    fitted[f1].astype(np.float64)
                    if fitted is not None and np.isfinite(fitted[f1]).all()
                    else _contact(players, nxt, n)
                )
            if end is None or not np.isfinite(start).all() or not np.isfinite(end).all():
                # the end of the rally was not seen: the rough flight while it stays around the court
                fl = ev.flights.get(h.frame)
                for f in frames:
                    q = fl.at(f) if fl is not None and fl.path is not None else None
                    if (
                        q is not None
                        and -0.05 <= q[2] <= 8.0
                        and -1.5 <= q[0] <= COURT_WIDTH + 1.5
                        and -2.0 <= q[1] <= COURT_LENGTH + 2.0
                    ):
                        pos[f], src[f] = q, SRC_ROUGH
                continue
            path = bridge(start, end, f1 - h.frame, fps)
            if path is None:  # no free flight fits the timing: straight to the next contact
                u = np.linspace(0.0, 1.0, len(frames))[:, None]
                path, code = start * (1 - u) + end * u, SRC_INTERP
            else:
                code = SRC_ROUGH
            pos[frames], src[frames] = path, code
        if r.landing_court is not None and 0 <= r.landing_frame < n:
            pos[r.landing_frame] = (r.landing_court[0], r.landing_court[1], 0.0)
            src[r.landing_frame] = max(src[r.landing_frame], SRC_INTERP)
    pos[:, 2] = np.where(np.isnan(pos[:, 2]), np.nan, np.maximum(pos[:, 2], 0.0))
    return pos, src


def _interp_gaps(pos: np.ndarray, src: np.ndarray, f0: int, f1: int, max_gap: int) -> None:
    known = [f for f in range(f0, f1 + 1) if src[f] != SRC_NONE]
    for a, b in zip(known, known[1:]):
        if 1 < b - a <= max_gap:
            for f in range(a + 1, b):
                u = (f - a) / (b - a)
                pos[f] = pos[a] * (1 - u) + pos[b] * u
                src[f] = SRC_INTERP


def save_scene(path: Path, analysis, ev, rallies, cam: Camera) -> None:
    pos, src = shuttle_3d(analysis, ev, rallies, cam)
    np.savez_compressed(
        path, K=cam.K, R=cam.R, t=cam.t, width=cam.width, height=cam.height, shuttle=pos, shuttle_src=src
    )


def load_camera(scene) -> Camera:
    return Camera(K=scene["K"], R=scene["R"], t=scene["t"], width=int(scene["width"]), height=int(scene["height"]))


# ------------------------------------------------------------------ players in 3D
def lift_keypoints(cam: Camera, kpts: np.ndarray, pos: np.ndarray, clamp: bool = True) -> np.ndarray:
    """(m, 17, 3) pixel keypoints + (m, 2) court positions -> (m, 17, 3) metres (NaN unseen).

    Each keypoint goes on the vertical plane facing the camera through the feet. `clamp`
    keeps every point above the floor."""
    c = cam.center
    Kinv = np.linalg.inv(cam.K)
    Rt = cam.R.T
    m = len(kpts)
    out = np.full((m, 17, 3), np.nan)
    g = np.concatenate([pos, np.zeros((m, 1))], axis=1)  # (m, 3)
    h = g - c
    h[:, 2] = 0
    h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)  # plane normal, horizontal
    uv1 = np.concatenate([kpts[..., :2], np.ones((m, 17, 1))], axis=2)
    d = uv1 @ Kinv.T @ Rt.T  # (m, 17, 3) ray directions
    den = np.einsum("mkj,mj->mk", d, h)
    num = np.einsum("mj,mj->m", g - c, h)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = num / den
    ok = (kpts[..., 2] > KP_CONF) & np.isfinite(s) & (s > 0) & ~np.isnan(pos).any(axis=1)[:, None]
    pts = c + s[..., None] * d
    out[ok] = pts[ok]
    if clamp:
        out[..., 2] = np.where(np.isnan(out[..., 2]), np.nan, np.maximum(out[..., 2], 0.0))
    return out


def _odd(x: float) -> int:
    return max(3, int(round(x)) | 1)


def _window(v: np.ndarray, win: int, fn) -> np.ndarray:
    """fn (nanmedian, nanmean) over a centred window of `win` frames along the first axis."""
    half = win // 2
    pad = np.pad(v, [(half, half)] + [(0, 0)] * (v.ndim - 1), constant_values=np.nan)
    w = np.lib.stride_tricks.sliding_window_view(pad, win, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # windows without any value
        return fn(w, axis=-1)


def _fill(v: np.ndarray) -> np.ndarray:
    """Linear interpolation of the NaNs along the first axis, edges held. Columns without
    any value stay NaN."""
    out = v.reshape(len(v), -1).copy()
    idx = np.arange(len(out))
    for k in range(out.shape[1]):
        ok = np.isfinite(out[:, k])
        if ok.any() and not ok.all():
            out[:, k] = np.interp(idx, idx[ok], out[ok, k])
    return out.reshape(v.shape)


def _smooth(v: np.ndarray, win: int) -> np.ndarray:
    return savgol_filter(v, win, 2, axis=0, mode="nearest") if len(v) >= win else v


def body_3d(cam: Camera, kpts: np.ndarray, pos: np.ndarray, side: int, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """One player's body in 3D over consecutive frames.

    (m, 17, 3) pixel keypoints + (m, 2) ground positions -> (m, 17, 3) joints in court
    metres, complete on every frame (all NaN when the player was never seen), and (m,) bool:
    the frames where the body was really observed (the others are blended)."""
    m = len(kpts)
    flat = lift_keypoints(cam, kpts, pos, clamp=False)
    seen = np.isfinite(flat[:, [5, 6, 11, 12]]).all(axis=(1, 2))
    if seen.sum() < 2:
        return np.full((m, 17, 3), np.nan), seen
    c = cam.center
    root = flat[:, [11, 12]].mean(axis=1)
    rel = flat - root[:, None]
    # limbs exchanged left / right for a few frames: closer to the usual pose once swapped back
    ref = _window(rel, _odd(0.5 * fps), np.nanmedian)
    for left, right in PAIRS:
        keep = np.linalg.norm(rel[:, left] - ref[:, left], axis=1) + np.linalg.norm(
            rel[:, right] - ref[:, right], axis=1
        )
        swap = np.linalg.norm(rel[:, left] - ref[:, right], axis=1) + np.linalg.norm(
            rel[:, right] - ref[:, left], axis=1
        )
        flip = np.isfinite(keep) & np.isfinite(swap) & (swap < 0.6 * keep) & (keep - swap > 0.15)
        rel[flip, left], rel[flip, right] = rel[flip, right], rel[flip, left].copy()
    # keypoints that jump away for a frame or two (another player's limb, the racket);
    # the arms get more room: a racket swing is not a mistake
    win = _odd(0.3 * fps)
    dev = np.linalg.norm(rel - _window(rel, win, np.nanmedian), axis=2)
    limit = np.maximum(0.25, 4 * _window(dev, win, np.nanmedian))
    limit[:, ARMS] = np.maximum(0.6, limit[:, ARMS] * 1.25)
    with np.errstate(invalid="ignore"):
        rel[dev > limit] = np.nan
    flat = root[:, None] + rel
    # ---- depth: every joint moves along its own viewing ray, the picture stays the same
    ray = flat - c
    dist = np.linalg.norm(ray, axis=2, keepdims=True)
    ray = ray / np.maximum(dist, 1e-6)
    look = np.concatenate([pos - c[:2], np.zeros((m, 1))], axis=1)
    look /= np.maximum(np.linalg.norm(look, axis=1, keepdims=True), 1e-6)
    # right-hand side of a player facing the net; `lean`: how much the camera looks along
    # that player's shoulder line (0: seen from the front or the back, nothing is hidden)
    lean = look[:, 0] * (1.0 if side == 0 else -1.0)
    smooth_w = _odd(0.3 * fps)
    delta = np.zeros((m, 17))
    for (left, right), (lo, hi) in (((5, 6), SHOULDER_W), ((11, 12), HIP_W)):
        w = np.linalg.norm(flat[:, right] - flat[:, left], axis=1)
        true = float(np.clip(np.nanpercentile(w, 90), lo, hi)) if np.isfinite(w).sum() >= 5 else (lo + hi) / 2
        with np.errstate(invalid="ignore"):
            hidden = 0.5 * np.sqrt(np.clip(true**2 - w**2, 0.0, None))  # half of what is seen edge-on
        hidden = np.where(np.abs(lean) >= 0.25, np.sign(lean) * hidden, 0.0)
        hidden = np.nan_to_num(_window(hidden, smooth_w, np.nanmean))
        delta[:, right], delta[:, left] = hidden, -hidden
    delta[:, [7, 9]] = delta[:, [5]]  # each arm hangs from its shoulder
    delta[:, [8, 10]] = delta[:, [6]]
    for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
        d_ank = delta[:, hip].copy()
        # a foot on the floor is where the floor is, if the camera looks down enough to tell
        # height from depth
        with np.errstate(invalid="ignore", divide="ignore"):
            slope = -ray[:, ankle, 2] / np.maximum(np.linalg.norm(ray[:, ankle, :2], axis=1), 1e-6)
            floor = (ANKLE_Z - c[2]) / ray[:, ankle, 2] - dist[:, ankle, 0]
            ok = (slope >= FLOOR_SLOPE) & (flat[:, ankle, 2] < 0.3) & (np.abs(floor) <= 0.5)
        d_ank[ok] = floor[ok]
        d_ank = np.nan_to_num(_window(d_ank, _odd(0.2 * fps), np.nanmean))
        delta[:, ankle] = d_ank
        delta[:, knee] = 0.5 * (delta[:, hip] + d_ank)
    flat = flat + delta[..., None] * ray
    root = flat[:, [11, 12]].mean(axis=1)
    rel = flat - root[:, None]
    # ---- complete and smooth: the pose (around the pelvis) and the pelvis (around the feet)
    rel = _fill(rel)
    never = ~np.isfinite(rel).all(axis=(0, 2))
    rel[:, never] = DEFAULT_REL[never] * (1.0 if side == 0 else np.array([-1.0, -1.0, 1.0]))
    body, arms = _odd(0.23 * fps), _odd(0.13 * fps)
    rel = _smooth(rel, body)
    rel[:, ARMS] = _smooth(_fill(flat - root[:, None])[:, ARMS], arms) if not never[ARMS].any() else rel[:, ARMS]
    off = _smooth(_fill(root[:, :2] - pos), _odd(0.25 * fps))  # the pelvis follows the (steady) feet
    height = _smooth(_fill(root[:, 2:3]), _odd(0.2 * fps))
    root = np.concatenate([pos + off, height], axis=1)
    joints = root[:, None] + rel
    joints[..., 2] = np.maximum(joints[..., 2], 0.02)
    return joints, seen


# ------------------------------------------------------------------ JSON for the viewer
def _r(v, nd=3):
    return None if v is None or not np.all(np.isfinite(v)) else [round(float(x), nd) for x in np.ravel(v)]


def _flat(j: np.ndarray) -> list:
    return [round(float(v), 2) if np.isfinite(v) else None for v in np.ravel(j)]


def build(job_dir: Path, stats: dict, t0: float, t1: float) -> dict:
    scene = np.load(job_dir / "scene.npz")
    tracks = np.load(job_dir / "tracks.npz")
    cam = load_camera(scene)
    fps = float(stats["fps"])
    n = int(stats["n_frames"])
    t0 = max(0.0, t0)
    t1 = min(n / fps, max(t1, t0 + 0.5), t0 + MAX_SPAN_S)
    step = max(1, int(round(fps / 30)))  # 60 fps videos are sent at 30 fps
    frames = np.arange(int(t0 * fps), min(n, int(t1 * fps) + 1), step)
    out_fps = fps / step
    # the bodies are rebuilt at the video's own rate, with a margin for the filters
    pad = int(round(1.0 * fps))
    lo, hi = (max(0, int(frames[0]) - pad), min(n, int(frames[-1]) + pad + 1)) if len(frames) else (0, 0)

    players = []
    observed = 0
    for p in stats["players"]:
        pid = p["pid"]
        pos = tracks["pos"][pid][lo:hi]
        joints, seen = body_3d(cam, tracks["kpts"][pid][lo:hi].astype(np.float64), pos, p["side"], fps)
        joints, seen, pos = joints[frames - lo], seen[frames - lo], pos[frames - lo]
        observed += int(seen.sum())
        players.append(
            {
                "pid": pid,
                "name": p["name"],
                "side": p["side"],
                "color": p["color"],
                "pos": [_r(v, 2) for v in pos],
                # 17 x 3 values per frame; null when the player was never seen in this moment
                "joints": [_flat(j) if np.isfinite(j).all() else None for j in joints],
            }
        )
    sh = scene["shuttle"][frames]
    src = scene["shuttle_src"][frames]

    ev = stats.get("events") or {}
    rallies, hits = [], []
    prev_score = list(ev.get("score_start") or [0, 0])
    for r in ev.get("rallies", []):
        before = prev_score
        prev_score = r["score_after"]
        if r["end_t"] < t0 - 3 or r["start_t"] > t1 + 3:
            continue
        rallies.append(
            {
                k: r.get(k)
                for k in (
                    "index",
                    "key",
                    "start_t",
                    "end_t",
                    "winner_side",
                    "reason",
                    "landing",
                    "landing_in",
                    "landing_t",
                    "score_after",
                )
            }
            | {"score_before": before}
        )
        for h in r["hits"]:
            if t0 - 1 <= h["t"] <= t1 + 1:
                hits.append({k: h.get(k) for k in ("t", "pid", "side", "shot", "speed_kmh", "inferred", "contact_z")})
    coach = {pt["rally"]: pt for pt in (stats.get("coach") or {}).get("points", [])}
    for r in rallies:
        pt = coach.get(r["index"])
        r["headline"] = pt["headline"] if pt else None

    centre = cam.center
    fwd = cam.R[2]
    # the court of the sport the job was analysed as: the 3D replay draws its box and its net
    profile = sports.sport((stats.get("settings") or {}).get("sport") or "badminton")
    spec = profile.court
    return {
        "version": 1,
        "sport": profile.id,
        "fps": round(out_fps, 3),
        "t0": round(float(frames[0] / fps), 3) if len(frames) else t0,
        "n": int(len(frames)),
        "mode": stats.get("mode", "doubles"),
        "teams": stats.get("team_names") or [t["name"] for t in stats.get("teams", [])],
        "court": {
            "width": spec.width,
            "length": spec.length,
            "net_y": spec.net_y,
            "net_post_h": spec.net_post_h,
            "net_center_h": spec.net_center_h,
        },
        "camera": {
            "position": _r(centre, 2),
            "target": _r(centre + fwd * 10, 2),
            "up": _r(-cam.R[1], 3),
            "fov": round(float(np.degrees(2 * np.arctan(cam.height / 2 / cam.f))), 2),
            "aspect": round(cam.width / cam.height, 4),
        },
        "players": players,
        "shuttle": [_r(v, 3) for v in sh],
        "shuttle_src": [int(v) for v in src],
        "hits": hits,
        "rallies": rallies,
        "quality": {
            # frames where the body was really seen (it is blended across the others)
            "joints_pct": round(100 * observed / max(1, len(frames) * len(players)), 1),
            "shuttle_fit_pct": round(100 * float(np.mean(src == SRC_FIT)), 1) if len(src) else 0,
            "shuttle_est_pct": round(100 * float(np.mean((src != SRC_NONE) & (src != SRC_FIT))), 1) if len(src) else 0,
        },
    }

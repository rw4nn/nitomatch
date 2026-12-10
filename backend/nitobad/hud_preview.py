"""Live preview of the HUD before the analysis.

The real HudRenderer draws on a real frame of the video, so what the user
sees while customising is exactly what the final video will look like. The
players come from a pose detection on that frame (cached); the rally is
simulated: a smash in flight (shuttle reticle, 3D shadow and predicted
landing, shot pop-up) or the end of a point (landing marker, point banner).
"""

from __future__ import annotations

import copy
import threading
from collections import OrderedDict

import cv2
import numpy as np

from .analysis import Analysis, PlayerTrack
from .camera import Camera
from .coach import load_knowledge
from .court import Court
from .courts import BADMINTON, CourtSpec
from .detect import Detection, PoseDetector
from .events import Hit, Rally
from .hud import HudOptions, HudRenderer, TextRenderer, player_colors
from .i18n import shot_label, strings
from .tracker import TrackerConfig, chosen_players, initial_players
from .trajectory import simulate
from .video import read_frame

MAX_W = 1280
_cache: OrderedDict = OrderedDict()  # (video, t) -> (small frame, scale, detections at full resolution)
_lock = threading.Lock()
_text = TextRenderer()  # shared sprite cache, used under _lock


def _frame_and_people(video, t: float, detect: bool) -> tuple[np.ndarray, float, list[Detection] | None]:
    key = (str(video), round(float(t), 2))
    with _lock:
        hit = _cache.get(key)
        if hit is not None and (hit[2] is not None or not detect):
            _cache.move_to_end(key)
            return hit
    frame = read_frame(video, t)
    scale = min(1.0, MAX_W / frame.shape[1])
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    dets = PoseDetector.shared().detect([frame])[0] if detect else None
    with _lock:
        _cache[key] = (small, scale, dets)
        while len(_cache) > 6:
            _cache.popitem(last=False)
    return small, scale, dets


def _scaled(d: Detection, s: float, court: Court) -> Detection:
    e = copy.copy(d)
    e.bbox = d.bbox * s
    e.kpts = d.kpts.copy()
    e.kpts[:, :2] *= s
    e.foot_img = d.foot_img * s
    e.court = court.to_court(e.foot_img)
    return e


def _synthetic_people(pps: int, spec: CourtSpec = BADMINTON) -> list[np.ndarray]:
    """Typical positions (court metres) when nobody was detected."""
    w, ny = spec.width, spec.net_y
    if pps == 1:
        return [np.array([w / 2, ny - 3.3]), np.array([w / 2, ny + 3.3])]
    return [
        np.array([0.28 * w, ny - 2.4]),
        np.array([0.72 * w, ny - 4.6]),
        np.array([0.70 * w, ny + 2.1]),
        np.array([0.30 * w, ny + 4.5]),
    ]


def build(
    video,
    fps: float,
    corners,
    mode: str,
    t: float,
    team_names,
    player_names,
    hud: dict,
    scene: str = "rally",
    player_boxes=None,
    spec: CourtSpec | None = None,
    drag_l: float = 4.6,
) -> tuple[Analysis, np.ndarray, int]:
    spec = spec or BADMINTON
    o = HudOptions.from_dict(hud)
    frame, s, dets = _frame_and_people(video, t, detect=True)
    h, w = frame.shape[:2]
    court = Court(np.asarray(corners, dtype=np.float64) * s, spec)
    cam = Camera.calibrate(court, w, h)
    pps = 1 if mode == "singles" else 2
    n_players = 2 * pps
    txt = strings(o.lang)
    names = [
        (list(player_names or []) + [""] * 4)[k].strip() or (f"A{k + 1}" if k < pps else f"B{k - pps + 1}")
        for k in range(n_players)
    ]
    given = list(team_names or []) + ["", ""]
    teams = [(given[0] or "").strip() or txt["team_a"], (given[1] or "").strip() or txt["team_b"]]
    colors = player_colors(o, mode)

    # players: detected on this frame, else typical positions
    people = None
    if dets:
        sd = [_scaled(d, s, court) for d in dets]
        # the players chosen at setup when they are on this frame, else the usual pick
        init = (
            chosen_players(
                sd,
                [np.asarray(b, dtype=np.float64) * s for b in player_boxes or []],
                pps,
                TrackerConfig(players_per_side=pps),
            )
            if player_boxes
            else None
        )
        if init is None:
            init = initial_players(sd, pps, court.mirrored)
        if init is not None:
            people = [(sd[j].court, sd[j].bbox, sd[j].kpts) for _, j in init]
    if people is None:
        people = []
        for c in _synthetic_people(pps):
            foot = cam.project(np.array([c[0], c[1], 0.0]))
            head = cam.project(np.array([c[0], c[1], 1.75]))
            ph = max(10.0, float(foot[1] - head[1]))
            bbox = np.array([foot[0] - 0.22 * ph, foot[1] - ph, foot[0] + 0.22 * ph, foot[1]])
            people.append((c, bbox, np.full((17, 3), np.nan, np.float32)))

    n = int(round(1.6 * fps))
    i = n - 1
    k = np.arange(n)
    speeds = [2.6, 1.1, 3.4, 0.7]
    energy = [86, 71, 93, 38]
    dist = [212, 187, 240, 156]
    players = []
    for pid, (c, bbox, kp) in enumerate(people):
        ang = 1.9 * pid + 0.6
        d = np.array([np.cos(ang), np.sin(ang)])
        nrm = np.array([-d[1], d[0]])
        back = (i - k)[:, None] / fps
        pos = c - d * speeds[pid % 4] * 0.55 * back + nrm * 0.25 * np.sin(back * 3)
        p = PlayerTrack(
            pid=pid,
            side=0 if pid < pps else 1,
            name=names[pid],
            team=teams[0 if pid < pps else 1],
            color=colors[pid],
            pos=pos,
            observed=np.ones(n, bool),
            bbox=np.repeat(bbox[None], n, axis=0),
            kpts=np.repeat(np.asarray(kp)[None], n, axis=0),
        )
        p.foot_img = court.to_image(pos)
        p.view, p.view_img = pos, p.foot_img
        p.height_px = np.full(n, float(bbox[3] - bbox[1]))
        p.speed = p.motion = np.full(n, speeds[pid % 4])
        p.dist_cum = np.linspace(dist[pid % 4] - 3, dist[pid % 4], n)
        p.energy = np.full(n, float(energy[pid % 4]))
        players.append(p)

    a = Analysis(
        fps=fps, n_frames=n, width=w, height=h, mode=mode, court=court, players=players, team_names=teams, init_frame=0
    )
    if mode == "doubles":
        a.formations = np.stack([np.full(n, 2, np.int8), np.full(n, 1, np.int8)])

    # a smash by side B towards side A
    hitter = players[pps]
    contact = np.array([hitter.pos[i][0], hitter.pos[i][1], 2.7])
    target = np.array([spec.width * 0.3, spec.net_y - 4.2])
    hd = target - contact[:2]
    hd /= np.linalg.norm(hd)
    el = np.radians(-9.0)
    v0 = np.array([hd[0] * np.cos(el), hd[1] * np.cos(el), np.sin(el)]) * 62.0
    path = simulate(contact[None], v0[None], int(2 * fps), fps, drag_l=drag_l)[0]
    ground = int(np.argmax(path[:, 2] <= 0)) or len(path) - 1
    landing = path[ground, :2]
    live = scene != "point"
    hf = i - int(round(0.17 * fps)) if live else i - ground - int(round(0.5 * fps))
    end = hf + ground
    pos3d = np.full((n, 3), np.nan, np.float32)
    land3d = np.full((n, 3), np.nan, np.float32)
    shuttle_xy = np.full((n, 2), np.nan)
    if live:
        for f in range(max(0, hf), n):
            if f - hf < len(path) and path[f - hf, 2] > 0:
                pos3d[f] = path[f - hf]
                land3d[f] = (landing[0], landing[1], 1.0)
                shuttle_xy[f] = cam.project(path[f - hf])
    shots = 9
    hits = []
    # where the earlier shots were played (they fall before this short clip): rally path
    spots = {0: [(1.3, 2.1), (4.7, 4.8), (1.6, 5.4), (4.6, 1.7)], 1: [(4.8, 11.3), (1.5, 8.5), (4.3, 7.7), (1.4, 11.5)]}
    hit_pos = {}
    for j in range(shots - 1):  # the earlier shots of the rally, alternating sides
        side = (j + 1) % 2
        pl = players[side * pps + (j // 2) % pps]
        f = hf - int((shots - 1 - j) * 0.85 * fps)
        hits.append(Hit(frame=f, pid=pl.pid, side=side, score=1.0, shot="drive"))
        hit_pos[f] = np.array(spots[side][j // 2])
    hits.append(
        Hit(
            frame=hf,
            pid=hitter.pid,
            side=1,
            score=1.0,
            shot="smash",
            speed_kmh=243.0,
            contact="overhead",
            direction="down",
            flight_ok=True,
            contact_z=2.7,
        )
    )
    hit_pos[hf] = contact[:2].copy()
    r = Rally(
        index=0,
        start=hf - int(7.4 * fps),
        end=end if not live else i + int(fps),
        hits=hits,
        landing_frame=end if not live else -1,
        landing_court=(float(landing[0]), float(landing[1])) if not live else None,
        landing_in=True if not live else None,
        winner_side=1 if not live else -1,
        reason="winner" if not live else "",
        score_after=(12, 11) if not live else (12, 10),
    )
    a.rallies = [r]
    a.shuttle_xy = shuttle_xy
    score = np.tile(np.array([12, 10] if live else [12, 11], np.int32), (n, 1))
    a.timeline = {
        "rally_idx": np.full(n, 0 if live else -1, np.int32),
        "shots": np.full(n, shots, np.int32),
        "last_hit": np.full(n, len(hits) - 1, np.int32),
        "score": score,
        "hits": hits,
        "pos3d": pos3d,
        "landing3d": land3d,
        "hit_pos": hit_pos,
    }
    a.camera = cam
    kb = load_knowledge()
    hud_txt = {}
    for lang in ("fr", "en"):
        head = kb["points"]["outcome"]["winner"]["hud"][lang].format(shot=shot_label("smash", lang), player=hitter.name)
        hud_txt[lang] = f"{head}  ·  {kb['points']['causes']['open_court']['hud'][lang]}"
    a.coach = {"points": [{"rally": 0, "hud": hud_txt}]}
    return a, frame, i


def render(
    video,
    fps: float,
    corners,
    mode: str,
    t: float,
    team_names,
    player_names,
    hud: dict,
    scene: str = "rally",
    player_boxes=None,
    spec: CourtSpec | None = None,
    drag_l: float = 4.6,
) -> np.ndarray:
    a, frame, i = build(video, fps, corners, mode, t, team_names, player_names, hud, scene, player_boxes, spec, drag_l)
    with _lock:
        return HudRenderer(a, HudOptions.from_dict(hud), text=_text).render(frame.copy(), i)

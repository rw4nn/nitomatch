"""Video-game style HUD drawn on top of each frame.

Everything is drawn with OpenCV primitives and alpha blending restricted to
small regions of interest, plus cached Pillow text sprites, so a 1080p frame
renders in a few milliseconds.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import savgol_filter

from nitomatch.core.scoring import DEFAULT_FORMAT, POINT_NAMES

from .analysis import INTENSITY_FULL_SPEED, Analysis
from .config import env_raw
from .court import COURT_LENGTH, COURT_WIDTH, NET_Y, court_lines
from .detect import SKELETON
from .events import shuttle_speed
from .i18n import shot_details, shot_label, strings

# BGR colours
BG = (34, 24, 14)  # dark navy panel background
BG_LIGHT = (70, 52, 34)
WHITE = (245, 245, 245)
MUTED = (190, 175, 160)
DIM = (120, 105, 90)
ACCENT = (255, 210, 80)  # cyan accent
WARN = (80, 90, 255)
SHUTTLE = (90, 255, 220)  # lime-yellow reticle
IN_COLOR = (120, 230, 90)
OUT_COLOR = (70, 70, 255)

TEAM_COLORS = {
    "doubles": [(255, 216, 79), (166, 242, 92), (255, 140, 180), (71, 181, 255)],
    "singles": [(255, 216, 79), (71, 181, 255)],
}
THEMES = ("esport", "broadcast", "minimal")
CORNERS = ("TL", "TR", "BL", "BR")


def hex_bgr(value, default=None):
    """'#rrggbb' -> (b, g, r); anything else -> default."""
    if isinstance(value, str) and len(value) == 7 and value[0] == "#":
        try:
            r, g, b = int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)
            return (b, g, r)
        except ValueError:
            pass
    return default


def bgr_hex(c) -> str:
    return "#%02x%02x%02x" % (int(c[2]), int(c[1]), int(c[0]))


def mix(c1, c2, t: float):
    return tuple(int(round(a * (1 - t) + b * t)) for a, b in zip(c1, c2))


def luminance(c) -> float:
    b, g, r = (v / 255 for v in c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _rel_lum(c) -> float:
    def lin(v):
        v = v / 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    b, g, r = c
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast(c1, c2) -> float:
    """WCAG contrast ratio (1 .. 21)."""
    l1, l2 = sorted((_rel_lum(c1), _rel_lum(c2)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


FONT_CANDIDATES = [
    env_raw("FONT") or "",
    "C:/Windows/Fonts/bahnschrift.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


# ---------------------------------------------------------------------- text
class TextRenderer:
    def __init__(self) -> None:
        self.path = next((p for p in FONT_CANDIDATES if p and Path(p).exists()), None)
        self.fonts: dict[tuple[int, str], ImageFont.FreeTypeFont] = {}
        self.cache: OrderedDict = OrderedDict()

    def font(self, size: int, weight: str) -> ImageFont.ImageFont:
        key = (size, weight)
        if key not in self.fonts:
            if self.path is None:
                f = ImageFont.load_default(size=size)
            else:
                f = ImageFont.truetype(self.path, size)
                try:  # Bahnschrift is a variable font
                    names = [n.decode() if isinstance(n, bytes) else n for n in f.get_variation_names()]
                    want = {"bold": "Bold", "semi": "SemiBold", "regular": "Regular", "cond": "SemiBold Condensed"}[
                        weight
                    ]
                    if want in names:
                        f.set_variation_by_name(want)
                except Exception:
                    pass
            self.fonts[key] = f
        return self.fonts[key]

    def sprite(self, text: str, size: int, weight: str) -> np.ndarray:
        key = (text, size, weight)
        hit = self.cache.get(key)
        if hit is not None:
            self.cache.move_to_end(key)
            return hit
        f = self.font(size, weight)
        x0, y0, x1, y1 = f.getbbox(text)
        asc, desc = f.getmetrics()
        w = max(1, x1 - min(0, x0) + 2)
        # Fixed headroom so capital accents (É, À) are not clipped and the
        # baseline stays at the same place whatever the string.
        pad = int(np.ceil(size * 0.22))
        h = asc + desc + pad
        im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im).text((-min(0, x0) + 1, pad), text, font=f, fill=255)
        arr = np.asarray(im, dtype=np.float32)[pad // 2 :] / 255.0
        self.cache[key] = arr
        if len(self.cache) > 3000:
            self.cache.popitem(last=False)
        return arr

    def size(self, text: str, size: int, weight: str = "bold") -> tuple[int, int]:
        a = self.sprite(text, size, weight)
        return a.shape[1], a.shape[0]

    def draw(
        self,
        img: np.ndarray,
        text: str,
        x: float,
        y: float,
        size: int,
        color,
        weight: str = "bold",
        anchor: str = "lt",
        opacity: float = 1.0,
    ) -> tuple[int, int]:
        """anchor: horizontal l/m/r + vertical t/m/b."""
        mask = self.sprite(text, size, weight)
        h, w = mask.shape
        x = x - (w / 2 if anchor[0] == "m" else w if anchor[0] == "r" else 0)
        y = y - (h / 2 if anchor[1] == "m" else h if anchor[1] == "b" else 0)
        blend_mask(img, mask, int(round(x)), int(round(y)), color, opacity)
        return w, h


# ------------------------------------------------------------------ blending
def blend_mask(img: np.ndarray, mask: np.ndarray, x: int, y: int, color, opacity: float = 1.0) -> None:
    H, W = img.shape[:2]
    h, w = mask.shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    # per-pixel blend in OpenCV (C), ~5x faster than float numpy arithmetic
    m = mask[y0 - y : y1 - y, x0 - x : x1 - x]
    if opacity != 1.0:
        m = m * np.float32(opacity)
    m = np.ascontiguousarray(m, dtype=np.float32)
    roi = img[y0:y1, x0:x1]
    solid = np.empty_like(roi)
    solid[:] = color
    img[y0:y1, x0:x1] = cv2.blendLinear(roi, solid, 1.0 - m, m)


def blend_rect(img: np.ndarray, x: int, y: int, w: int, h: int, color, alpha: float) -> None:
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    if alpha >= 0.999:
        roi[:] = color
        return
    solid = np.empty_like(roi)
    solid[:] = color
    img[y0:y1, x0:x1] = cv2.addWeighted(roi, 1.0 - alpha, solid, alpha, 0.0)


def blend_round_rect(
    img: np.ndarray, x: int, y: int, w: int, h: int, r: int, color, alpha: float, top_only: bool = False
) -> None:
    """Translucent rectangle with rounded corners (only the top ones with top_only)."""
    if alpha <= 0 or w <= 0 or h <= 0:
        return
    r = int(max(0, min(r, w // 2, h // 2)))
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (w - 1, h - 1 if top_only else h - 1 - r), 255, -1)
    for cx, cy in ((r, r), (w - 1 - r, r)) + (() if top_only else ((r, h - 1 - r), (w - 1 - r, h - 1 - r))):
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    if top_only:
        cv2.rectangle(mask, (0, h - r - 1), (w - 1, h - 1), 255, -1)
    blend_mask(img, mask.astype(np.float32) / 255.0, x, y, color, alpha)


def _pts(pts: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(pts) * 16).astype(np.int32).reshape(-1, 1, 2)


def aa_poly(img, pts, color, thickness=1, closed=False) -> None:
    cv2.polylines(img, [_pts(pts)], closed, color, max(1, int(round(thickness))), cv2.LINE_AA, shift=4)


def aa_line(img, p0, p1, color, thickness=1) -> None:
    cv2.line(
        img,
        tuple(np.round(np.asarray(p0) * 16).astype(int)),
        tuple(np.round(np.asarray(p1) * 16).astype(int)),
        color,
        max(1, int(round(thickness))),
        cv2.LINE_AA,
        shift=4,
    )


def fill_poly(img, pts, color) -> None:
    cv2.fillPoly(img, [_pts(pts)], color, cv2.LINE_AA, shift=4)


def fmt_time(t: float) -> str:
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m):02d}:{s:05.2f}"


def tennis_point_labels(points, tiebreak: bool, fmt=DEFAULT_FORMAT) -> tuple[str, str, str]:
    """The two big numbers of a tennis score, and the note to put between them (a key of the
    HUD strings): a tie-break shows plain counts, 40-40 with no advantage is a deciding point."""
    a, b = int(points[0]), int(points[1])
    if tiebreak:
        return str(a), str(b), "tiebreak"
    if fmt.no_ad and a >= 3 and b >= 3:
        return POINT_NAMES[3], POINT_NAMES[3], "deciding"
    return POINT_NAMES[min(a, 3)], POINT_NAMES[min(b, 3)], ""


SMASH_RADAR_S = 2.0  # how long the smash radar shows a speed (never under a second)
SMASH_RADAR_MAX_KMH = 400  # full scale of its gauge


def radar_smash(smashes: list, i: int, fps: float):
    """The smash the radar shows at frame i: the last one hit, for SMASH_RADAR_S seconds
    (a new smash takes its place at once). `smashes`: hits sorted by frame."""
    last = None
    for h in smashes:
        if h.frame > i:
            break
        last = h
    return last if last is not None and i - last.frame < SMASH_RADAR_S * fps else None


# ------------------------------------------------------------------- options
@dataclass
class HudOptions:
    """Everything the user can customise in the HUD (the web UI has a live preview)."""

    lang: str = "fr"
    # ---- style
    theme: str = "esport"  # esport (brackets, neon) | broadcast (TV, rounded) | minimal
    accent: str = "#4fd8ff"  # panel frames and titles
    panel: str = "#0e1822"  # panel background
    text: str = "#f5f5f5"
    shuttle_color: str = "#dcff5a"
    opacity: float = 0.8  # panel opacity
    scale: float = 1.0  # HUD size
    color_by: str = "player"  # player: one colour per player | team: the pair shares its team colour
    player_colors: list = field(default_factory=list)  # '#rrggbb' in slot order (empty: defaults)
    team_colors: list = field(default_factory=lambda: ["#4fd8ff", "#ffb547"])
    # ---- layers
    show_labels: bool = True
    show_rings: bool = True
    show_trails: bool = True
    show_skeleton: bool = False
    show_map: bool = True
    show_cards: bool = True
    show_topbar: bool = True
    show_shuttle: bool = False  # shuttle reticle + trail (phase 2), off by default
    show_events: bool = True  # shot pop-ups, landing marker, point banner (phase 2)
    show_3d: bool = False  # shuttle shadow, height and predicted landing (phase 2b), off by default
    # ---- details
    show_rally_time: bool = True  # top bar panels
    show_shot_count: bool = True
    show_shuttle_panel: bool = True
    show_score: bool = True
    show_energy: bool = True  # energy gauge in name tags and cards
    show_card_stats: bool = True  # speed / distance row of the cards
    show_shot_labels: bool = True  # shot type flashing above the hitter
    show_shot_speed: bool = True
    show_landing: bool = True
    show_smash_radar: bool = True  # speed of the last smash, bottom right, for a couple of seconds
    show_banner: bool = True  # "POINT" banner at the end of a rally
    show_reason: bool = True  # why the point was won, in the banner (phase 3)
    show_formation: bool = True  # doubles formation under the map
    show_rally_path: bool = True  # map: numbered dot per shot of the point + arrow of the shot in flight
    # ---- layout
    topbar_pos: str = "left"  # left | center
    map_pos: str = "auto"  # auto | TL | TR | BL | BR
    cards_pos: str = "auto"
    # ---- club
    club_name: str = ""
    logo: str = ""  # asset id (data/assets/<id>.png)
    logo_pos: str = "TR"

    @classmethod
    def from_dict(cls, d: dict | None) -> "HudOptions":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def player_colors(o: HudOptions, mode: str) -> list[tuple[int, int, int]]:
    """BGR colour of every player slot (side A first)."""
    pps = 1 if mode == "singles" else 2
    defaults = TEAM_COLORS["singles" if pps == 1 else "doubles"]
    if o.color_by == "team":
        out = []
        for side in (0, 1):
            base = hex_bgr((list(o.team_colors) + ["", ""])[side], defaults[side * pps])
            out += [base] if pps == 1 else [base, mix(base, (255, 255, 255), 0.45)]
        return out
    given = list(o.player_colors or [])
    return [hex_bgr(given[k], defaults[k]) if k < len(given) else defaults[k] for k in range(2 * pps)]


def logo_path(asset_id: str) -> Path | None:
    from .config import DATA_DIR

    if not asset_id or any(c not in "0123456789abcdef" for c in asset_id):
        return None
    p = DATA_DIR / "assets" / f"{asset_id}.png"
    return p if p.exists() else None


# ------------------------------------------------------------------ renderer
class HudRenderer:
    def __init__(
        self, analysis: Analysis, options: HudOptions | None = None, text: "TextRenderer | None" = None
    ) -> None:
        self.a = analysis
        self.o = o = options or HudOptions()
        self.t = strings(o.lang)
        self.text = text or TextRenderer()
        W, H = analysis.width, analysis.height
        self.W, self.H = W, H
        base = max(0.5, max(W, H) / 1920) if W >= H else max(0.45, W / 1080)
        self.s = base * float(np.clip(o.scale, 0.6, 1.6))
        self.margin = int(22 * base)
        self._style()
        # player colours come from the HUD options (club / team colours)
        cols = player_colors(o, analysis.mode)
        for p in analysis.players:
            if p.pid < len(cols):
                p.color = cols[p.pid]
        self.has_events = bool(analysis.timeline and "hits" in analysis.timeline)
        self._label_pos: dict[int, tuple[float, float]] = {}
        if self.has_events:
            self.hits = analysis.timeline["hits"]
            self.rallies = analysis.rallies or []
            # where a shot was played, when it is not the hitter's position (HUD preview)
            self.hit_pos = analysis.timeline.get("hit_pos") or {}
            # what the smash radar reads: smashes whose speed was measured
            self.smashes = sorted(
                (h for h in self.hits if h.kind == "smash" and h.speed_kmh > 0 and not h.inferred),
                key=lambda h: h.frame,
            )
        self.cam = getattr(analysis, "camera", None)
        self.pos3d = analysis.timeline.get("pos3d") if self.has_events else None
        self.land3d = analysis.timeline.get("landing3d") if self.has_events else None
        # the shadow / height / predicted landing belong to the shuttle reticle group
        self.has_3d = self.cam is not None and self.pos3d is not None and o.show_3d and o.show_shuttle
        self.sxy = self._smooth_shuttle() if self.has_events else None
        self._load_logo()
        self._layout()
        self._build_map_background()

    def _smooth_shuttle(self) -> np.ndarray | None:
        """Shuttle positions for display: the detections jitter by a few pixels from
        frame to frame. Each piece of track is smoothed (quadratic Savitzky-Golay over
        ~0.3 s, i.e. locally a parabola, the shape of a flight), cut at every hit so
        the change of direction stays sharp; short gaps are filled and isolated
        detections are not shown."""
        a = self.a
        xy = a.shuttle_xy
        if xy is None:
            return None
        n = len(xy)
        out = np.full((n, 2), np.nan)
        idx = np.nonzero(~np.isnan(xy[:, 0]))[0]
        if not len(idx):
            return out
        hit_frames = np.array(sorted({h.frame for h in self.hits}), dtype=np.int64)
        gap = max(2, int(round(0.07 * a.fps)))

        def crosses_hit(f0: int, f1: int) -> bool:
            k = np.searchsorted(hit_frames, f0, side="right")
            return k < len(hit_frames) and hit_frames[k] <= f1

        runs, cur = [], [int(idx[0])]
        for f in idx[1:]:
            f = int(f)
            if f - cur[-1] <= gap and not crosses_hit(cur[-1], f - 1):
                cur.append(f)
            else:
                runs.append(cur)
                cur = [f]
        runs.append(cur)
        win = max(5, int(round(0.3 * a.fps)) | 1)
        for run in runs:
            if len(run) < 3:
                continue
            fr = np.arange(run[0], run[-1] + 1)
            px = np.interp(fr, run, xy[run, 0])
            py = np.interp(fr, run, xy[run, 1])
            w = min(win, len(fr) if len(fr) % 2 else len(fr) - 1)
            if w >= 5:
                px, py = savgol_filter(px, w, 2), savgol_filter(py, w, 2)
            out[fr, 0], out[fr, 1] = px, py
        return out

    # -------------------------------------------------------------- style
    def _style(self) -> None:
        o = self.o
        self.theme = o.theme if o.theme in THEMES else "esport"
        self.BG = hex_bgr(o.panel, BG)
        self.BG_LIGHT = mix(self.BG, (255, 255, 255), 0.15)
        self.WHITE = hex_bgr(o.text, WHITE)
        self.MUTED = mix(self.WHITE, self.BG, 0.32)
        self.DIM = mix(self.WHITE, self.BG, 0.55)
        self.ACCENT = hex_bgr(o.accent, ACCENT)
        self.SHUTTLE = hex_bgr(o.shuttle_color, SHUTTLE)
        self.alpha = float(np.clip(o.opacity, 0.2, 1.0))
        # text drawn on an accent band (broadcast titles)
        self.ON_ACCENT = (20, 16, 12) if luminance(self.ACCENT) > 0.55 else (250, 250, 250)

    def _load_logo(self) -> None:
        """Club logo (RGBA) scaled to the HUD, with the club name next to it."""
        self.logo_img = None
        path = logo_path(self.o.logo)
        if path is not None:
            im = Image.open(path).convert("RGBA")
            h = self.S(72)
            w = max(1, int(round(im.width * h / max(im.height, 1))))
            if w > self.S(240):
                w, h = self.S(240), max(1, int(round(im.height * self.S(240) / max(im.width, 1))))
            arr = np.asarray(im.resize((w, h), Image.LANCZOS), dtype=np.float32)
            self.logo_img = (arr[..., 2::-1].copy(), arr[..., 3] / 255.0)  # BGR, alpha
        name = (self.o.club_name or "").strip()
        lw = self.logo_img[0].shape[1] if self.logo_img is not None else 0
        tw = self.text.size(name, self.S(22), "bold")[0] if name else 0
        pad = self.S(10)
        self.club_box = None
        if lw or tw:
            w = lw + tw + (pad if lw and tw else 0) + 2 * pad
            h = max(self.logo_img[0].shape[0] if self.logo_img is not None else 0, self.S(30)) + 2 * pad
            self.club_box = (w, h)

    # ------------------------------------------------------------- layout
    def S(self, v: float) -> int:
        return int(round(v * self.s))

    def _action_mask(self) -> np.ndarray:
        """Low-res mask of where the play happens (court + players), to keep panels away from it."""
        f = 8
        mask = np.zeros((self.H // f + 1, self.W // f + 1), np.uint8)
        poly = self.a.court.image_polygon(margin=1.0) / f
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        for p in self.a.players:
            for i in range(0, self.a.n_frames, 10):
                b = p.bbox[i]
                if np.isnan(b).any():
                    continue
                x1, y1, x2, y2 = (b / f).astype(int)
                mask[max(0, y1) : y2 + 1, max(0, x1) : x2 + 1] = 1
        return mask

    def _top_panels(self) -> list[str]:
        o = self.o
        if not o.show_topbar:
            return []
        timeline = self.a.timeline or {}
        has_score = "score" in timeline or "match" in timeline
        if self.has_events:
            keys = (
                ("rally_time", o.show_rally_time),
                ("shots", o.show_shot_count),
                ("shuttle", o.show_shuttle_panel),
                ("score", o.show_score),
            )
        elif has_score:
            # a sport scored like tennis, without rallies yet: the score is all there is to show
            keys = (("time", o.show_rally_time), ("mode", o.show_shot_count), ("score", o.show_score))
        else:
            keys = (("time", o.show_rally_time), ("mode", o.show_shot_count), ("peak", o.show_shuttle_panel))
        return [k for k, on in keys if on]

    def _layout(self) -> None:
        S, m, W, H, o = self.S, self.margin, self.W, self.H, self.o
        n = len(self.a.players)
        # club logo / name in its corner
        self.club_pos = None
        logo_corner = o.logo_pos if o.logo_pos in CORNERS else "TR"
        if self.club_box is not None:
            cw, ch = self.club_box
            self.club_pos = (m if logo_corner[1] == "L" else W - m - cw, m if logo_corner[0] == "T" else H - m - ch)
        # top bar: left (after a top-left logo) or centred
        self.top_keys = self._top_panels()
        # a tennis score needs a little more room: points, games and sets on the same panel
        is_tennis = "match" in (self.a.timeline or {})
        self.top_pw, self.top_gap = (S(300) if is_tennis else S(230)), S(10)
        self.topbar_h = S(68)
        k = len(self.top_keys)
        tw = self.top_pw * k + self.top_gap * max(0, k - 1)
        if o.topbar_pos == "center":
            tx = (W - tw) // 2
        else:
            tx = m + (self.club_box[0] + S(10) if self.club_pos is not None and logo_corner == "TL" else 0)
        self.topbar_rect = (tx, m, tw, self.topbar_h if k else 0)
        # court map
        self.map_w = S(470) if W >= H else int(W * 0.5) - m
        self.map_len_range = (-1.3, COURT_LENGTH + 1.3)
        self.map_wid_range = (-0.7, COURT_WIDTH + 0.7)
        self.map_pad = S(16)
        self.map_head = S(36)
        self.map_foot = S(34)
        self.map_ppm = (self.map_w - 2 * self.map_pad) / (self.map_len_range[1] - self.map_len_range[0])
        court_h = (self.map_wid_range[1] - self.map_wid_range[0]) * self.map_ppm
        self.map_h = int(self.map_head + court_h + self.map_foot + self.map_pad / 2)
        # player cards: name row, energy bar row, speed / distance row
        self.card_w = S(380) if W >= H else int(W * 0.5) - m - S(10)
        self.card_h = S(32 + (12 if o.show_energy else 0) + (20 if o.show_card_stats else 0))
        self.card_gap = S(8)
        self.cards_h = n * self.card_h + (n - 1) * self.card_gap

        def below_top(x, w) -> int:
            """y under the top bar / the logo when they share the horizontal span."""
            y = m
            tx_, ty_, tw_, th_ = self.topbar_rect
            if th_ and x < tx_ + tw_ + m and x + w > tx_ - m:
                y = max(y, ty_ + th_ + S(14))
            if self.club_pos is not None and logo_corner[0] == "T":
                cx, cy = self.club_pos
                if x < cx + self.club_box[0] + m and x + w > cx - m:
                    y = max(y, cy + self.club_box[1] + S(14))
            return y

        def bottom_limit(x, w) -> int:
            y = H - m
            if self.club_pos is not None and logo_corner[0] == "B":
                cx, cy = self.club_pos
                if x < cx + self.club_box[0] + m and x + w > cx - m:
                    y = min(y, cy - S(14))
            return y

        def spot(c, w, h) -> tuple[int, int]:
            x = m if c[1] == "L" else W - m - w
            y = below_top(x, w) if c[0] == "T" else bottom_limit(x, w) - h
            return x, y

        mask = self._action_mask()

        def overlap(x, y, w, h) -> float:
            f = 8
            sub = mask[max(0, y // f) : (y + h) // f + 1, max(0, x // f) : (x + w) // f + 1]
            return float(sub.mean()) if sub.size else 1.0

        def best(order, w, h, exclude=()):
            cands = []
            for c in order:
                if c in exclude:
                    continue
                x, y = spot(c, w, h)
                cands.append((overlap(x, y, w, h) + 0.02 * len(cands), c, (x, y)))
            return min(cands)

        if o.map_pos in CORNERS:
            mk, self.map_pos = o.map_pos, spot(o.map_pos, self.map_w, self.map_h)
        else:
            _, mk, self.map_pos = best(["TR", "BR", "BL"], self.map_w, self.map_h)
        if not o.show_map:
            mk = None
        if o.cards_pos in CORNERS:
            self.cards_pos = spot(o.cards_pos, self.card_w, self.cards_h)
        else:
            _, _, self.cards_pos = best(["BL", "TL", "BR", "TR"], self.card_w, self.cards_h, exclude=(mk,))
        # smash radar: bottom right, above whatever already sits in that corner
        rw, rh = (S(270), S(104)) if W >= H else (int(W * 0.5) - m, S(104))
        rx, ry = spot("BR", rw, rh)
        taken = ([(self.map_pos, self.map_w, self.map_h)] if o.show_map else []) + (
            [(self.cards_pos, self.card_w, self.cards_h)] if o.show_cards else []
        )
        for _ in taken:
            for (ex, ey), ew, eh in taken:
                if rx < ex + ew and rx + rw > ex and ry < ey + eh and ry + rh > ey:
                    ry = ey - S(12) - rh
        self.radar_rect = (rx, max(m, ry), rw, rh)

    # ----------------------------------------------------------- court map
    def _map_xy(self, court_pt) -> np.ndarray:
        """Court metres -> map pixels. The court is drawn horizontally: side A on the left."""
        # x grows downwards so that, seen from side A, the map keeps the camera's left/right.
        x0, y0 = self.map_pos
        px = x0 + self.map_pad + (np.asarray(court_pt)[..., 1] - self.map_len_range[0]) * self.map_ppm
        py = y0 + self.map_head + (np.asarray(court_pt)[..., 0] - self.map_wid_range[0]) * self.map_ppm
        return np.stack([px, py], axis=-1)

    def _build_map_background(self) -> None:
        """Static part of the court map, drawn once (as a small layer + alpha)."""
        w, h = self.map_w, self.map_h
        layer = np.zeros((h, w, 3), np.uint8)
        layer[:] = self.BG
        x0, y0 = self.map_pos
        off = np.array([x0, y0], np.float64)
        court = np.array([[0, 0], [COURT_WIDTH, 0], [COURT_WIDTH, COURT_LENGTH], [0, COURT_LENGTH]])
        fill_poly(layer, self._map_xy(court) - off, (52, 70, 40))
        for p0, p1 in court_lines():
            aa_line(
                layer, self._map_xy(np.array(p0)) - off, self._map_xy(np.array(p1)) - off, (150, 160, 150), self.S(1.2)
            )
        n0 = self._map_xy(np.array([-0.3, NET_Y])) - off
        n1 = self._map_xy(np.array([COURT_WIDTH + 0.3, NET_Y])) - off
        steps = 14
        for k in range(steps):
            if k % 2 == 0:
                a = n0 + (n1 - n0) * k / steps
                b = n0 + (n1 - n0) * (k + 1) / steps
                aa_line(layer, a, b, (230, 230, 230), self.S(2))
        alpha = np.full((h, w), self.alpha, np.float32)
        alpha[np.any(layer != np.array(self.BG, np.uint8), axis=2)] = 0.92
        if self.theme == "broadcast":  # rounded corners
            r = self.S(10)
            mk = np.zeros((h, w), np.uint8)
            cv2.rectangle(mk, (r, 0), (w - 1 - r, h - 1), 255, -1)
            cv2.rectangle(mk, (0, r), (w - 1, h - 1 - r), 255, -1)
            for cx, cy in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
                cv2.circle(mk, (cx, cy), r, 255, -1, cv2.LINE_AA)
            alpha *= mk.astype(np.float32) / 255
        self.map_layer = layer
        self.map_alpha = alpha

    # ------------------------------------------------------------ helpers
    def box(self, img, x, y, w, h, alpha: float | None = None, color=None) -> None:
        """Background of a HUD element in the current theme."""
        alpha = self.alpha if alpha is None else alpha
        color = self.BG if color is None else color
        if self.theme == "broadcast":
            blend_round_rect(img, x, y, w, h, self.S(8), color, min(1.0, alpha + 0.1))
        elif self.theme == "minimal":
            blend_rect(img, x, y, w, h, color, alpha * 0.7)
        else:
            blend_rect(img, x, y, w, h, color, alpha)

    def panel(self, img, x, y, w, h, accent=None, alpha=None, title: str | None = None) -> None:
        S = self.S
        accent = self.ACCENT if accent is None else accent
        alpha = self.alpha if alpha is None else alpha
        if self.theme == "broadcast":
            if alpha > 0:
                blend_round_rect(img, x, y, w, h, S(8), self.BG, min(1.0, alpha + 0.1))
            if title:
                blend_round_rect(img, x, y, w, S(22), S(8), accent, 1.0, top_only=True)
                self.text.draw(img, title, x + S(10), y + S(3), S(13), self.ON_ACCENT, "bold")
            return
        if self.theme == "minimal":
            if alpha > 0:
                blend_rect(img, x, y, w, h, self.BG, alpha * 0.7)
            cv2.rectangle(img, (x, y + h - max(1, S(3))), (x + w, y + h), accent, -1)
            if title:
                self.text.draw(img, title, x + S(10), y + S(6), S(13), self.MUTED, "semi")
            return
        if alpha > 0:
            blend_rect(img, x, y, w, h, self.BG, alpha)
            cv2.rectangle(img, (x, y), (x + w, y + h), self.BG_LIGHT, 1, cv2.LINE_AA)
        L = S(12)
        for cx, cy, dx, dy in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
            cv2.line(img, (cx, cy), (cx + dx * L, cy), accent, max(1, S(2)), cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy + dy * L), accent, max(1, S(2)), cv2.LINE_AA)
        if title:
            self.text.draw(img, title, x + S(12), y + S(7), S(15), accent, "semi")

    def _club(self, img) -> None:
        if self.club_pos is None:
            return
        S = self.S
        x, y = self.club_pos
        w, h = self.club_box
        self.box(img, x, y, w, h)
        pad = S(10)
        cx = x + pad
        if self.logo_img is not None:
            rgb, al = self.logo_img
            lh, lw = al.shape
            ly = y + (h - lh) // 2
            H, W = img.shape[:2]
            x0, y0, x1, y1 = max(0, cx), max(0, ly), min(W, cx + lw), min(H, ly + lh)
            if x1 > x0 and y1 > y0:
                a = al[y0 - ly : y1 - ly, x0 - cx : x1 - cx, None]
                roi = img[y0:y1, x0:x1].astype(np.float32)
                img[y0:y1, x0:x1] = (roi * (1 - a) + rgb[y0 - ly : y1 - ly, x0 - cx : x1 - cx] * a).astype(np.uint8)
            cx += lw + pad
        name = (self.o.club_name or "").strip()
        if name:
            self.text.draw(img, name, cx, y + h / 2, S(22), self.WHITE, "bold", "lm")

    def bar(self, img, x, y, w, h, frac, color, segments: int = 0) -> None:
        frac = float(np.clip(frac, 0, 1))
        blend_rect(img, x, y, w, h, (0, 0, 0), 0.5)
        if segments:
            gap = max(1, self.S(3))
            sw = (w - gap * (segments - 1)) / segments
            lit = int(round(frac * segments))
            for k in range(segments):
                sx = int(x + k * (sw + gap))
                if k < lit:
                    cv2.rectangle(img, (sx, y), (int(sx + sw), y + h), color, -1)
                else:
                    blend_rect(img, sx, y, int(sw), h, color, 0.15)
        elif frac > 0:
            cv2.rectangle(img, (x, y), (x + int(w * frac), y + h), color, -1)

    def readable(self, color, minimum: float = 3.0):
        """A colour used for text on a panel, pulled towards the text colour until it
        stands out from the panel background (e.g. a black team on dark panels)."""
        c = tuple(int(v) for v in color)
        for t in (0.0, 0.25, 0.45, 0.65, 0.85):
            cand = mix(c, self.WHITE, t)
            if contrast(cand, self.BG) >= minimum:
                return cand
        return self.WHITE

    def _energy_color(self, e: float, base):
        return WARN if e < 25 else base

    # ------------------------------------------------------------- render
    def render(self, frame: np.ndarray, i: int) -> np.ndarray:
        img = frame
        o = self.o
        if self.a.on_air is not None and not self.a.on_air[min(i, len(self.a.on_air) - 1)]:
            return img  # another camera (a replay, a close-up): nothing of the analysis is on this picture
        ev = self.has_events and o.show_events
        if o.show_trails or o.show_rings:
            self._ground_layer(img, i)
        if o.show_skeleton:
            self._skeletons(img, i)
        if o.show_rings:
            self._rings(img, i)
        if self.has_3d:
            self._shadow(img, i)
        if ev and o.show_landing:
            self._landing(img, i)
        self._label_pos, self._label_rects = {}, []
        if o.show_labels:
            self._labels(img, i)
        if self.has_events and o.show_shuttle:
            self._shuttle(img, i)
        if ev and o.show_shot_labels:
            self._popups(img, i)
        if self.top_keys:
            self._topbar_panels(img, i)
        if o.show_cards:
            self._cards(img, i)
        if o.show_map:
            self._map(img, i)
        self._club(img)
        if ev and o.show_smash_radar:
            self._smash_radar(img, i)
        if ev and o.show_banner:
            self._banner(img, i)
        return img

    def _ground_layer(self, img, i) -> None:
        """Translucent things lying on the floor (trails, ring fills), blended in one pass."""
        a = self.a
        pts_all = np.concatenate([p.view_img[max(0, i - int(a.fps * 1.2)) : i + 1] for p in a.players])
        x0, y0 = np.floor(pts_all.min(axis=0) - self.S(120)).astype(int)
        x1, y1 = np.ceil(pts_all.max(axis=0) + self.S(120)).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(self.W, x1), min(self.H, y1)
        if x1 <= x0 or y1 <= y0:
            return
        roi = img[y0:y1, x0:x1]
        layer = roi.copy()
        off = np.array([x0, y0])
        for p in a.players:
            if self.o.show_trails:
                n = int(a.fps * 1.2)
                tr = p.view[max(0, i - n) : i + 1 : 2]
                if len(tr) > 1:
                    pts = a.court.to_image(tr) - off
                    for k in range(1, len(pts)):
                        th = self.S(1 + 6 * k / len(pts))
                        aa_line(layer, pts[k - 1], pts[k], p.color, th)
            if self.o.show_rings:
                ring = a.court.circle(p.view[i], 0.5, 40) - off
                fill_poly(layer, ring, p.color)
        img[y0:y1, x0:x1] = cv2.addWeighted(layer, 0.32, roi, 0.68, 0)

    def _rings(self, img, i) -> None:
        a = self.a
        t = i / a.fps
        for p in a.players:
            c = p.view[i]
            aa_poly(img, a.court.circle(c, 0.5, 48), p.color, self.S(2.2), closed=True)
            aa_poly(img, a.court.circle(c, 0.32, 36), p.color, self.S(1), closed=True)
            spin = t * 1.6 + p.pid
            for k in range(3):
                a0 = spin + k * 2 * math.pi / 3
                aa_poly(img, a.court.circle(c, 0.62, 10, a0, a0 + 0.7), self.WHITE, self.S(2.4))
            sp = p.speed[i]
            if sp > 1.3 and i > 0:
                v = p.view[min(i + 1, a.n_frames - 1)] - p.view[max(i - 1, 0)]
                nv = np.linalg.norm(v)
                if nv > 1e-6:
                    d = v / nv
                    nrm = np.array([-d[1], d[0]])
                    tip = c + d * (0.95 + 0.06 * sp)
                    base = c + d * 0.7
                    tri = np.array([tip, base + nrm * 0.18, base + d * 0.08, base - nrm * 0.18])
                    fill_poly(img, a.court.to_image(tri), p.color)

    def _skeletons(self, img, i) -> None:
        for p in self.a.players:
            k = p.kpts[i]
            if np.isnan(k).any():
                continue
            for u, v in SKELETON:
                if k[u, 2] > 0.35 and k[v, 2] > 0.35:
                    aa_line(img, k[u, :2], k[v, :2], p.color, self.S(2))
            for j in range(5, 17):
                if k[j, 2] > 0.35:
                    cv2.circle(img, (int(k[j, 0]), int(k[j, 1])), max(1, self.S(3)), self.WHITE, -1, cv2.LINE_AA)

    def _labels(self, img, i) -> None:
        S, T = self.S, self.text
        energy = self.o.show_energy
        items = []
        for p in self.a.players:
            fx, fy = p.view_img[i]
            head = fy - p.height_px[i]
            items.append([p, fx, head - S(16)])
        # simple de-overlap: push labels up when they collide
        w, h = (S(170), S(40)) if energy else (S(130), S(30))
        items.sort(key=lambda it: -it[2])
        placed = []
        for it in items:
            for _ in range(6):
                hit = next((q for q in placed if abs(q[1] - it[1]) < w and abs(q[2] - it[2]) < h + S(4)), None)
                if hit is None:
                    break
                it[2] = hit[2] - h - S(6)
            placed.append(it)
        for p, x, y in placed:
            x = float(np.clip(x, w / 2 + 2, self.W - w / 2 - 2))
            y = float(max(h + 2, y))
            bx, by = int(x - w / 2), int(y - h)
            self._label_pos[p.pid] = (x, by)
            self._label_rects.append((bx, by, w, h))
            self.box(img, bx, by, w, h, min(1.0, self.alpha * 0.9))
            cv2.rectangle(img, (bx, by), (bx + S(4), by + h), p.color, -1)
            if energy:
                e = p.energy[i]
                T.draw(img, p.name, bx + S(12), by + S(4), S(17), self.WHITE, "semi")
                T.draw(
                    img,
                    f"{int(round(e))}",
                    bx + w - S(8),
                    by + S(4),
                    S(17),
                    self._energy_color(e, p.color),
                    "bold",
                    "rt",
                )
                self.bar(img, bx + S(12), by + h - S(10), w - S(22), S(5), e / 100, self._energy_color(e, p.color))
            else:
                T.draw(img, p.name, bx + S(12), by + h / 2, S(17), self.WHITE, "semi", "lm")
            tri = np.array([[x - S(7), y + S(5)], [x + S(7), y + S(5)], [x, y + S(14)]])
            fill_poly(img, tri, p.color)

    def _topbar_panels(self, img, i) -> None:
        x, y = self.topbar_rect[:2]
        for k, key in enumerate(self.top_keys):
            px = x + k * (self.top_pw + self.top_gap)
            getattr(self, f"_top_{key}")(img, i, px, y, self.top_pw, self.topbar_h)

    def _value(self, img, x, y, ph, text, color=None) -> int:
        """Big value at the bottom-left of a top bar panel."""
        S = self.S
        return self.text.draw(
            img, text, x + S(12), y + ph - S(8), S(30), self.WHITE if color is None else color, "bold", "lb"
        )[0]

    # top bar without the shuttle: video time, mode, peak speed
    def _top_time(self, img, i, x, y, pw, ph) -> None:
        self.panel(img, x, y, pw, ph, title=self.t["time"])
        self._value(img, x, y, ph, fmt_time(i / self.a.fps))

    def _top_mode(self, img, i, x, y, pw, ph) -> None:
        self.panel(img, x, y, pw, ph, title=self.t["mode"])
        self._value(img, x, y, ph, self.t[self.a.mode])

    def _top_peak(self, img, i, x, y, pw, ph) -> None:
        S, T, t = self.S, self.text, self.t
        self.panel(img, x, y, pw, ph, title=t["peak"])
        best = max(self.a.players, key=lambda p: p.speed[i])
        sp = best.speed[i] * 3.6
        if sp >= 3:
            w = self._value(img, x, y, ph, f"{sp:4.1f}")
            T.draw(img, t["speed_unit"], x + S(18) + w, y + ph - S(12), S(15), self.MUTED, "semi", "lb")
            T.draw(img, best.name, x + pw - S(10), y + ph - S(12), S(15), self.readable(best.color), "semi", "rb")
        else:
            self._value(img, x, y, ph, "---", self.DIM)

    def _cards(self, img, i) -> None:
        S, T, t, o = self.S, self.text, self.t, self.o
        x, y = self.cards_pos
        w, h = self.card_w, self.card_h
        for k, p in enumerate(self.a.players):
            cy = y + k * (h + self.card_gap)
            self.box(img, x, cy, w, h)
            if self.theme == "esport":
                cv2.rectangle(img, (x, cy), (x + w, cy + h), self.BG_LIGHT, 1)
            cv2.rectangle(img, (x, cy), (x + S(5), cy + h), p.color, -1)
            T.draw(img, p.name, x + S(14), cy + S(5), S(19), self.readable(p.color), "bold")
            if o.show_energy:
                e = p.energy[i]
                ew, _ = T.draw(
                    img,
                    f"{int(round(e))}",
                    x + w - S(10),
                    cy + S(5),
                    S(19),
                    self._energy_color(e, self.WHITE),
                    "bold",
                    "rt",
                )
                T.draw(img, t["energy"], x + w - S(16) - ew, cy + S(9), S(13), self.MUTED, "semi", "rt")
                self.bar(img, x + S(14), cy + S(31), w - S(26), S(6), e / 100, self._energy_color(e, p.color))
            if o.show_card_stats:
                T.draw(img, t["move"], x + S(14), cy + h - S(6), S(12), self.MUTED, "semi", "lb")
                inten = p.speed[i] / INTENSITY_FULL_SPEED
                self.bar(img, x + S(62), cy + h - S(16), S(120), S(7), inten, p.color, segments=10)
                txt = f"{p.speed[i] * 3.6:4.1f} {t['speed_unit']}   {p.dist_cum[i]:5.0f} {t['dist_unit']}"
                T.draw(img, txt, x + w - S(10), cy + h - S(5), S(14), self.WHITE, "semi", "rb")

    def _map(self, img, i) -> None:
        S, T, t, a = self.S, self.text, self.t, self.a
        x0, y0 = self.map_pos
        w, h = self.map_w, self.map_h
        H, W = img.shape[:2]
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if cx1 > cx0 and cy1 > cy0:
            sl = (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))
            al = np.ascontiguousarray(self.map_alpha[sl])
            img[cy0:cy1, cx0:cx1] = cv2.blendLinear(
                img[cy0:cy1, cx0:cx1], np.ascontiguousarray(self.map_layer[sl]), 1.0 - al, al
            )
        self.panel(img, x0, y0, w, h, alpha=0.0)
        T.draw(img, t["court_map"], x0 + S(12), y0 + S(8), S(17), self.WHITE, "bold")
        T.draw(img, t["positions"], x0 + w - S(12), y0 + S(10), S(13), self.MUTED, "semi", "rt")
        # trails + dots
        for p in a.players:
            tr = self._map_xy(p.view[max(0, i - int(a.fps * 1.5)) : i + 1 : 3])
            if len(tr) > 1:
                aa_poly(img, tr, p.color, S(1.5))
        if self.has_events and self.o.show_rally_path:
            self._rally_path(img, i)
        for p in a.players:
            c = self._map_xy(p.view[i])
            r = S(6)
            cv2.circle(img, tuple(np.round(c).astype(int)), r + S(3), self.BG, -1, cv2.LINE_AA)
            cv2.circle(img, tuple(np.round(c).astype(int)), r, p.color, -1, cv2.LINE_AA)
            if not p.observed[i]:
                cv2.circle(img, tuple(np.round(c).astype(int)), r + S(5), self.DIM, 1, cv2.LINE_AA)
            T.draw(img, p.name, c[0], c[1] - S(10), S(13), self.WHITE, "semi", "mb")
        # team names (+ doubles formation) under their half
        fy = y0 + h - S(9)
        for side in (0, 1):
            col = a.players[0 if side == 0 else -1].color
            label = a.team_names[side]
            if a.formations is not None and self.o.show_formation:
                label += "  ·  " + t[Analysis.FORMATION_KEYS[a.formations[side, i]]]
            if side == 0:
                T.draw(img, label, x0 + S(16), fy, S(14), self.readable(col), "semi", "lb")
            else:
                T.draw(img, label, x0 + w - S(16), fy, S(14), self.readable(col), "semi", "rb")
        # shuttle (3D ground position) and predicted landing
        if self.has_3d:
            p3 = self._pos3d(i)
            if p3 is not None and -1.3 < p3[1] < COURT_LENGTH + 1.3 and -0.7 < p3[0] < COURT_WIDTH + 0.7:
                land = self.land3d[i]
                if not np.isnan(land).any() and -1.3 < land[1] < COURT_LENGTH + 1.3:
                    lc = self._map_xy(land[:2].astype(np.float64))
                    cv2.circle(
                        img,
                        tuple(np.round(lc).astype(int)),
                        S(5),
                        IN_COLOR if land[2] > 0.5 else OUT_COLOR,
                        max(1, S(1.5)),
                        cv2.LINE_AA,
                    )
                c = self._map_xy(p3[:2])
                cv2.circle(img, tuple(np.round(c).astype(int)), S(4), self.SHUTTLE, -1, cv2.LINE_AA)
                cv2.circle(img, tuple(np.round(c).astype(int)), S(4), self.BG, 1, cv2.LINE_AA)
        # last landing point (phase 2)
        if self.has_events and self.o.show_events and self.o.show_landing:
            for r in self.rallies:
                if r.landing_court is not None and r.landing_frame <= i < r.landing_frame + int(2.5 * a.fps):
                    c = self._map_xy(np.array(r.landing_court))
                    col = IN_COLOR if r.reason == "winner" else OUT_COLOR
                    d = S(6)
                    aa_line(img, c - d, c + d, col, S(2.5))
                    aa_line(img, c + np.array([d, -d]), c + np.array([-d, d]), col, S(2.5))

    # ------------------------------------------------------------ rally path
    PATH_HOLD_S = 3.0  # the path of a point stays this long after it ends (then fades)

    def _path_rally(self, i: int):
        """The point whose path is shown at frame i (with its fade), or (None, 0)."""
        fps = self.a.fps
        for k, r in enumerate(self.rallies):
            if not r.hits or i < min(r.start, r.hits[0].frame):
                continue
            nxt = self.rallies[k + 1].start if k + 1 < len(self.rallies) else None
            stop = r.end + int(self.PATH_HOLD_S * fps)
            if nxt is not None and nxt <= stop:
                stop = nxt  # the next point starts: reset
            if i >= stop:
                continue
            fade = int(0.5 * fps)
            alpha = 1.0 if (nxt is not None and stop == nxt) or stop - i >= fade else (stop - i) / fade
            return r, alpha
        return None, 0.0

    def _shot_target(self, r, k: int):
        """Where shot k of rally r went (map px) and when it got there: the next hitter, else
        the landing point (seen or flown in 3D), else the live predicted landing."""
        hs = r.hits
        if k + 1 < len(hs):
            nx = hs[k + 1]
            return self._hit_map_xy(nx), nx.frame
        h = hs[k]
        if r.landing_court is not None and r.landing_frame > h.frame:
            return self._map_xy(np.array(r.landing_court, np.float64)), r.landing_frame
        if self.land3d is not None and h.frame < len(self.land3d) and not np.isnan(self.land3d[h.frame]).any():
            f = h.frame
            while f + 1 < len(self.land3d) and not np.isnan(self.land3d[f + 1]).any():
                f += 1
            return self._map_xy(self.land3d[f, :2].astype(np.float64)), f + 1
        return None, -1

    def _hit_map_xy(self, h) -> np.ndarray:
        c = self.hit_pos.get(h.frame)
        if c is None:
            p = self.a.players[h.pid]
            f = int(np.clip(h.frame, 0, len(p.view) - 1))
            c = p.view[f]
            if np.isnan(c).any():
                c = p.pos[f]
        return self._map_xy(np.asarray(c, np.float64))

    def _on_map(self, img, opacity: float, draw) -> None:
        """Draw on the map with an opacity: draw(canvas, offset) on a copy of the map area,
        blended back (opacity 1: straight on the frame)."""
        if opacity >= 0.999:
            draw(img, np.zeros(2))
            return
        H, W = img.shape[:2]
        x0, y0 = self.map_pos
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(W, x0 + self.map_w), min(H, y0 + self.map_h)
        if cx1 <= cx0 or cy1 <= cy0 or opacity <= 0.01:
            return
        roi = img[cy0:cy1, cx0:cx1]
        ov = roi.copy()
        draw(ov, np.array([cx0, cy0], np.float64))
        img[cy0:cy1, cx0:cx1] = cv2.addWeighted(ov, opacity, roi, 1.0 - opacity, 0)

    def _rally_path(self, img, i) -> None:
        """Rally path on the court map: a numbered dot where each shot of the point was played,
        an arrow drawn along the shot in flight, and once the shot is over only a very thin
        translucent line, to follow the exchange. Starts again at each point."""
        r, fade = self._path_rally(i)
        if r is None:
            return
        S, T = self.S, self.text
        hs = [h for h in r.hits if h.frame <= i]
        if not hs:
            return
        pts = [self._hit_map_xy(h) for h in hs]
        done, arrow = [], None
        for k, h in enumerate(hs):
            q, fq = self._shot_target(r, k)
            if q is None:
                continue
            if i >= fq:
                done.append((pts[k], q))
            else:
                frac = (i - h.frame) / max(1, fq - h.frame)
                arrow = (pts[k], pts[k] + (q - pts[k]) * frac)

        def lines(cv, off):
            for p0, p1 in done:
                aa_line(cv, p0 - off, p1 - off, self.WHITE, max(1, S(1.1)))

        def marks(cv, off):
            if arrow is not None:
                p0, p1 = arrow[0] - off, arrow[1] - off
                d = p1 - p0
                n = float(np.hypot(*d))
                if n > 1:
                    u = d / n
                    L = min(S(10), n)
                    base = p1 - u * L * 0.8
                    aa_line(cv, p0, base, self.BG, S(4.5))
                    aa_line(cv, p0, base, self.SHUTTLE, S(2.5))
                    v = np.array([-u[1], u[0]])
                    head = np.array([p1 + u * S(1), p1 - u * L + v * L * 0.55, p1 - u * L - v * L * 0.55])
                    fill_poly(cv, head, self.SHUTTLE)
                    aa_poly(cv, head, self.BG, max(1, S(1)), closed=True)
            rad = S(8)
            for k, (h, c) in enumerate(zip(hs, pts)):
                c = c - off
                col = self.a.players[h.pid].color  # the team colour when coloured by team
                grow = min(1.0, 0.5 + (i - h.frame) / max(1.0, 0.15 * self.a.fps))
                rr = max(2, int(round(rad * grow)))
                ci = tuple(np.round(c).astype(int))
                cv2.circle(cv, ci, rr + max(1, S(1.5)), self.BG, -1, cv2.LINE_AA)
                if h.inferred:  # deduced, not seen: hollow
                    cv2.circle(cv, ci, rr, col, max(1, S(1.5)), cv2.LINE_AA)
                    tcol = self.readable(col)
                else:
                    cv2.circle(cv, ci, rr, col, -1, cv2.LINE_AA)
                    tcol = (20, 16, 12) if luminance(col) > 0.55 else (250, 250, 250)
                if grow >= 0.99:
                    T.draw(cv, str(k + 1), c[0], c[1] + S(1), S(12) if k < 9 else S(10), tcol, "bold", "mm")

        self._on_map(img, 0.5 * fade, lines)
        self._on_map(img, fade, marks)

    # ======================================================= phase 2: shuttle
    def _team_color(self, side: int):
        return self.a.players[0 if side == 0 else -1].color

    def _current_rally(self, i: int):
        idx = int(self.a.timeline["rally_idx"][i])
        return self.rallies[idx] if idx >= 0 else None

    def _last_rally_before(self, i: int):
        prev = [r for r in self.rallies if r.start <= i]
        return prev[-1] if prev else None

    def _top_rally_time(self, img, i, x, y, pw, ph) -> None:
        r = self._current_rally(i)
        last = r or self._last_rally_before(i)
        self.panel(img, x, y, pw, ph, title=self.t["rally_time"])
        if last is not None:
            dur = (min(i, last.end) - last.start) / self.a.fps
            self._value(img, x, y, ph, fmt_time(dur), self.WHITE if r is not None else self.DIM)
        else:
            self._value(img, x, y, ph, "--:--.--", self.DIM)

    def _top_shots(self, img, i, x, y, pw, ph) -> None:
        S, t = self.S, self.t
        r = self._current_rally(i)
        last = r or self._last_rally_before(i)
        self.panel(img, x, y, pw, ph, title=t["rally"])
        n = int(self.a.timeline["shots"][i]) if r is not None else (len(last.hits) if last is not None else 0)
        w = self._value(img, x, y, ph, str(n), self.WHITE if r is not None else self.DIM)
        self.text.draw(
            img, t["shots"] if n != 1 else t["shot"], x + S(20) + w, y + ph - S(12), S(16), self.MUTED, "semi", "lb"
        )

    def _top_shuttle(self, img, i, x, y, pw, ph) -> None:
        """Last shot type + its speed off the racket."""
        S, T, t = self.S, self.text, self.t
        hi = int(self.a.timeline["last_hit"][i])
        self.panel(img, x, y, pw, ph, title=t["shuttle"], accent=self.SHUTTLE)
        if hi >= 0 and not self.hits[hi].inferred:
            h = self.hits[hi]
            col = self.readable(self.a.players[h.pid].color)
            if not self.o.show_shot_speed:
                self._value(img, x, y, ph, shot_label(h.label, self.o.lang), col)
                return
            if h.speed_kmh > 0:
                w = self._value(img, x, y, ph, f"{h.speed_kmh:.0f}")
                T.draw(img, t["speed_unit"], x + S(18) + w, y + ph - S(12), S(15), self.MUTED, "semi", "lb")
            else:
                self._value(img, x, y, ph, "---", self.DIM)
            T.draw(img, shot_label(h.label, self.o.lang), x + pw - S(10), y + ph - S(12), S(15), col, "semi", "rb")
        else:
            self._value(img, x, y, ph, "---", self.DIM)
            T.draw(img, t["searching"], x + pw - S(10), y + ph - S(12), S(13), self.DIM, "semi", "rb")

    def _top_score(self, img, i, x, y, pw, ph) -> None:
        timeline = self.a.timeline or {}
        if "match" in timeline:
            return self._top_score_tennis(img, i, x, y, pw, ph)
        S, T = self.S, self.text
        self.panel(img, x, y, pw, ph, title=self.t["score"])
        sa, sb = (int(v) for v in self.a.timeline["score"][i])
        ca, cb = self.readable(self._team_color(0)), self.readable(self._team_color(1))
        mid = x + pw // 2
        # a little smaller than the other panels' values: the team names share the line
        T.draw(img, str(sa), mid - S(13), y + ph - S(8), S(27), ca, "bold", "rb")
        T.draw(img, "-", mid, y + ph - S(11), S(20), self.MUTED, "bold", "mb")
        T.draw(img, str(sb), mid + S(13), y + ph - S(8), S(27), cb, "bold", "lb")
        T.draw(img, self.a.team_names[0][:10], x + S(10), y + ph - S(10), S(12), ca, "semi", "lb")
        T.draw(img, self.a.team_names[1][:10], x + pw - S(10), y + ph - S(10), S(12), cb, "semi", "rb")

    def _top_score_tennis(self, img, i, x, y, pw, ph) -> None:
        """A tennis-family score: the points of the game in play (big), the games of the set
        and the sets won above them, and a dot on the side that serves."""
        S, T = self.S, self.text
        timeline = self.a.timeline or {}
        m = timeline["match"][i]
        points = (int(m[0]), int(m[1]))
        games = (int(m[2]), int(m[3]))
        sets = (int(m[4]), int(m[5]))
        tiebreak = bool(timeline["tiebreak"][i])
        server = int(timeline["server"][i])
        fmt = getattr(self.a, "match_format", None) or DEFAULT_FORMAT
        left, right, note = tennis_point_labels(points, tiebreak, fmt)

        self.panel(img, x, y, pw, ph, title=self.t["score"])
        ca, cb = self.readable(self._team_color(0)), self.readable(self._team_color(1))
        mid = x + pw // 2
        T.draw(img, left, mid - S(18), y + ph - S(8), S(28), ca, "bold", "rb")
        T.draw(img, "-", mid, y + ph - S(12), S(20), self.MUTED, "bold", "mb")
        T.draw(img, right, mid + S(18), y + ph - S(8), S(28), cb, "bold", "lb")
        # games of the set, then sets won, on one small line at the top of the panel
        thin = S(11)
        T.draw(img, f"{self.t['games']} {games[0]}-{games[1]}", x + S(10), y + S(24), thin, self.MUTED, "semi", "lt")
        T.draw(img, f"{self.t['sets']} {sets[0]}-{sets[1]}", x + pw - S(10), y + S(24), thin, self.MUTED, "semi", "rt")
        if note:
            # in the title row, where nothing else is: a deciding point must read at a glance
            T.draw(img, self.t.get(note, ""), x + pw - S(10), y + S(5), S(11), self.ACCENT, "bold", "rt")
        # who serves: a dot beside that side's big number
        dot_x = mid - S(64) if server == 0 else mid + S(64)
        cv2.circle(img, (int(dot_x), int(y + ph - S(20))), max(2, S(4)), ca if server == 0 else cb, -1, cv2.LINE_AA)

    def _shuttle(self, img, i) -> None:
        S, T, a = self.S, self.text, self.a
        xy = self.sxy
        if xy is None or np.isnan(xy[i]).any():
            return
        if self._current_rally(i) is None:  # between points: not our game (or a shuttle being picked up)
            return
        # a shuttle at rest (on the floor, in a hand) is not "locked"
        back = xy[max(0, i - 5) : i + 1]
        back = back[~np.isnan(back).any(axis=1)]
        if len(back) >= 5 and np.max(np.linalg.norm(back - back[-1], axis=1)) < 0.006 * a.height:
            return
        # fading trail
        pts = [xy[k] for k in range(max(0, i - 8), i + 1) if not np.isnan(xy[k]).any()]
        for k in range(1, len(pts)):
            aa_line(img, pts[k - 1], pts[k], self.SHUTTLE, S(1 + 3 * k / len(pts)))
        c = xy[i]
        r = S(20)
        cv2.circle(img, tuple(np.round(c).astype(int)), r, self.SHUTTLE, max(1, S(2)), cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(c).astype(int)), max(2, S(3)), self.WHITE, -1, cv2.LINE_AA)
        # rotating brackets
        L, rr = S(9), r + S(8)
        rot = (i / a.fps) * 2.0
        for k in range(4):
            ang = rot + k * math.pi / 2
            u = np.array([math.cos(ang), math.sin(ang)])
            aa_line(img, c + rr * u, c + (rr + L) * u, self.SHUTTLE, S(2.5))
        # lock-on tag with the live speed (drag model) while in flight
        hi = int(a.timeline["last_hit"][i])
        r_now = self._current_rally(i)
        label = self.t["lock_on"]
        p3 = self._pos3d(i)
        speed = self.o.show_shot_speed
        if p3 is not None and self._pos3d(i - 1) is not None and self._pos3d(i + 1) is not None:
            v = float(np.linalg.norm(self._pos3d(i + 1) - self._pos3d(i - 1))) * a.fps / 2 * 3.6
            label = (
                f"{self.t['lock_on']}  {v:.0f} {self.t['speed_unit']}  ·  {p3[2]:.1f} m"
                if speed
                else f"{self.t['lock_on']}  ·  {p3[2]:.1f} m"
            )
        elif hi >= 0 and r_now is not None and speed:
            h = self.hits[hi]
            if not h.inferred and h.speed_kmh > 0 and (r_now.landing_frame < 0 or i < r_now.landing_frame):
                v = shuttle_speed(h.speed_kmh / 3.6, (i - h.frame) / a.fps) * 3.6
                label = f"{self.t['lock_on']}  {v:.0f} {self.t['speed_unit']}"
        tw, th = T.size(label, S(15), "semi")
        bx, by = int(c[0] + r + S(14)), int(c[1] - r - S(30))
        bx = min(bx, self.W - tw - S(20))
        by = max(by, S(4))
        self.box(img, bx, by, tw + S(16), th + S(4), min(1.0, self.alpha * 0.95))
        cv2.line(img, (bx, by + th + S(4)), (int(c[0] + r * 0.7), int(c[1] - r * 0.7)), self.SHUTTLE, 1, cv2.LINE_AA)
        cv2.rectangle(img, (bx, by), (bx + S(3), by + th + S(4)), self.SHUTTLE, -1)
        T.draw(img, label, bx + S(9), by + S(2), S(15), self.WHITE, "semi")

    # ===================================================== phase 2b: 3D shuttle
    def _pos3d(self, i: int) -> np.ndarray | None:
        if self.pos3d is None or not (0 <= i < len(self.pos3d)):
            return None
        p = self.pos3d[i]
        return None if np.isnan(p).any() else p.astype(np.float64)

    def _shadow(self, img, i) -> None:
        """Shuttle shadow on the floor, a drop line up to the shuttle and the
        predicted landing spot (ring shrinking as the shuttle comes down)."""
        S, a = self.S, self.a
        p = self._pos3d(i)
        if p is None:
            return
        cam = self.cam
        ground = np.array([p[0], p[1]])
        if not (-3 < ground[0] < COURT_WIDTH + 3 and -4 < ground[1] < COURT_LENGTH + 4):
            return
        # predicted landing of the flight in progress
        land = self.land3d[i] if self.land3d is not None else None
        if land is not None and not np.isnan(land).any():
            # white rotating brackets (a prediction), centre dot green = in / red = out
            c = land[:2].astype(np.float64)
            col = IN_COLOR if land[2] > 0.5 else OUT_COLOR
            rad = 0.2 + 0.12 * max(0.0, p[2])
            spin = i / a.fps * 2.5
            for k in range(4):
                a0 = spin + k * math.pi / 2
                aa_poly(img, a.court.circle(c, rad, 10, a0, a0 + 0.9), self.WHITE, S(2))
            dot = np.round(a.court.circle(c, 0.07, 16)).astype(np.int32)
            cv2.fillPoly(img, [dot], col, cv2.LINE_AA)
        # soft shadow (darkened ellipse on the floor)
        poly = np.round(a.court.circle(ground, 0.16 + 0.03 * min(p[2], 4), 24)).astype(np.int32)
        x0, y0 = np.maximum(poly.min(axis=0) - 2, 0)
        x1, y1 = np.minimum(poly.max(axis=0) + 2, [self.W, self.H])
        if x1 > x0 and y1 > y0:
            roi = img[y0:y1, x0:x1]
            mask = np.zeros(roi.shape[:2], np.uint8)
            cv2.fillPoly(mask, [poly - [x0, y0]], 255, cv2.LINE_AA)
            mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, S(2)))
            k = (mask.astype(np.float32) / 255 * 0.55)[..., None]
            img[y0:y1, x0:x1] = (roi * (1 - k)).astype(np.uint8)
        # dotted drop line from the shadow up to the shuttle
        top = cam.project(p)
        bot = a.court.to_image(ground)
        L = float(np.linalg.norm(top - bot))
        if L > S(12):
            n = max(2, int(L / S(10)))
            for k in range(0, n, 2):
                q0 = bot + (top - bot) * k / n
                q1 = bot + (top - bot) * min(k + 1, n) / n
                aa_line(img, q0, q1, self.SHUTTLE, max(1, S(1.2)))

    def _popups(self, img, i) -> None:
        """Shot name flashing above the hitter for ~1 s."""
        S, T, a = self.S, self.text, self.a
        dur = int(1.0 * a.fps)
        for h in self.hits:
            # unseen hits are announced too when their type could be deduced (a serve the
            # rules say was played, a drop between a lift and a net reply...)
            if (h.inferred and h.shot in ("", "unknown")) or not (h.frame <= i < h.frame + dur):
                continue
            age = (i - h.frame) / dur
            alpha = 1.0 if age < 0.7 else max(0.0, (1 - age) / 0.3)
            p = a.players[h.pid]
            if h.pid in self._label_pos:
                x, y = self._label_pos[h.pid]
            else:
                x, y = p.view_img[i][0], p.view_img[i][1] - p.height_px[i] - S(40)
            big = h.label in ("smash", "net_kill")
            size = S(34 if big else 26) + int(S(6) * (1 - min(1.0, age * 4)))
            txt = shot_label(h.label, self.o.lang) + ("!" if big else "")
            # climb above any other label stacked over this one
            tw = T.size(txt, size, "bold")[0]
            for _ in range(4):
                hit_rect = next(
                    (
                        r
                        for r in getattr(self, "_label_rects", [])
                        if r[1] < y - S(4)
                        and r[1] + r[3] > y - size - S(4)
                        and r[0] < x + tw / 2
                        and r[0] + r[2] > x - tw / 2
                    ),
                    None,
                )
                if hit_rect is None:
                    break
                y = hit_rect[1]
            y = y - S(6) - age * S(18)
            T.draw(img, txt, x + S(2), y + S(2), size, (0, 0, 0), "bold", "mb", opacity=alpha * 0.6)
            T.draw(img, txt, x, y, size, p.color, "bold", "mb", opacity=alpha)
            # the speed off the racket, for every shot it was measured on
            top = y - size - S(2)
            if self.o.show_shot_speed and h.speed_kmh > 0 and not h.inferred:
                T.draw(
                    img,
                    f"{h.speed_kmh:.0f} {self.t['speed_unit']}",
                    x,
                    top,
                    S(19),
                    self.WHITE,
                    "bold",
                    "mb",
                    opacity=alpha,
                )
                top -= S(21)
            # how it was played: side of the stroke, where it went, contact height or jump
            details = "" if h.inferred else shot_details(h, self.o.lang)
            if details:
                T.draw(img, details, x + S(1), top + S(1), S(13), (0, 0, 0), "semi", "mb", opacity=alpha * 0.6)
                T.draw(img, details, x, top, S(13), self.WHITE, "semi", "mb", opacity=alpha * 0.9)

    def _smash_radar(self, img, i) -> None:
        """Bottom right, like a roadside radar: the speed of the last smash, its hitter, a
        gauge, and "record" when no smash of the video was faster. Fades in and out."""
        S, T, a = self.S, self.text, self.a
        h = radar_smash(self.smashes, i, a.fps)
        if h is None:
            return
        age = (i - h.frame) / a.fps
        alpha = float(np.clip(min(age / 0.12, (SMASH_RADAR_S - age) / 0.4), 0.0, 1.0))
        if alpha <= 0:
            return
        x, y, w, ph = self.radar_rect
        pad = S(4)  # the frame of the panel is drawn on its edge
        y0, y1, x0, x1 = max(0, y - pad), min(self.H, y + ph + pad), max(0, x - pad), min(self.W, x + w + pad)
        before = img[y0:y1, x0:x1].copy()
        p = a.players[h.pid]
        col = self.readable(p.color)
        self.panel(img, x, y, w, ph, accent=self.SHUTTLE, title=self.t["smash_radar"])
        vw = T.draw(img, f"{h.speed_kmh:.0f}", x + S(12), y + ph - S(26), S(46), self.WHITE, "bold", "lb")[0]
        T.draw(img, self.t["speed_unit"], x + S(18) + vw, y + ph - S(32), S(17), self.MUTED, "semi", "lb")
        T.draw(img, p.name[:14], x + w - S(12), y + ph - S(32), S(17), col, "bold", "rb")
        if any(o.frame < h.frame for o in self.smashes) and all(
            o.speed_kmh <= h.speed_kmh for o in self.smashes if o.frame < h.frame
        ):
            T.draw(img, self.t["record"], x + w - S(12), y + S(8), S(13), self.SHUTTLE, "bold", "rt")
        self.bar(
            img,
            x + S(12),
            y + ph - S(18),
            w - S(24),
            S(8),
            h.speed_kmh / SMASH_RADAR_MAX_KMH,
            self.SHUTTLE,
            segments=24,
        )
        if alpha < 1:
            img[y0:y1, x0:x1] = cv2.addWeighted(img[y0:y1, x0:x1], alpha, before, 1 - alpha, 0)

    def _landing(self, img, i) -> None:
        """Target marker where the shuttle landed (on the floor: exact court position)."""
        S, T, a = self.S, self.text, self.a
        dur = int(1.8 * a.fps)
        for r in self.rallies:
            if r.landing_court is None or not (r.landing_frame <= i < r.landing_frame + dur):
                continue
            age = (i - r.landing_frame) / dur
            good = r.reason == "winner"
            col = IN_COLOR if good else OUT_COLOR
            c = np.array(r.landing_court)
            pulse = 1 + 0.25 * math.sin(age * math.pi * 6)
            for rad, thick in ((0.45 * pulse, 2.5), (0.28, 1.5)):
                diamond = np.array(
                    [c + rad * np.array([math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)]) for k in range(4)]
                )
                aa_poly(img, a.court.to_image(diamond), col, S(thick), closed=True)
            aa_poly(img, a.court.circle(c, 0.7, 40), col, S(1.2), closed=True)
            p = a.court.to_image(c)
            label = self.t["in"] if good else self.t["net_short"] if r.reason == "net" else self.t["out_short"]
            tw, th = T.size(label, S(18), "bold")
            bx, by = int(p[0] - tw / 2 - S(8)), int(p[1] - S(56))
            self.box(img, bx, by, tw + S(16), th + S(4))
            cv2.rectangle(img, (bx, by), (bx + tw + S(16), by + th + S(4)), col, 1, cv2.LINE_AA)
            T.draw(img, label, p[0], by + S(2), S(18), col, "bold", "mt")

    def _banner(self, img, i) -> None:
        """'POINT <team>' banner when a rally ends, with why it was won (phase 3)."""
        S, T, a = self.S, self.text, self.a
        dur = int(2.6 * a.fps)
        why = {pt["rally"]: pt.get("hud") for pt in (a.coach or {}).get("points", [])}
        for r in self.rallies:
            if r.winner_side < 0 or not (r.end <= i < r.end + dur):
                continue
            age = (i - r.end) / dur
            alpha = 1.0 if age < 0.8 else max(0.0, (1 - age) / 0.2)
            col = self._team_color(r.winner_side)
            sa, sb = r.score_after
            hud = why.get(r.index) if self.o.show_reason else None
            sub = hud.get(self.o.lang, "") if hud else self.t.get(r.reason, self.t["point"])
            sub = f"{sub}   ·   {sa} - {sb}"
            w = int(min(self.W * 0.9, max(S(560), T.size(sub, S(18), "semi")[0] + S(56))))
            h = S(104)
            x, y = (self.W - w) // 2, int(self.H * 0.14)
            self.box(img, x, y, w, h, min(1.0, self.alpha + 0.05) * alpha)
            if self.theme == "broadcast":
                blend_round_rect(img, x, y, w, S(8), S(8), col, alpha, top_only=True)
            else:
                cv2.rectangle(img, (x, y), (x + w, y + S(4)), col, -1)
            title = f"{self.t['point']} · {a.team_names[r.winner_side]}"
            T.draw(img, title, self.W / 2, y + S(12), S(36), col, "bold", "mt", opacity=alpha)
            T.draw(img, sub, self.W / 2, y + h - S(12), S(18), self.WHITE, "semi", "mb", opacity=alpha)

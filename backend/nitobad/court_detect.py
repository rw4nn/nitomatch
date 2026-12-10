"""Court calibration helper: snap user-placed corners onto the painted lines.

Painted lines are thin, bright, low-saturation structures (morphological
top-hat). We project the full BWF line model through the homography given by
the 4 corners and nudge each corner (coarse to fine) to maximise the fraction
of model points that land on painted pixels.
"""

from __future__ import annotations

import cv2
import numpy as np

from .court import Court
from .courts import BADMINTON, CourtSpec


def line_mask(frame: np.ndarray, tophat_min: int = 28, sat_max: int = 90, dark: bool = False) -> np.ndarray:
    """Thin low-saturation lines: bright on a dark floor (top-hat) or, with
    dark=True, dark on a light floor (black-hat, e.g. black badminton lines on
    a wooden multi-sport floor)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    k = max(9, (frame.shape[0] // 60) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    if dark:
        hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        mask = (hat > tophat_min) & (hsv[..., 1] < sat_max) & (hsv[..., 2] < 150)
    else:
        hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        mask = (hat > tophat_min) & (hsv[..., 1] < sat_max) & (hsv[..., 2] > 100)
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _samples(court: Court, step_m: float = 0.1) -> np.ndarray:
    pts = []
    for p0, p1 in court.spec.lines:
        p0, p1 = np.array(p0, float), np.array(p1, float)
        n = max(2, int(np.linalg.norm(p1 - p0) / step_m))
        t = np.linspace(0, 1, n)[:, None]
        pts.append(p0 + (p1 - p0) * t)
    return court.to_image(np.concatenate(pts))


def plausible(corners: np.ndarray, shape) -> bool:
    """Reject degenerate / non-convex quadrilaterals."""
    h, w = shape[:2]
    c = np.asarray(corners, float)
    edges = np.roll(c, -1, axis=0) - c
    if np.linalg.norm(edges, axis=1).min() < 0.04 * max(h, w):
        return False
    area = 0.5 * abs(np.dot(c[:, 0], np.roll(c[:, 1], -1)) - np.dot(c[:, 1], np.roll(c[:, 0], -1)))
    if area < 0.02 * h * w:
        return False
    cross = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    return bool(np.all(cross > 0) or np.all(cross < 0))


def score(corners: np.ndarray, soft: np.ndarray, spec: CourtSpec = BADMINTON) -> float:
    if not plausible(corners, soft.shape):
        return 0.0
    try:
        pts = _samples(Court(corners, spec))
    except Exception:
        return 0.0
    h, w = soft.shape
    xi, yi = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    if inside.mean() < 0.8:
        return 0.0
    vals = np.zeros(len(pts))
    vals[inside] = soft[yi[inside], xi[inside]]
    return float(vals.mean())


def refine(
    corners: np.ndarray,
    soft: np.ndarray,
    radius: int = 8,
    iters: int = 3,
    origin: np.ndarray | None = None,
    max_shift: float | None = None,
    spec: CourtSpec = BADMINTON,
) -> np.ndarray:
    """Greedy coordinate search; with max_shift, no corner moves further than that
    from `origin` (the corners placed by hand): the snap only fine-tunes them."""
    best = corners.copy()
    best_s = score(best, soft, spec)
    for step in (4, 2, 1):
        for _ in range(iters):
            improved = False
            for k in range(4):
                for dx in range(-radius, radius + 1, step):
                    for dy in range(-radius, radius + 1, step):
                        if dx == 0 and dy == 0:
                            continue
                        cand = best.copy()
                        cand[k] += (dx, dy)
                        if max_shift is not None and np.linalg.norm(cand[k] - origin[k]) > max_shift:
                            continue
                        s = score(cand, soft)
                        if s > best_s:
                            best, best_s, improved = cand, s, True
            if not improved:
                break
        radius = max(2, radius // 2)
    return best


def snap_corners(frame: np.ndarray, corners, spec: CourtSpec = BADMINTON) -> dict:
    """Refine user-placed corners so the court model sits on the painted lines."""
    H, W = frame.shape[:2]
    scale = 1280 / max(H, W) if max(H, W) > 1280 else 1.0
    small = cv2.resize(frame, (int(W * scale), int(H * scale))) if scale != 1.0 else frame
    c0 = np.asarray(corners, float) * scale
    max_shift = 0.035 * max(small.shape[:2])  # ~45 px at 1280: a fine-tuning, not a new court

    def fit(mask):
        c = c0.copy()
        before = None
        for sigma, radius in ((4.0, 16), (2.0, 8), (1.2, 4)):
            soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
            soft = soft / max(soft.max(), 1e-6)
            if before is None:
                before = score(c, soft, spec)
            c = refine(c, soft, radius=radius, iters=2, origin=c0, max_shift=max_shift, spec=spec)
        after = score(c, soft, spec)
        # a dense mask scores high by chance: compare polarities by the lift over its density
        lift = after / max(float(soft.mean()), 1e-6)
        return lift, c, before, after

    # bright lines on a dark floor, or dark lines on a light floor (multi-sport halls)
    _, c, before, after = max(
        (fit(line_mask(small, tophat_min=14, sat_max=110, dark=d)) for d in (False, True)), key=lambda r: r[0]
    )
    return {"corners": (c / scale).round(1).tolist(), "score": round(after, 3), "score_before": round(before, 3)}

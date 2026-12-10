"""3D camera model from the court calibration.

The 4 clicked court corners give the floor homography H = K [r1 r2 t]. With
square pixels and the principal point at the image centre, the only unknown
intrinsic is the focal length f:
  * r1 and r2 must be orthogonal and of equal norm, which gives a first
    estimate of f straight from H (Zhang's planar calibration, one view);
  * the white tape at the top of the net (1.55 m at the posts, 1.524 m in the
    middle) is then used to refine f: we pick the focal length whose
    projected net top falls on the brightest thin horizontal ridge of the
    median background image.
With K, R and t we can project any 3D point (court metres, z up) to the image,
which is what the 3D shuttle trajectory fit needs.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .court import Court
from .courts import BADMINTON, CourtSpec

# Badminton's net, kept as module constants for the callers that still read them directly.
NET_POST_H = BADMINTON.net_post_h  # m, net height at the posts (on the doubles sidelines)
NET_CENTER_H = BADMINTON.net_center_h  # m, net height at the centre of the court


def net_height(x: np.ndarray | float, spec: CourtSpec = BADMINTON) -> np.ndarray | float:
    """Height of the net tape across the court: a sagging line, or a straight one."""
    return spec.net_height(x)


@dataclass
class Camera:
    K: np.ndarray  # (3, 3)
    R: np.ndarray  # (3, 3) world -> camera (columns: x, y, z axes of the court)
    t: np.ndarray  # (3,)
    width: int
    height: int
    source: str = "homography"  # homography | net | manual | default
    corner_error: float = 0.0  # mean reprojection error of the 4 corners (px)
    spec: CourtSpec = BADMINTON  # the court the camera was solved on

    @property
    def f(self) -> float:
        return float(self.K[0, 0])

    @property
    def center(self) -> np.ndarray:
        """Camera position in court metres."""
        return -np.linalg.inv(self.R) @ self.t

    @property
    def P(self) -> np.ndarray:
        return self.K @ np.hstack([self.R, self.t[:, None]])

    # ----------------------------------------------------------- projection
    def project(self, X: np.ndarray) -> np.ndarray:
        """(..., 3) court metres -> (..., 2) pixels."""
        X = np.asarray(X, dtype=np.float64)
        cam = X @ self.R.T + self.t
        z = np.where(np.abs(cam[..., 2:3]) < 1e-6, 1e-6, cam[..., 2:3])
        uv = cam[..., :2] / z
        return uv * self.K[[0, 1], [0, 1]] + self.K[[0, 1], [2, 2]]

    def ray(self, uv) -> tuple[np.ndarray, np.ndarray]:
        """Viewing ray of a pixel: (camera centre, unit direction) in court metres."""
        x = np.linalg.inv(self.K) @ np.array([uv[0], uv[1], 1.0])
        d = np.linalg.inv(self.R) @ x
        return self.center, d / np.linalg.norm(d)

    def point_at_height(self, uv, z: float) -> np.ndarray | None:
        """Point of the pixel's viewing ray at height z (None if the ray never gets there)."""
        c, d = self.ray(uv)
        if abs(d[2]) < 1e-6:
            return None
        s = (z - c[2]) / d[2]
        return c + s * d if s > 0 else None

    def point_on_vertical_plane(
        self, uv, a, b, min_angle: float = 0.25, max_z: float = 8.0, extend: float = 0.3
    ) -> np.ndarray | None:
        """Pixel ray ∩ the vertical plane through ground points a and b (a shot from a to b
        flies in it). None when the ray is nearly in the plane (depth undefined), or the point
        is not between a and b (± extend) at a height a shuttle reaches."""
        a = np.asarray(a, dtype=np.float64)
        d = np.asarray(b, dtype=np.float64) - a
        if np.hypot(*d) < 0.5:
            return None
        n = np.array([-d[1], d[0], 0.0]) / np.hypot(*d)
        c, ray = self.ray(uv)
        den = float(n @ ray)
        if abs(den) < min_angle:
            return None
        s = float(n @ (np.array([a[0], a[1], 0.0]) - c)) / den
        if s <= 0:
            return None
        p = c + s * ray
        u = float((p[:2] - a) @ d) / float(d @ d)
        if not (-extend <= u <= 1 + extend and -0.1 <= p[2] <= max_z):
            return None
        return p

    def depth(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return (X @ self.R.T + self.t)[..., 2]

    def net_polyline(self, n: int = 24) -> dict:
        """Image points of the net (posts + tape) for display / checks."""
        x = np.linspace(0, self.spec.width, n)
        tape = np.stack([x, np.full(n, self.spec.net_y), self.spec.net_height(x)], axis=1)
        posts = [
            np.array([[0, self.spec.net_y, 0], [0, self.spec.net_y, self.spec.net_post_h]]),
            np.array([[self.spec.width, self.spec.net_y, 0], [self.spec.width, self.spec.net_y, self.spec.net_post_h]]),
        ]
        return {"tape": self.project(tape).tolist(), "posts": [self.project(p).tolist() for p in posts]}

    def to_json(self) -> dict:
        c = self.center
        return {
            "f": round(self.f, 1),
            "source": self.source,
            "corner_error": round(self.corner_error, 1),
            "position": [round(float(v), 2) for v in c],
            **self.net_polyline(),
        }

    # ----------------------------------------------------------- building
    @staticmethod
    def _homography(court: Court) -> np.ndarray:
        H = court.H_court_to_img
        return H / H[2, 2]

    @classmethod
    def from_focal(cls, court: Court, width: int, height: int, f: float, source: str = "homography") -> "Camera":
        """Camera pose for a given focal length: planar PnP on the 4 court corners."""
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        obj = np.hstack([court.spec.corners(), np.zeros((4, 1))])
        img = court.image_corners.astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            raise ValueError("camera pose failed")
        R = cv2.Rodrigues(rvec)[0]
        t = tvec.ravel().astype(np.float64)
        if (-R.T @ t)[2] < 0:  # z must point up: the camera is above the floor
            R = R.copy()
            R[:, 2] = -R[:, 2]
        cam = cls(K=K, R=R, t=t, width=width, height=height, source=source, spec=court.spec)
        cam.corner_error = float(np.mean(np.linalg.norm(cam.project(obj) - img, axis=1)))
        return cam

    @classmethod
    def focal_from_homography(cls, court: Court, width: int, height: int) -> float | None:
        H = cls._homography(court)
        cx, cy = width / 2, height / 2
        h1, h2 = H[:, 0], H[:, 1]
        a1, b1 = h1[0] - cx * h1[2], h1[1] - cy * h1[2]
        a2, b2 = h2[0] - cx * h2[2], h2[1] - cy * h2[2]
        cands = []
        if abs(h1[2] * h2[2]) > 1e-12:
            cands.append(-(a1 * a2 + b1 * b2) / (h1[2] * h2[2]))
        if abs(h2[2] ** 2 - h1[2] ** 2) > 1e-12:
            cands.append((a1**2 + b1**2 - a2**2 - b2**2) / (h2[2] ** 2 - h1[2] ** 2))
        fs = [np.sqrt(c) for c in cands if c > 0]
        fs = [f for f in fs if 0.3 * width < f < 4 * width]
        return float(np.median(fs)) if fs else None

    @classmethod
    def calibrate(
        cls, court: Court, width: int, height: int, background: np.ndarray | None = None, focal: float | None = None
    ) -> "Camera":
        """Best camera for this court: manual focal > net tape fit > homography > default."""
        if focal:
            return cls.from_focal(court, width, height, float(focal), "manual")
        f0 = cls.focal_from_homography(court, width, height)
        source = "homography"
        if f0 is None:
            f0, source = 0.75 * width, "default"  # ~ 80 deg horizontal field of view
        if background is not None:
            f_net = cls._fit_net(court, width, height, background, f0)
            if f_net is not None:
                return cls.from_focal(court, width, height, f_net, "net")
        return cls.from_focal(court, width, height, f0, source)

    @classmethod
    def _fit_net(cls, court: Court, width: int, height: int, background: np.ndarray, f0: float) -> float | None:
        """Refine f with the net tape: a bright thin ridge right above the net line."""
        gray = (
            cv2.cvtColor(background, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if background.ndim == 3
            else background.astype(np.float32)
        )
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        # ridge = pixel brighter than the pixels a few px above and below it
        d = max(3, int(round(height / 220)))
        up = np.roll(gray, d, axis=0)
        down = np.roll(gray, -d, axis=0)
        ridge = np.minimum(gray - up, gray - down)
        ridge = cv2.dilate(ridge, np.ones((3, 1), np.uint8))  # tolerate 1 px misalignment
        x = np.linspace(0.12 * court.spec.width, 0.88 * court.spec.width, 60)
        tape = np.stack([x, np.full_like(x, court.spec.net_y), court.spec.net_height(x)], axis=1)

        def score(f: float) -> float:
            cam = cls.from_focal(court, width, height, f)
            uv = np.round(cam.project(tape)).astype(int)
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= d) & (uv[:, 1] < height - d)
            if ok.sum() < 0.6 * len(uv):
                return -np.inf
            vals = ridge[uv[ok, 1], uv[ok, 0]]
            # robust mean (players may hide part of the tape), minus the
            # inconsistency with the clicked corners
            return float(np.mean(np.sort(vals)[len(vals) // 4 :])) - 0.5 * cam.corner_error

        fs = f0 * np.exp(np.linspace(np.log(0.6), np.log(1.6), 121))
        sc = np.array([score(f) for f in fs])
        if not np.isfinite(sc).any():
            return None
        i = int(np.nanargmax(sc))
        # accept only a clear, bright ridge (white tape against the background)
        finite = sc[np.isfinite(sc)]
        if sc[i] < 12 or sc[i] < np.median(finite) + 3 * (np.median(np.abs(finite - np.median(finite))) + 1e-3):
            return None
        # sub-step refinement
        lo, hi = fs[max(0, i - 1)], fs[min(len(fs) - 1, i + 1)]
        fine = np.linspace(lo, hi, 21)
        return float(fine[int(np.argmax([score(f) for f in fine]))])


def background_image(video, n: int = 25) -> np.ndarray:
    """Median of frames spread over the video: players and shuttle vanish."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    frames = []
    for i in np.linspace(0, max(0, total - 2), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
    cap.release()
    if not frames:
        raise ValueError("cannot read video")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)

"""3D shuttle flights from a single camera.

Between two hits a shuttlecock only feels gravity and air drag, which is
quadratic in speed:  a = g - |v| v / L,  L = vt^2 / g ~ 4.6 m  (terminal
velocity vt ~ 6.7 m/s). A flight is therefore fully described by its start
position p0 and start velocity v0 (6 numbers). We find them by matching the
projected flight to the 2D shuttle detections (camera from camera.py), with
soft priors that the shuttle leaves the hitter's racket (near the hitter,
at a height given by the contact type) and reaches the next hitter's racket.
Gravity gives the metric scale, which is what makes depth recoverable from a
single view (as in MonoTrack, Liu & Wang 2022).

From a fitted flight we get: where it would land (even when the landing
itself is not visible), its height when crossing the net, its apex and its
true initial speed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import Camera
from .cancel import checkpoint
from .court import COURT_LENGTH, COURT_WIDTH
from .courts import BADMINTON, CourtSpec

G = 9.81
DRAG_L = 4.6
SUB = 1  # integration steps per video frame (error < 2 mm vs. an exact solver)
PX_SIGMA = 4.0  # TrackNet position noise, in pixels of a 1080p image (scaled with the video height)
MAX_V0 = 115.0  # m/s (~415 km/h, above the world record smash)
ROBUST_C = 2.0  # soft-L1 scale on the observations (in PX_SIGMA units)
CONTACT_Z = {"overhead": (2.6, 0.45), "body": (1.3, 0.45), "low": (0.55, 0.35), "": (1.6, 0.9)}
_GVEC = np.array([0.0, 0.0, -G])


# ------------------------------------------------------------------ physics
def simulate(p0: np.ndarray, v0: np.ndarray, n: int, fps: float, sub: int = SUB, drag_l: float = DRAG_L) -> np.ndarray:
    """Positions at frames 0..n after the start, batched: (B, 3) -> (B, n + 1, 3).

    `drag_l` is L = vt^2 / g of the object in play: 4.6 m for a shuttle (terminal velocity
    about 6.7 m/s), about 49 m for a depressurized tennis ball (~22 m/s). It is the one
    number that decides the shape of a flight, so it comes from the sport, not from here.

    Strang splitting: drift + drag (exact: speed s/(1 + k s t) along a fixed
    direction, distance ln(1 + k s t)/k), then a gravity kick, then drift + drag."""
    p = np.array(p0, dtype=np.float64, ndmin=2)
    v = np.array(v0, dtype=np.float64, ndmin=2)
    h = 1.0 / (fps * sub)
    out = np.empty((p.shape[0], n + 1, 3))
    out[:, 0] = p
    k = 1.0 / drag_l

    def drag(p, v, tau):
        s = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        ks = k * s * tau
        return p + v / s * (np.log1p(ks) / k), v / (1.0 + ks)

    for i in range(1, n + 1):
        for _ in range(sub):
            p, v = drag(p, v, h / 2)
            v = v + _GVEC * h
            p, v = drag(p, v, h / 2)
        out[:, i] = p
    return out


_LO = np.array([-6, -8, 0.0, -MAX_V0 * 1.2, -MAX_V0 * 1.2, -MAX_V0])
_HI = np.array([COURT_WIDTH + 6, COURT_LENGTH + 8, 4.5, MAX_V0 * 1.2, MAX_V0 * 1.2, MAX_V0])
_EPS = np.array([1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2])


def _batched_lm(fun, X0: np.ndarray, lo: np.ndarray, hi: np.ndarray, iters: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Levenberg-Marquardt run on several starting points at once.

    `fun` maps (B, 6) parameters to (B, m) residuals. All the starting points
    and all the finite-difference columns go through the simulator in a single
    batch, which is what makes it fast in numpy."""
    X = np.clip(np.array(X0, dtype=np.float64), lo, hi)
    M, P = X.shape
    lam = np.full(M, 1e-2)
    cost = 0.5 * (fun(X) ** 2).sum(1)
    active = np.ones(M, bool)
    eye = np.eye(P)
    for _ in range(iters):
        idx = np.nonzero(active)[0]
        if not len(idx):
            break
        Xa = X[idx]
        batch = np.concatenate([Xa[:, None, :], Xa[:, None, :] + eye[None] * _EPS[None, :, None]], axis=1)
        R = fun(batch.reshape(-1, P)).reshape(len(idx), P + 1, -1)
        r0 = R[:, 0]
        J = ((R[:, 1:] - r0[:, None]) / _EPS[None, :, None]).transpose(0, 2, 1)  # (k, m, P)
        JTJ = J.transpose(0, 2, 1) @ J
        g = (J.transpose(0, 2, 1) @ r0[..., None])[..., 0]
        D = np.einsum("kii->ki", JTJ) + 1e-9
        A = JTJ + lam[idx, None, None] * (D[:, :, None] * eye[None])
        try:
            dx = -np.linalg.solve(A, g[..., None])[..., 0]
        except np.linalg.LinAlgError:
            dx = -g / D
        Xn = np.clip(Xa + dx, lo, hi)
        cn = 0.5 * (fun(Xn) ** 2).sum(1)
        better = cn < cost[idx]
        gain = np.where(better, (cost[idx] - cn) / np.maximum(cost[idx], 1e-12), 0.0)
        X[idx[better]] = Xn[better]
        cost[idx[better]] = cn[better]
        lam[idx] = np.where(better, lam[idx] * 0.3, lam[idx] * 8.0)
        # converged: tiny relative gain on a successful step, or the damping blew up
        done = (better & (gain < 1e-6)) | (lam[idx] > 1e7)
        active[idx[done]] = False
    return X, cost


# ------------------------------------------------------------------- flights
@dataclass
class Flight:
    f0: int  # hit frame (start of the flight)
    f1: int  # next hit / last frame used
    p0: np.ndarray
    v0: np.ndarray
    n_obs: int
    rms_px: float
    span_s: float  # time covered by the observations
    path: np.ndarray = field(repr=False, default=None)  # (m, 3) per frame from f0 until the floor
    landing: tuple[float, float] | None = None  # where it reaches the floor (court m)
    landing_frame: float = -1.0
    net_z: float | None = None  # height when crossing the net plane (None: never crosses)
    net_x: float | None = None
    spec: CourtSpec = BADMINTON  # the court the flight was fitted on
    apex: float = 0.0
    last_obs_z: float = 0.0  # height at the last observation (short extrapolation = reliable)
    first_gap: int = 0  # frames between the hit and the first observation
    outliers: int = 0
    rms_tail: float = 0.0  # reprojection error on the second half of the observations
    landing_ok: bool = False  # the descent is seen down to ~1 m: trustworthy landing point
    ok: bool = False  # trustworthy shape (landing, net clearance, apex)
    speed_ok: bool = False  # trustworthy initial speed

    @property
    def speed_kmh(self) -> float:
        return float(np.linalg.norm(self.v0) * 3.6)

    @property
    def elevation_deg(self) -> float:
        h = float(np.hypot(self.v0[0], self.v0[1]))
        return float(np.degrees(np.arctan2(self.v0[2], max(h, 1e-6))))

    @property
    def net_clearance(self) -> float | None:
        if self.net_z is None or self.net_x is None:
            return None
        return float(self.net_z - self.spec.net_height(np.clip(self.net_x, 0, self.spec.width)))

    @property
    def crosses_net(self) -> bool:
        c = self.net_clearance
        return c is not None and c > -0.02

    def at(self, f: int) -> np.ndarray | None:
        i = f - self.f0
        if self.path is None or i < 0 or i >= len(self.path):
            return None
        return self.path[i]

    def to_json(self, fps: float) -> dict:
        return {
            "speed_kmh": round(self.speed_kmh, 1),
            "elevation_deg": round(self.elevation_deg, 1),
            "contact_z": round(float(self.p0[2]), 2),
            "apex_m": round(self.apex, 2),
            "net_clearance_m": None if self.net_clearance is None else round(self.net_clearance, 2),
            "landing": None if self.landing is None else [round(v, 2) for v in self.landing],
            "landing_t": round(self.landing_frame / fps, 2) if self.landing_frame >= 0 else None,
            "n_obs": self.n_obs,
            "rms_px": round(self.rms_px, 1),
        }


class FlightFitter:
    def __init__(self, cam: Camera, fps: float, drag_l: float = DRAG_L):
        self.cam = cam
        self.fps = fps
        # L = vt^2 / g of the object in play (see simulate): the sport brings its own
        self.drag_l = float(drag_l)
        # image errors are measured in pixels of a 1080p image, so that the
        # tolerances below do not depend on the resolution of the video
        self.px = max(float(cam.height), 1.0) / 1080.0

    def _residuals(
        self, theta: np.ndarray, n: int, obs_i: np.ndarray, obs_uv: np.ndarray, start: tuple, end: tuple | None
    ) -> np.ndarray:
        """Residuals for a batch of parameter vectors (B, 6) -> (B, m)."""
        th = np.atleast_2d(theta)
        path = simulate(th[:, :3], th[:, 3:], n, self.fps, drag_l=self.drag_l)
        res = []
        if len(obs_i):
            uv = self.cam.project(path[:, obs_i])  # (B, k, 2)
            e = np.linalg.norm(uv - obs_uv[None], axis=2) / (PX_SIGMA * self.px)  # (B, k)
            # soft-L1 pseudo residual: quadratic near 0, linear for outliers
            res.append(np.sqrt(2 * ROBUST_C**2 * (np.sqrt(1 + (e / ROBUST_C) ** 2) - 1)))
        sxy, sz, s_sig_xy, s_sig_z = start
        res.append((th[:, :2] - sxy) / s_sig_xy)
        res.append(((th[:, 2] - sz) / s_sig_z)[:, None])
        if end is not None:
            exy, ez, e_sig_xy, e_sig_z = end
            pe = path[:, n]
            res.append((pe[:, :2] - exy) / e_sig_xy)
            res.append(((pe[:, 2] - ez) / e_sig_z)[:, None])
        # the shuttle stays above the floor while in flight, and is not faster than a record smash
        res.append(np.minimum(path[:, 1:n, 2], 0.0) / 0.1)
        sp = np.linalg.norm(th[:, 3:], axis=1)
        res.append((np.maximum(sp - MAX_V0, 0.0) / 5.0)[:, None])
        return np.concatenate(res, axis=1)

    def fit(
        self,
        f0: int,
        f1: int,
        obs_f: np.ndarray,
        obs_uv: np.ndarray,
        start: tuple,
        end: tuple | None,
        direction: np.ndarray,
        inits: np.ndarray | None = None,
    ) -> Flight | None:
        """Fit one flight. start/end: (xy, z, sigma_xy, sigma_z); `end` is None for
        the last shot of a rally (it flies until it lands)."""
        checkpoint()  # hundreds of fits per match: where a cancelled analysis leaves the events step
        obs_f = np.asarray(obs_f, dtype=int)
        n = (f1 - f0) if end is not None else int(obs_f.max() - f0) if len(obs_f) else 0
        if n < 2:
            return None
        obs_i = obs_f - f0

        def residuals(th, oi, ouv):
            return self._residuals(th, n, oi, ouv, start, end)

        sxy, sz = np.asarray(start[0], float), float(start[1])
        dirh = direction / max(np.linalg.norm(direction), 1e-9)
        if end is not None:
            d = float(np.linalg.norm(np.asarray(end[0]) - sxy))
            T = n / self.fps
            vh0 = self.drag_l * (np.exp(min(d, 25) / self.drag_l) - 1) / max(T, 1e-3)
            speeds = [vh0 * 0.8, vh0 * 1.3]
            vzs = [-6.0, 2.0, 10.0]
        else:
            speeds = [10.0, 25.0, 55.0]
            vzs = [-10.0, 1.0, 10.0]
        if inits is None:
            inits = np.array([np.r_[sxy, np.clip(sz, 0.05, 4.4), dirh * sp, vz] for sp in speeds for vz in vzs])
        X, cost = _batched_lm(lambda th: residuals(th, obs_i, obs_uv), inits, _LO, _HI, iters=40)
        best = X[int(np.argmin(cost))]
        outliers = 0
        if len(obs_i) >= 6:
            # drop gross outliers (false detections, a second shuttle...) and refit
            path = simulate(best[:3], best[3:], n, self.fps, drag_l=self.drag_l)[0]
            err = np.linalg.norm(self.cam.project(path[obs_i]) - obs_uv, axis=1) / self.px
            keep = err < max(4 * PX_SIGMA, 3 * float(np.median(err)))
            if 0 < (~keep).sum() and keep.sum() >= 5:
                obs_f, obs_i, obs_uv = obs_f[keep], obs_i[keep], obs_uv[keep]
                X, _ = _batched_lm(lambda th: residuals(th, obs_i, obs_uv), best[None], _LO, _HI, iters=25)
                best = X[0]
                outliers = int((~keep).sum())
        th = best
        path = simulate(th[:3], th[3:], n, self.fps, drag_l=self.drag_l)[0]
        rms_tail = 0.0
        if len(obs_i):
            err = np.linalg.norm(self.cam.project(path[obs_i]) - obs_uv, axis=1) / self.px
            rms = float(np.sqrt(np.mean(np.minimum(err, 60) ** 2)))
            rms_tail = float(np.sqrt(np.mean(np.minimum(err[len(err) // 2 :], 60) ** 2)))
            span = float((obs_f.max() - obs_f.min()) / self.fps)
            last_z = float(path[obs_i[-1], 2])
            first_gap = int(obs_i[0])
        else:
            rms, span, last_z, first_gap = 0.0, 0.0, float(path[-1, 2]), n
        fl = Flight(
            f0=f0,
            f1=f1,
            p0=th[:3].copy(),
            v0=th[3:].copy(),
            n_obs=int(len(obs_i)),
            rms_px=rms,
            span_s=span,
            last_obs_z=last_z,
            first_gap=first_gap,
            outliers=outliers,
            spec=self.cam.spec,
        )
        start_err = float(np.linalg.norm(th[:2] - sxy))
        fl.ok = bool(
            fl.n_obs >= 6
            and rms <= 6.0
            and span >= 0.2
            and outliers <= 0.25 * (fl.n_obs + outliers)
            and 0.15 < th[2] < 3.6
            and start_err < 2.0
            and fl.speed_kmh < 360
        )
        # the initial speed is only measured when the shuttle is seen right after the hit
        fl.speed_ok = bool(fl.ok and first_gap <= max(4, int(round(0.13 * self.fps))))
        fl.rms_tail = rms_tail
        fl.landing_ok = bool(
            fl.n_obs >= 6
            and span >= 0.2
            and rms_tail <= 6.0
            and rms <= 10.0
            and last_z < 1.2
            and outliers <= 0.25 * (fl.n_obs + outliers)
        )
        self._extend(fl)
        return fl

    def fit_from_first_obs(
        self, obs_f: np.ndarray, obs_uv: np.ndarray, hitter_xy: np.ndarray, direction: np.ndarray
    ) -> Flight | None:
        """Open flight started at its first observation rather than at the hit.

        The exact hit time and racket position do not matter any more, which is
        what we want for the landing point of the last shot: it only depends on
        the observed descent."""
        obs_f = np.asarray(obs_f, dtype=int)
        if len(obs_f) < 6:
            return None
        f0 = int(obs_f[0])
        dirh = direction / max(np.linalg.norm(direction), 1e-9)
        inits = []
        for z in (0.8, 1.6, 2.6, 3.6):
            p0 = self.cam.point_at_height(obs_uv[0], z)
            if p0 is None or not (-6 < p0[0] < COURT_WIDTH + 6 and -8 < p0[1] < COURT_LENGTH + 8):
                continue
            for sp in (8.0, 20.0, 45.0):
                for vz in (-6.0, 3.0):
                    inits.append(np.r_[p0, dirh * sp, vz])
        # fallback: the point of the first ray closest to the hitter, at racket height
        c, d = self.cam.ray(obs_uv[0])
        target = np.r_[np.asarray(hitter_xy, float), 1.8]
        s_ = max(0.5, float(np.dot(target - c, d)))
        p0 = c + s_ * d
        if 0.0 < p0[2] < 4.4:
            for sp in (8.0, 20.0, 45.0):
                for vz in (-6.0, 3.0):
                    inits.append(np.r_[p0, dirh * sp, vz])
        if not inits:
            return None
        return self.fit(
            f0,
            int(obs_f[-1]),
            obs_f,
            obs_uv,
            (np.asarray(hitter_xy, float), 1.8, 3.0, 1.5),
            None,
            direction,
            inits=np.array(inits),
        )

    def _extend(self, fl: Flight, max_s: float = 5.0) -> None:
        """Fly on until the floor: landing point, net crossing, apex."""
        net_y = self.cam.spec.net_y
        m = int(max_s * self.fps)
        path = simulate(fl.p0, fl.v0, m, self.fps, drag_l=self.drag_l)[0]
        below = np.nonzero(path[1:, 2] <= 0)[0]
        if len(below):
            j = int(below[0]) + 1
            a = path[j - 1, 2] / max(path[j - 1, 2] - path[j, 2], 1e-9)
            land = path[j - 1] + a * (path[j] - path[j - 1])
            fl.landing = (float(land[0]), float(land[1]))
            fl.landing_frame = fl.f0 + (j - 1) + a
            path = np.vstack([path[:j], land[None]])
        fl.path = path
        fl.apex = float(path[:, 2].max())
        side0 = np.sign(fl.p0[1] - net_y)
        cross = np.nonzero(np.sign(path[:, 1] - net_y) != side0)[0]
        if len(cross):
            j = int(cross[0])
            a = (net_y - path[j - 1, 1]) / (path[j, 1] - path[j - 1, 1])
            pt = path[j - 1] + a * (path[j] - path[j - 1])
            fl.net_z, fl.net_x = float(pt[2]), float(pt[0])

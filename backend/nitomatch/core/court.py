"""Court models: the geometry each sport is played on.

Court coordinates are in metres and shared by every sport:
    x : across the court, 0 .. width (doubles width)
    y : along the court,  0 .. length (baseline of side A -> baseline of side B)
The net stands at y = length / 2, z points up. Side A (y < net) is the half whose
baseline was clicked first during calibration, usually the camera side.

A `CourtSpec` is what changes from one sport to another: dimensions, the height of the
net (constant, or sagging between the posts), the painted lines, and whether the court
has service boxes. Everything that stays the same (homography, camera, tracking, HUD
layout) reads the numbers from here instead of the module constants of one sport.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

Segment = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class CourtSpec:
    """One sport's court: dimensions, net and painted lines."""

    id: str
    length: float  # m, baseline to baseline
    width: float  # m, double sidelines
    net_post_h: float  # m, height of the tape at the posts
    net_center_h: float  # m, height of the tape at the centre (equal: no sag)
    singles_inset: float  # m, singles sideline inside the doubles one
    lines: tuple[Segment, ...]  # painted lines, in court metres
    service_boxes: bool = True  # a short service line and a centre line are painted

    # ------------------------------------------------------------- geometry
    @property
    def net_y(self) -> float:
        return self.length / 2

    @property
    def singles_width(self) -> float:
        return self.width - 2 * self.singles_inset

    def corners(self) -> np.ndarray:
        """The 4 outer corners, in the order the UI gives them: side A baseline first."""
        return np.array(
            [[0.0, 0.0], [self.width, 0.0], [self.width, self.length], [0.0, self.length]], dtype=np.float64
        )

    def net_height(self, x: np.ndarray | float) -> np.ndarray | float:
        """Height of the tape across the court: a sagging line, or a straight one."""
        u = (np.asarray(x, dtype=np.float64) / self.width) * 2 - 1
        return self.net_center_h + (self.net_post_h - self.net_center_h) * u**2

    def side_of(self, y: float) -> int:
        """0 for side A (y < net), 1 for side B."""
        return 0 if y < self.net_y else 1

    def inside(self, pos, margin: float = 0.0, singles: bool = False) -> bool:
        """Is a court point inside the playing area (doubles by default)?"""
        x, y = pos
        x0 = self.singles_inset if singles else 0.0
        x1 = self.width - self.singles_inset if singles else self.width
        return bool(x0 - margin <= x <= x1 + margin and -margin <= y <= self.length + margin)

    def with_net(self, height: float, id: str | None = None) -> "CourtSpec":
        """The same court with a net of another height, taut across its whole width."""
        return replace(self, id=id or self.id, net_post_h=height, net_center_h=height)

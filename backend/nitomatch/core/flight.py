"""How the object in play flies: what the flight model needs to know about a ball or a shuttle.

Only the drag is per sport here: the trajectory fitter (`nitobad.trajectory`) is shared, and
a sport profile hands it the constant that turns the model into the flight of its object.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class FlightSpec:
    """How the object in play flies: a = g - |v| v / L, with L = vt^2 / g.

    Drag is the whole shape of a flight: a shuttle falls almost vertically after a smash,
    a depressurized ball keeps its line. 4.6 m (vt 6.7 m/s) for a shuttle, about 49 m
    (vt 22 m/s) for a beach tennis ball — see the derivation in the flight model.
    """

    drag_l: float
    max_v0: float = 115.0  # m/s, above any hit worth believing

    @property
    def terminal_speed(self) -> float:
        return math.sqrt(9.81 * self.drag_l)

    def to_json(self) -> dict:
        return {"drag_l": self.drag_l, "terminal_speed": round(self.terminal_speed, 1)}

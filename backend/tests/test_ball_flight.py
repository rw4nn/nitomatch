"""The flight of the object in play depends on the sport (trajectory.py, sports.py).

A shuttle drops out of the air; a depressurized tennis ball keeps its line. The same throw
through both drag lengths shows the difference, and the fitter must use the drag it is
given — otherwise every 3D landing and every speed of a second sport is silently wrong.
"""

import numpy as np
import pytest

from nitobad import sports
from nitobad.camera import Camera
from nitobad.court import Court
from nitobad.courts import BADMINTON
from nitobad.sports import SHUTTLE
from nitobad.trajectory import Flight, FlightFitter, simulate
from nitomatch.sports.beach_tennis.court import BEACH_TENNIS
from nitomatch.sports.beach_tennis.sport import BALL


def test_the_two_objects_have_the_terminal_speed_they_are_known_for():
    assert SHUTTLE.terminal_speed == pytest.approx(6.7, abs=0.05)  # shuttlecock, ~6.7 m/s
    assert BALL.terminal_speed == pytest.approx(21.9, abs=0.3)  # depressurized ball, ~22 m/s
    assert sports.sport("beach_tennis").flight is BALL and sports.BADMINTON.flight is SHUTTLE


def test_the_same_throw_does_not_fly_the_same_way():
    p0 = np.array([4.0, 14.0, 1.0])  # near the baseline of side B, 1 m up
    v0 = np.array([0.5, -12.0, 6.0])  # towards the net, climbing
    shuttle = simulate(p0, v0, 60, 30.0, drag_l=SHUTTLE.drag_l)[0]
    ball = simulate(p0, v0, 60, 30.0, drag_l=BALL.drag_l)[0]
    travelled_shuttle = 14.0 - shuttle[-1, 1]
    travelled_ball = 14.0 - ball[-1, 1]
    assert travelled_ball > 2 * travelled_shuttle  # the ball is nearly ballistic
    assert ball[20, 2] > shuttle[20, 2] + 0.3  # and still up when the shuttle has dropped


def _camera(spec):
    img = np.array([[300.0, 1000.0], [1600.0, 1000.0], [1150.0, 420.0], [700.0, 420.0]])
    return Camera.calibrate(Court(img, spec), 1920, 1080)


def _flight(spec):
    """A flight leaving the near baseline at 13 m/s, climbing: enough to reach the net."""
    return Flight(
        f0=0,
        f1=1,
        p0=np.array([4.0, 14.0, 1.0]),
        v0=np.array([0.5, -12.0, 6.0]),
        n_obs=8,
        rms_px=1.0,
        span_s=0.5,
        spec=spec,
    )


def test_the_fitter_follows_the_drag_it_is_given():
    cam = _camera(BEACH_TENNIS)

    as_ball = _flight(BEACH_TENNIS)
    FlightFitter(cam, 30.0, drag_l=BALL.drag_l)._extend(as_ball)
    as_shuttle = _flight(BEACH_TENNIS)
    FlightFitter(cam, 30.0, drag_l=SHUTTLE.drag_l)._extend(as_shuttle)

    start = np.array([4.0, 14.0])
    reach_ball = float(np.linalg.norm(np.asarray(as_ball.landing) - start))
    reach_shuttle = float(np.linalg.norm(np.asarray(as_shuttle.landing) - start))
    assert reach_ball > 2 * reach_shuttle
    # the net is 1.70 m high on this court, and the flight was fitted with the ball's drag
    assert as_ball.net_clearance is not None and as_ball.net_clearance > 0


def test_a_shuttle_flight_keeps_its_badminton_defaults():
    cam = _camera(BADMINTON)
    assert FlightFitter(cam, 30.0).drag_l == pytest.approx(4.6)

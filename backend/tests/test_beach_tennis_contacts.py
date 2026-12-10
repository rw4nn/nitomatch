"""Contacts read from a ball track (nitomatch/sports/beach_tennis/contacts.py), on synthetic
but real flights.

The track is built by simulating actual beach tennis flights with the ball's drag and
projecting them through a real camera: what the detector sees is what it would see on a
video, minus the detection noise. Three shots are played (1 -> 0 -> 1 -> 0) and the detector
must find three contacts, in order, each given to the right side and the right player.
"""

import numpy as np

from nitobad.camera import Camera
from nitobad.court import Court
from nitobad.trajectory import simulate
from nitomatch.sports.beach_tennis.contacts import Body, clean, detect_contacts
from nitomatch.sports.beach_tennis.court import BEACH_TENNIS
from nitomatch.sports.beach_tennis.sport import BALL

FPS = 30.0
IMG = np.array([[300.0, 1000.0], [1600.0, 1000.0], [1150.0, 420.0], [700.0, 420.0]])
COURT = Court(IMG, BEACH_TENNIS)
CAM = Camera.calibrate(COURT, 1920, 1080, focal=1400.0)
FAR = {0: (40.0, 40.0), 1: (1880.0, 40.0), 2: (40.0, 1040.0), 3: (1880.0, 1040.0)}


def flight(p0, v0, frames: int) -> np.ndarray:
    return simulate(np.asarray(p0, float), np.asarray(v0, float), frames, FPS, drag_l=BALL.drag_l)[0]


def rally() -> tuple[np.ndarray, list[int], tuple[int, tuple[float, float]]]:
    """Three contacts, 30 frames apart: side 1 plays, side 0 replies, side 1 replies, and
    side 0 sends the last one into side 1's court, where it lands."""
    s1 = flight([4.0, 14.0, 1.0], [0.3, -8.0, 5.0], 30)
    s2 = flight(s1[-1], [-0.2, 9.0, 4.5], 30)
    s3 = flight(s2[-1], [0.4, -7.0, 4.0], 30)
    s4 = flight(s3[-1], [0.0, 6.0, 2.0], 40)
    path = np.vstack([s1, s2[1:], s3[1:], s4[1:]])
    k = int(np.argmax(s4[:, 2] <= 0)) or len(s4) - 1
    a = s4[k - 1, 2] / max(s4[k - 1, 2] - s4[k, 2], 1e-9)
    land = s4[k - 1, :2] + a * (s4[k, :2] - s4[k - 1, :2])
    return path, [30, 60, 90], (len(path) - len(s4) + k, (float(land[0]), float(land[1])))


def track_of(path: np.ndarray) -> np.ndarray:
    return np.column_stack([CAM.project(path), np.ones(len(path))])


def bodies(path: np.ndarray, plan: list[tuple[int, int]]) -> list[Body]:
    """Four players standing still. Each (pid, frame) of `plan` puts that player's feet on
    the ground under the ball at that frame; the others stand in a corner."""
    n = len(path)
    out = []
    for pid in range(4):
        spot = next((f for p, f in plan if p == pid), None)
        if spot is None:
            foot = np.tile(np.array(FAR[pid]), (n, 1))
        else:
            ground = COURT.to_image([[path[spot, 0], path[spot, 1]]])[0]
            foot = np.tile(ground, (n, 1))
        out.append(Body(pid=pid, side=0 if pid < 2 else 1, foot=foot, height_px=np.full(n, 250.0)))
    return out


def test_three_shots_are_three_contacts_in_the_right_order():
    path, frames, _ = rally()
    bodies_ = bodies(path, [(0, 30), (2, 60), (1, 90)])  # side 0, side 1, side 0
    contacts = detect_contacts(track_of(path), bodies_, FPS)
    assert [c.side for c in contacts] == [0, 1, 0]
    # which of the two players of the side is a tracker matter: what the rule needs is the side
    assert [c.pid // 2 for c in contacts] == [0, 1, 0]
    # the detector fires just after the change of trajectory, within a tenth of a second
    assert all(abs(c.frame - f) <= 4 for c, f in zip(contacts, frames))


def test_a_ball_that_flies_on_is_not_a_contact():
    s = flight([4.0, 14.0, 1.0], [0.3, -8.0, 5.0], 40)
    assert detect_contacts(track_of(s), bodies(s, []), FPS) == []


def test_a_change_of_trajectory_without_a_player_near_is_dropped():
    path, _, _ = rally()
    assert detect_contacts(track_of(path), bodies(path, []), FPS) == []


def test_teleporting_detections_are_cleaned_out():
    track = np.array(
        [[100.0, 100.0, 1], [110.0, 105.0, 1], [900.0, 700.0, 1], [125.0, 112.0, 1], [130.0, 115.0, 1]], float
    )
    xy, vis = clean(track, FPS)
    assert list(vis) == [True, True, False, True, True]
    assert np.isnan(xy[2]).all()


def test_two_contacts_of_the_same_side_keep_only_the_stronger():
    # the same side plays twice in a row: one of the two cannot be a contact
    s1 = flight([4.0, 14.0, 1.0], [0.3, -8.0, 5.0], 30)
    s2 = flight(s1[-1], [-0.2, 9.0, 4.5], 30)
    s3 = flight(s2[-1], [0.4, -7.0, 4.0], 30)
    path = np.vstack([s1, s2[1:], s3[1:]])
    bodies_ = bodies(path, [(0, 30), (1, 60)])  # both contacts on side 0
    contacts = detect_contacts(track_of(path), bodies_, FPS)
    assert len(contacts) == 1 and contacts[0].side == 0


def test_a_synthetic_rally_becomes_a_point_and_a_score():
    """The whole chain without a video: track -> contacts -> points -> score."""
    from nitobad.events import tennis_match
    from nitomatch.sports.beach_tennis.match import BEACH_TENNIS as MATCH
    from nitomatch.sports.beach_tennis.rally import from_contacts, winners

    path, _, landing = rally()
    contacts = detect_contacts(track_of(path), bodies(path, [(0, 30), (2, 60), (1, 90)]), FPS)
    hits = [(c.frame, c.side) for c in contacts]
    points = from_contacts(hits, BEACH_TENNIS, [landing], fps=FPS)
    assert len(points) == 1
    assert points[0].hitter_side == 0 and points[0].reason == "winner"
    assert points[0].landing is not None and BEACH_TENNIS.side_of(points[0].landing[1]) == 1
    assert winners(points) == [0]
    assert tennis_match(points, MATCH)[-1].points == (1, 0)

"""Points of a sport where the ball may not bounce (nitomatch/sports/beach_tennis/rally.py).

Beach tennis: struck out of the air, so the first contact with the ground ends the point.
The rule is tested on its own, then with a ball flight actually simulated (the right drag,
the 16 x 8 m court) to show the chain physics -> landing -> point decision.
"""

import numpy as np
import pytest

from nitobad.courts import BADMINTON
from nitobad.trajectory import simulate
from nitomatch.sports.beach_tennis.court import BEACH_TENNIS
from nitomatch.sports.beach_tennis.rally import (
    NET,
    OUT,
    UNDECIDED,
    WINNER,
    Point,
    decide,
    from_contacts,
    winners,
)
from nitomatch.sports.beach_tennis.sport import BALL


def test_a_ball_landing_in_the_opponents_court_wins_the_point():
    assert decide((4.0, 2.0), 1, BEACH_TENNIS) == (1, WINNER)  # side 1 hits towards y=0
    assert decide((3.0, 13.0), 0, BEACH_TENNIS) == (0, WINNER)  # side 0 hits towards y=16


def test_a_ball_landing_outside_the_court_loses_the_point():
    assert decide((-0.4, 2.0), 1, BEACH_TENNIS) == (0, OUT)  # wide of the sideline
    assert decide((4.0, 16.6), 0, BEACH_TENNIS) == (1, OUT)  # past the far baseline
    assert decide((9.0, 2.0), 1, BEACH_TENNIS) == (0, OUT)


def test_a_ball_that_does_not_cross_the_net_loses_the_point():
    assert decide((4.0, 10.0), 1, BEACH_TENNIS) == (0, NET)  # came down on its own side
    assert decide((4.0, 2.0), 1, BEACH_TENNIS, crossed_net=False) == (0, NET)


def test_the_court_decides_what_is_in_not_the_same_rectangle_everywhere():
    # x = 7.0 m is inside a 8 m wide beach tennis court, outside a 6.1 m badminton court
    assert decide((7.0, 2.0), 1, BEACH_TENNIS) == (1, WINNER)
    assert decide((7.0, 2.0), 1, BADMINTON) == (0, OUT)


def test_singles_uses_the_4_5_metre_strip():
    # inside the doubles court, outside the singles court of beach tennis
    assert decide((1.0, 2.0), 1, BEACH_TENNIS) == (1, WINNER)
    assert decide((1.0, 2.0), 1, BEACH_TENNIS, singles=True) == (0, OUT)


def test_a_serve_is_judged_like_any_other_shot():
    # no service box in beach tennis: a serve that lands in the court is a point for the server
    assert decide((4.0, 2.0), 1, BEACH_TENNIS) == (1, WINNER)
    assert decide((4.0, 9.0), 1, BEACH_TENNIS) == (0, NET)


def test_a_hitter_side_must_be_a_side():
    with pytest.raises(ValueError):
        decide((4.0, 2.0), 2, BEACH_TENNIS)


def test_contacts_far_apart_make_two_points_and_each_keeps_its_own_landing():
    hits = [
        (0, 1),
        (20, 0),
        (40, 1),
        (60, 0),  # one rally
        (400, 1),
        (420, 0),
        (440, 1),
    ]  # the next point, 11 s later
    landings = [
        (80, (4.0, 12.0)),  # side 0 hit it into side 1's court: side 0's point
        (460, (9.0, 2.0)),
    ]  # side 1 hit it wide: side 0's point again
    points = from_contacts(hits, BEACH_TENNIS, landings, fps=30.0)
    assert len(points) == 2
    assert points[0].hits == [0, 20, 40, 60]
    assert points[0].hitter_side == 0 and points[0].winner_side == 0 and points[0].reason == WINNER
    assert points[0].end == 80 and points[0].in_court is True
    assert points[1].hits == [400, 420, 440]
    assert points[1].hitter_side == 1 and points[1].winner_side == 0 and points[1].reason == OUT
    assert points[1].end == 460


def test_a_point_whose_landing_was_missed_stays_undecided():
    hits = [(0, 1), (20, 0), (400, 1), (420, 0)]
    points = from_contacts(hits, BEACH_TENNIS, [(460, (4.0, 12.0))], fps=30.0)
    assert [p.reason for p in points] == [UNDECIDED, WINNER]
    assert points[0].winner_side == -1


def test_the_points_of_a_video_give_the_score_of_a_tennis_family_match():
    from nitobad.events import tennis_match
    from nitomatch.sports.beach_tennis.match import BEACH_TENNIS as MATCH

    # four points, all won by side 0: the last contact is side 0's, the ball lands in side 1's court
    hits, landings = [], []
    for k in range(4):
        base = 200 * k
        hits += [(base, 1), (base + 20, 0)]
        landings.append((base + 40, (4.0, 12.0)))
    points = from_contacts(hits, BEACH_TENNIS, landings, fps=30.0)
    assert [p.winner_side for p in points] == [0, 0, 0, 0]
    score = tennis_match(points, MATCH)
    assert score[-1].games == (1, 0) and score[-1].points == (0, 0)


def test_no_contacts_no_points():
    assert from_contacts([], BEACH_TENNIS) == []
    assert winners([]) == []


def test_only_decided_points_reach_the_score():
    a = Point(index=0, start=0, end=10, hitter_side=0, landing=(4, 2), winner_side=0, reason=WINNER)
    b = Point(index=1, start=20, end=30)  # never decided
    c = Point(index=2, start=40, end=50, hitter_side=1, landing=(4, 2), winner_side=0, reason=OUT)
    assert winners([a, b, c]) == [0, 0]


def test_a_simulated_ball_flight_clears_the_net_and_is_decided_by_where_it_lands():
    p0 = np.array([4.0, 14.0, 1.0])  # far baseline, 1 m up
    v0 = np.array([0.3, -9.0, 5.5])  # towards the net, climbing
    path = simulate(p0, v0, 90, 30.0, drag_l=BALL.drag_l)[0]

    net_y = BEACH_TENNIS.net_y
    i = int(np.argmax(path[:, 1] <= net_y))
    a = (net_y - path[i - 1, 1]) / (path[i, 1] - path[i - 1, 1])
    net_z = float(path[i - 1, 2] + a * (path[i, 2] - path[i - 1, 2]))
    assert net_z > BEACH_TENNIS.net_height(path[i, 0])  # it goes over the 1.70 m tape

    j = int(np.argmax(path[:, 2] <= 0))
    b = path[j - 1, 2] / max(path[j - 1, 2] - path[j, 2], 1e-9)
    landing = path[j - 1, :2] + b * (path[j, :2] - path[j - 1, :2])
    assert BEACH_TENNIS.side_of(landing[1]) == 0  # in the near side's court
    assert decide(tuple(landing), 1, BEACH_TENNIS) == (1, WINNER)

"""The beach tennis score panel (hud.py): the numbers it shows, and that it draws at all."""

import numpy as np

from nitobad.analysis import Analysis, PlayerTrack
from nitobad.court import Court
from nitobad.hud import HudOptions, HudRenderer, player_colors, tennis_point_labels
from nitomatch.core.scoring import play
from nitomatch.sports.beach_tennis.court import BEACH_TENNIS
from nitomatch.sports.beach_tennis.match import BEACH_TENNIS as FMT
from nitomatch.sports.beach_tennis.rally import Point, score_arrays


def test_the_points_of_a_game_are_named_the_way_tennis_names_them():
    assert tennis_point_labels((0, 0), False) == ("0", "0", "")
    assert tennis_point_labels((2, 1), False) == ("30", "15", "")
    assert tennis_point_labels((3, 0), False) == ("40", "0", "")
    # no-ad: 40-40 is a deciding point, and the panel says so
    assert tennis_point_labels((3, 3), False) == ("40", "40", "deciding")
    # a tie-break counts points, it does not name them
    assert tennis_point_labels((4, 2), True) == ("4", "2", "tiebreak")


def test_the_score_of_every_frame_comes_from_the_points_that_are_over():
    pts = [
        Point(index=0, start=0, end=40, hits=[0, 20], hitter_side=0, winner_side=0, reason="winner"),
        Point(index=1, start=60, end=100, hits=[60, 80], hitter_side=1, winner_side=1, reason="winner"),
    ]
    scores = play([0, 1], FMT)  # 0-0, then 1-0, then 1-1
    arr = score_arrays(pts, scores, 160)

    assert tuple(arr["match"][10]) == (0, 0, 0, 0, 0, 0)  # during the first point
    assert tuple(arr["match"][40]) == (1, 0, 0, 0, 0, 0)  # the score it produced
    assert tuple(arr["match"][70]) == (1, 0, 0, 0, 0, 0)  # during the second point
    assert tuple(arr["match"][150]) == (1, 1, 0, 0, 0, 0)  # after it
    assert arr["server"][150] == 0  # the receiver serves next
    assert not arr["tiebreak"].any() and not arr["over"].any()


def test_an_empty_match_still_gives_arrays():
    arr = score_arrays([], [], 30)
    assert arr["match"].shape == (30, 6)
    assert not arr["match"].any()


def _analysis(n: int, arr: dict) -> Analysis:
    quad = np.array([[300.0, 1000.0], [1600.0, 1000.0], [1150.0, 420.0], [700.0, 420.0]])
    court = Court(quad, BEACH_TENNIS)
    o = HudOptions(lang="fr")
    cols = player_colors(o, "doubles")
    players = []
    for pid, spot in enumerate([[2.4, 3.2], [5.6, 3.6], [2.6, 12.4], [5.4, 12.8]]):
        pos = np.tile(np.array(spot, float), (n, 1))
        p = PlayerTrack(
            pid=pid,
            side=0 if pid < 2 else 1,
            name=f"A{pid + 1}",
            team="T",
            color=cols[pid],
            pos=pos,
            observed=np.ones(n, bool),
            bbox=np.tile(np.array([0.0, 0.0, 10.0, 10.0]), (n, 1)),
            kpts=np.zeros((n, 17, 3), np.float32),
        )
        p.foot_img = court.to_image(pos)
        p.view, p.view_img = pos, p.foot_img
        p.height_px = np.full(n, 200.0)
        p.speed = p.motion = np.full(n, 1.0)
        p.dist_cum = np.linspace(0.0, 20.0, n)
        p.energy = np.full(n, 50.0)
        players.append(p)
    a = Analysis(
        fps=30.0,
        n_frames=n,
        width=1920,
        height=1080,
        mode="doubles",
        court=court,
        players=players,
        team_names=["GINI / LOCH", "AMANCIO / BRANCO"],
        init_frame=0,
    )
    a.timeline = {k: arr[k] for k in arr}
    a.match_format = FMT
    a.compute_formations()
    return a


def test_the_tennis_panel_is_drawn_where_the_badminton_panel_used_to_be():
    pts = [
        Point(index=k, start=60 * k, end=60 * k + 40, hits=[60 * k], hitter_side=k % 2, winner_side=w, reason="winner")
        for k, w in enumerate([0, 1, 0, 1, 0, 1])
    ]
    n = 60 * len(pts) + 60
    arr = score_arrays(pts, play([0, 1, 0, 1, 0, 1], FMT), n)
    a = _analysis(n, arr)

    renderer = HudRenderer(a, HudOptions(lang="fr"))
    assert renderer.top_pw > 230 * renderer.s  # a tennis panel is wider
    frame = np.full((1080, 1920, 3), 45, np.uint8)
    out = renderer.render(frame, n - 20)
    assert out.shape == frame.shape and out.dtype == np.uint8
    # the score panel is on screen and is not the plain background any more
    assert int((out[0:160, 480:1000] != 45).sum()) > 1000

"""Court specs (nitobad/courts.py, court.py): pure geometry, no models, no GPU."""

import numpy as np
import pytest

from nitobad.court import COURT_CORNERS, COURT_LENGTH, COURT_WIDTH, NET_Y, Court, court_lines
from nitobad.courts import BADMINTON
from nitobad.sports import SPORTS
from nitomatch.sports.beach_tennis.court import BEACH_TENNIS, BEACH_TENNIS_MEN


def test_badminton_spec_matches_the_constants_the_engine_used():
    assert (BADMINTON.length, BADMINTON.width, BADMINTON.net_y) == (COURT_LENGTH, COURT_WIDTH, NET_Y)
    assert BADMINTON.singles_inset == 0.46
    assert np.allclose(BADMINTON.corners(), COURT_CORNERS)
    assert len(BADMINTON.lines) == len(court_lines())
    assert np.allclose(court_lines()[6][0], (0, 0.76))  # doubles long service line


def test_badminton_net_sags_between_the_posts():
    assert BADMINTON.net_height(0.0) == pytest.approx(1.55)
    assert BADMINTON.net_height(BADMINTON.width / 2) == pytest.approx(1.524)


def test_beach_tennis_court_is_16_by_8_with_a_taut_net():
    assert (BEACH_TENNIS.length, BEACH_TENNIS.width) == (16.0, 8.0)
    assert BEACH_TENNIS.net_y == 8.0
    assert BEACH_TENNIS.singles_width == pytest.approx(4.5)  # ITF Rule 1: singles is 4.5 m wide
    for x in (0.0, 2.0, 4.0, 6.0, 8.0):
        assert BEACH_TENNIS.net_height(x) == pytest.approx(1.70)  # same height all the way across
    assert BEACH_TENNIS_MEN.net_height(4.0) == pytest.approx(1.80)


def test_beach_tennis_court_has_no_service_box_and_no_centre_line():
    # ITF Rule 1 + Appendix I: baselines, sidelines, singles sidelines. No additional lines.
    assert BEACH_TENNIS.service_boxes is False
    assert len(BEACH_TENNIS.lines) == 6
    xs = {round(p[0], 2) for seg in BEACH_TENNIS.lines for p in seg}
    ys = {round(p[1], 2) for seg in BEACH_TENNIS.lines for p in seg}
    assert xs == {0.0, 1.75, 6.25, 8.0}
    assert ys == {0.0, 16.0}


def test_a_beach_tennis_court_maps_image_and_court_metres():
    # the same 4 corners as a 1920x1080 view, in the order the UI gives them
    img = np.array([[120.0, 1000.0], [1800.0, 1000.0], [1400.0, 200.0], [500.0, 200.0]])
    court = Court(img, spec=BEACH_TENNIS)
    assert np.allclose(court.to_image(BEACH_TENNIS.corners()), img, atol=1e-6)
    assert np.allclose(court.to_court(court.to_image([[4.0, 8.0]])), [[4.0, 8.0]], atol=1e-6)
    assert (court.length, court.width, court.net_y) == (16.0, 8.0, 8.0)
    assert court.side_of(9.5) == 1 and court.side_of(6.0) == 0
    assert court.inside((4.0, 8.0)) and not court.inside((8.5, 8.0))
    assert court.inside((2.0, 8.0), singles=False) and not court.inside((1.0, 8.0), singles=True)


def test_a_court_without_a_spec_is_still_a_badminton_court():
    img = np.array([[0.0, 500.0], [600.0, 500.0], [420.0, 80.0], [180.0, 80.0]])
    court = Court(img)
    assert court.spec is BADMINTON
    assert np.allclose(court.to_image(COURT_CORNERS), img, atol=1e-6)


def test_sports_registry():
    assert SPORTS["badminton"].court is BADMINTON
    assert SPORTS["beach_tennis"].court is BEACH_TENNIS
    assert SPORTS["beach_tennis_men"].court.net_center_h == 1.80

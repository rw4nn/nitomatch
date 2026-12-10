"""The beach tennis courts (nitomatch/sports/beach_tennis/court.py): 16 x 8 m, a taut net.

ITF Rules of Beach Tennis 2026, Rule 1 and Appendix I: four boundary lines and the singles
sidelines, and no other line in the court (no service line, no centre line).
"""

import numpy as np
import pytest

from nitobad.court import Court
from nitomatch.core.sport import SPORTS
from nitomatch.sports.beach_tennis.court import BEACH_TENNIS, BEACH_TENNIS_MEN
from nitomatch.sports.beach_tennis.sport import SPORT, SPORT_MEN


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


def test_the_registry_holds_both_beach_tennis_courts():
    assert SPORT is SPORTS["beach_tennis"] and SPORT.court is BEACH_TENNIS
    assert SPORT_MEN is SPORTS["beach_tennis_men"] and SPORT_MEN.court is BEACH_TENNIS_MEN
    assert SPORTS["beach_tennis_men"].court.net_center_h == 1.80  # men and U18 boys

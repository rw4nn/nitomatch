"""The badminton court spec (nitobad/courts.py, court.py): pure geometry, no models, no GPU.

The spec type itself is shared by every sport (`nitomatch.core.court`); what this file checks
is the badminton court the engine is built on. The beach tennis courts have their own file,
`test_beach_tennis_court.py`.
"""

import numpy as np
import pytest

from nitobad.court import COURT_CORNERS, COURT_LENGTH, COURT_WIDTH, NET_Y, Court, court_lines
from nitobad.courts import BADMINTON
from nitobad.sports import SPORTS


def test_badminton_spec_matches_the_constants_the_engine_used():
    assert (BADMINTON.length, BADMINTON.width, BADMINTON.net_y) == (COURT_LENGTH, COURT_WIDTH, NET_Y)
    assert BADMINTON.singles_inset == 0.46
    assert np.allclose(BADMINTON.corners(), COURT_CORNERS)
    assert len(BADMINTON.lines) == len(court_lines())
    assert np.allclose(court_lines()[6][0], (0, 0.76))  # doubles long service line


def test_badminton_net_sags_between_the_posts():
    assert BADMINTON.net_height(0.0) == pytest.approx(1.55)
    assert BADMINTON.net_height(BADMINTON.width / 2) == pytest.approx(1.524)


def test_a_court_without_a_spec_is_still_a_badminton_court():
    img = np.array([[0.0, 500.0], [600.0, 500.0], [420.0, 80.0], [180.0, 80.0]])
    court = Court(img)
    assert court.spec is BADMINTON
    assert np.allclose(court.to_image(COURT_CORNERS), img, atol=1e-6)


def test_the_badminton_profile_holds_the_badminton_court():
    assert SPORTS["badminton"].court is BADMINTON

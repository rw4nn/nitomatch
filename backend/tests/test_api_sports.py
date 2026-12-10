"""The app routes to a sport (api.py): a job carries the sport it was started with."""

import pytest

from nitobad.api import _job_spec, _job_sport, list_sports


def test_a_job_without_settings_is_a_badminton_job():
    assert _job_sport({}).id == "badminton"
    assert _job_spec({}).length == 13.4


def test_a_job_analysed_as_beach_tennis_gets_its_court():
    job = {"settings": {"sport": "beach_tennis"}}
    assert _job_sport(job).id == "beach_tennis"
    spec = _job_spec(job)
    assert (spec.length, spec.width) == (16.0, 8.0)
    assert spec.net_center_h == 1.70 and spec.service_boxes is False


def test_the_sport_list_endpoint_describes_every_profile():
    ids = [s["id"] for s in list_sports()]
    assert "badminton" in ids and "beach_tennis" in ids
    beach = next(s for s in list_sports() if s["id"] == "beach_tennis")
    assert beach["object"] == "ball" and beach["scoring"] == "tennis"
    assert beach["flight"]["drag_l"] == pytest.approx(49.0)

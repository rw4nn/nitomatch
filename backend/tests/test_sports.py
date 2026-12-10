"""Sport profiles (nitobad/sports.py): which court, which object, which score."""

import pytest

from nitobad import sports
from nitobad.courts import BADMINTON as BADMINTON_COURT
from nitobad.pipeline import JobSettings
from nitomatch.sports.beach_tennis.court import BEACH_TENNIS as BEACH_TENNIS_COURT
from nitomatch.sports.beach_tennis.match import BEACH_TENNIS as BEACH_TENNIS_MATCH


def test_the_registry_lists_badminton_and_beach_tennis():
    assert set(sports.SPORTS) == {"badminton", "beach_tennis", "beach_tennis_men"}
    assert sports.SPORTS["badminton"].scoring == "rally21"
    assert sports.SPORTS["beach_tennis"].scoring == "tennis"
    assert sports.SPORTS["beach_tennis"].object == "ball"
    assert sports.SPORTS["beach_tennis"].match is BEACH_TENNIS_MATCH


def test_an_unknown_sport_is_refused_and_an_empty_one_is_badminton():
    assert sports.sport(None) is sports.DEFAULT is sports.BADMINTON
    assert sports.sport("") is sports.BADMINTON
    with pytest.raises(ValueError):
        sports.sport("padel")
    assert not sports.knows("padel") and sports.knows("beach_tennis")


def test_a_sport_describes_itself_for_the_app():
    j = sports.sport("beach_tennis").to_json()
    assert j["id"] == "beach_tennis"
    assert j["court"]["length"] == 16.0 and j["court"]["width"] == 8.0
    assert j["court"]["singles_width"] == 4.5
    assert j["court"]["net_height"] == {"post": 1.70, "centre": 1.70}
    assert j["court"]["service_boxes"] is False
    assert j["formats"] == ["singles", "doubles"]


def test_a_job_without_a_sport_is_a_badminton_job():
    job = JobSettings(corners=[[0, 0], [1, 0], [1, 1], [0, 1]])
    assert job.profile is sports.BADMINTON
    assert job.profile.court is BADMINTON_COURT


def test_a_job_can_name_beach_tennis():
    job = JobSettings(corners=[[0, 0], [1, 0], [1, 1], [0, 1]], sport="beach_tennis", mode="doubles")
    assert job.profile.court is BEACH_TENNIS_COURT
    assert job.profile.players_per_side("doubles") == 2
    assert job.names() == ["A1", "A2", "B1", "B2"]


def test_job_settings_round_trip_through_a_dict():
    job = JobSettings.from_dict({"corners": [[0, 0], [1, 0], [1, 1], [0, 1]], "sport": "beach_tennis"})
    assert job.sport == "beach_tennis"


def test_the_api_lists_the_sports():
    from fastapi.testclient import TestClient

    from nitobad.api import app

    with TestClient(app) as client:
        r = client.get("/api/sports")
    assert r.status_code == 200
    ids = [s["id"] for s in r.json()]
    assert "badminton" in ids and "beach_tennis" in ids

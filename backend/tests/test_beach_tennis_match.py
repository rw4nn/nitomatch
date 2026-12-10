"""Tennis scoring (nitomatch/core/scoring.py): the beach tennis score state machine.

The state machine is shared by every sport played like tennis; its defaults are the beach
tennis format, and `match_format` is what a profile picks (nitomatch/sports/beach_tennis/
match.py for the two beach tennis formats).

Rules of Beach Tennis 2026: no-ad games (Rule 8a), tie-break sets to 6 games (Rule 7),
a 10-point match tie-break in place of the deciding set, service alternating every game
(Rule 15) and every two points in a tie-break (Rule 8b).
"""

import pytest

from nitomatch.core.scoring import (
    DECIDING,
    MatchFormat,
    Score,
    final_score,
    play,
)
from nitomatch.sports.beach_tennis.match import BEACH_TENNIS, TENNIS


def games(n: int, winner: int, fmt: MatchFormat = BEACH_TENNIS) -> list[int]:
    """`n` games for one side, won to 0: with no-ad a game is four points."""
    return [winner] * (4 * n)


def at_six_all(fmt: MatchFormat = BEACH_TENNIS) -> Score:
    """One set, 6-6: six games each, alternating (a set won by one side would end it)."""
    return play([w for _ in range(6) for w in [0] * 4 + [1] * 4], fmt)[-1]


def test_a_no_ad_game_is_four_points():
    steps = play([0, 0, 0, 0])
    assert [s.game_points() for s in steps[:4]] == ["0-0", "15-0", "30-0", "40-0"]
    assert steps[4].games == (1, 0) and steps[4].points == (0, 0)
    assert steps[4].server == 1  # Rule 15: the receiver serves next


def test_forty_all_is_a_deciding_point():
    steps = play([0, 1, 0, 1, 0, 1])
    assert steps[-1].points == (3, 3)
    assert steps[-1].game_points() == DECIDING
    after = steps[-1].point(1)
    assert after.games == (0, 1) and after.points == (0, 0)


def test_a_set_is_won_at_six_games_with_two_games_of_margin():
    end = play(games(6, 0))[-1]
    assert end.sets == (1, 0) and end.last_set == (6, 0)
    assert end.games == (0, 0) and end.points == (0, 0)  # the next set starts level
    assert not end.over and not end.tiebreak


def test_five_four_does_not_end_the_set():
    end = play(games(5, 0) + games(4, 1))[-1]
    assert end.sets == (0, 0) and end.games == (5, 4) and end.last_set is None


def test_six_games_all_plays_a_tie_break_game():
    end = at_six_all()
    assert end.games == (6, 6) and end.tiebreak is True and end.tb_first_server == end.server


def test_the_tie_break_is_seven_points_with_two_clear():
    start = at_six_all()
    won = play([0] * 7, start=start)[-1]
    assert won.sets == (1, 0) and won.last_set == (7, 6) and not won.tiebreak
    # 7-6 is not enough with six points against: the tie-break goes on to 8-6
    long = play([0] * 6 + [1] * 6 + [0, 0], start=start)[-1]
    assert long.sets == (1, 0) and long.last_set == (7, 6)


def test_the_service_changes_one_point_then_every_two_in_a_tie_break():
    start = at_six_all()
    a = start.server
    b = 1 - a
    # server of the point about to be played, after 0, 1, 2 ... points of the tie-break
    # (six points only: the seventh wins the tie-break 7-0 and starts the next set)
    assert [s.server for s in play([0] * 6, start=start)] == [a, b, b, a, a, b, b]


def test_a_match_is_the_best_of_three_sets():
    end = play(games(6, 0) + games(6, 0))
    assert end[-1].over is True and end[-1].sets == (2, 0)
    with pytest.raises(ValueError):
        end[-1].point(0)


def test_at_one_set_all_a_ten_point_match_tie_break_replaces_the_set():
    start = play(games(6, 0) + games(6, 1))[-1]
    assert start.sets == (1, 1) and start.match_tiebreak is True
    assert start.games == (0, 0) and start.last_set == (0, 6)
    won = play([0] * 10, start=start)[-1]
    assert won.over is True and won.sets == (2, 1)


def test_a_format_without_a_final_tie_break_plays_the_last_set():
    end = play(games(6, 0) + games(6, 1), TENNIS)[-1]
    assert end.match_tiebreak is False and end.games == (0, 0) and end.sets == (1, 1)


def test_the_format_is_validated():
    with pytest.raises(ValueError):
        MatchFormat(best_of=4)
    with pytest.raises(ValueError):
        MatchFormat(tiebreak_points=0)


def test_a_winner_must_be_a_side():
    with pytest.raises(ValueError):
        Score().point(2)


def test_label_and_final_score():
    end = final_score(games(6, 0) + games(6, 0))
    assert end.over and end.sets == (2, 0)
    label = end.label()
    assert label["sets"] == [2, 0] and label["last_set"] == [6, 0] and label["over"] is True


def test_the_match_of_a_video_comes_from_the_rallies_that_decided_a_winner():
    from nitobad.events import Rally, tennis_match

    def rally(winner):
        r = Rally(index=0, start=0, end=10)
        r.winner_side = winner
        return r

    # 1 wins the first point, then 0 wins four in a row: one no-ad game to side 0
    rallies = [rally(1), rally(0), rally(0), rally(0), rally(0)]
    scores = tennis_match(rallies, BEACH_TENNIS)
    assert len(scores) == len(rallies) + 1
    assert scores[-1].games == (1, 0)
    # a rally nobody won moves no score
    skipped = tennis_match([rally(0), rally(-1), rally(0)], BEACH_TENNIS)
    assert [s.points for s in skipped] == [(0, 0), (1, 0), (2, 0)]
    assert tennis_match([], BEACH_TENNIS)[-1].label()["games"] == [0, 0]

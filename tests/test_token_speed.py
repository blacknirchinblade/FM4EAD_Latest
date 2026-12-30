"""Checks for the measured tokens per second."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import io

import pytest
from rich.console import Console

from energy_anomaly_detection.utils import token_speed
from energy_anomaly_detection.utils.run_screen import RunScreen, read_state


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(token_speed.time, "monotonic", lambda: now[0])
    return now


def test_answers_at_the_same_time_add_up_before_they_end(clock):
    speed = token_speed.TokenSpeed()
    assert speed.read() == (None, 0)
    with speed.answer(True) as first, speed.answer(True) as second:
        clock[0] += 20
        first.pieces, second.pieces = 1000, 600
        assert speed.read() == (None, 2)  # A part may hold several tokens, so a number could be wrong
        with speed.answer(True) as third:
            third.pieces = third.tokens = 400  # Takes no time here, so it adds no speed
        assert speed.read() == (pytest.approx(80), 2)


def test_only_the_last_minute_counts(clock):
    speed = token_speed.TokenSpeed()
    with speed.answer(True) as answer:
        clock[0] += 100
        answer.pieces, answer.tokens = 500, 1000  # Two tokens in each part
    assert speed.read() == (pytest.approx(10), 0)
    clock[0] += 30
    assert speed.read()[0] == pytest.approx(5)
    with speed.answer(True) as answer:
        clock[0] += 30
        answer.pieces = 300  # Not finished, so its tokens follow from the answer before
        assert speed.read() == (pytest.approx(10), 1)
    clock[0] += 100
    assert speed.read() == (None, 0)


def test_answers_in_one_piece_do_not_lower_the_speed_while_they_are_written(clock):
    speed = token_speed.TokenSpeed()
    for _ in range(3):
        with speed.answer(False) as answer:
            clock[0] += 10
            answer.tokens = 500
    with speed.answer(False):
        clock[0] += 9
        assert speed.read() == (pytest.approx(50), 1)


def test_a_failed_answer_is_forgotten(clock):
    speed = token_speed.TokenSpeed()
    with pytest.raises(OSError), speed.answer(True) as answer:
        clock[0] += 10
        answer.pieces = 100
        raise OSError
    assert speed.read() == (None, 0)


def test_the_screen_and_the_dashboard_get_the_speed_during_a_long_answer(tmp_path):
    speed = token_speed.TokenSpeed()
    with RunScreen(Console(file=io.StringIO()), tmp_path, speed) as screen, speed.answer(True) as answer:
        speed._per_piece = 1.0
        answer.pieces, speed._began, answer.started = 1000, speed._began - 10, answer.started - 10
        screen._measured = screen._saved = -10
        screen._measure()
        state = read_state(tmp_path)
        assert 90 < state["tokens_per_second"] <= 100 and state["at_once"] == 1

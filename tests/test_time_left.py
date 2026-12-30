"""Checks for the estimated finish time."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

from datetime import datetime

import pytest

from energy_anomaly_detection.utils import time_left


@pytest.mark.parametrize("setting, expected", [("off", 0), ("all", 40), ("10%", 4), ("1%", 1), ("7", 7), ("99", 40)])
def test_normal_sample_size(setting, expected):
    assert time_left.normal_sample_size(40, setting) == expected


def test_anomalous_windows_follow_window_stride_and_limit():
    labels = [0, 0, 1, 0, 0, 0, 0, 1]
    assert time_left.anomalous_windows(labels, 2, 2).tolist() == [False, True, False, True]
    assert time_left.anomalous_windows(labels, 4, 2).tolist() == [True, True, True]
    assert time_left.anomalous_windows(labels, 2, 2, max_windows=1).tolist() == [False]
    assert time_left.anomalous_windows(labels, 3, 3).tolist() == [True, False, True]  # The last has 2 hours
    assert time_left.anomalous_windows(labels, 9, 9).tolist() == [True]
    assert time_left.anomalous_windows(labels, 9, 2).tolist() == []


@pytest.mark.parametrize("seconds, expected", [
    (20, "under 1 min"), (240, "4 min"), (3600 * 3 + 600, "3 h 10 min"), (86400 * 2 + 3600 * 5, "2 d 5 h"),
    (3599, "1 h 0 min"),
])
def test_durations_are_readable(seconds, expected):
    assert time_left.format_duration(seconds) == expected


def test_finish_time_is_shown():
    now = datetime(2026, 12, 25, 11, 0)
    assert time_left.format_time_left(3 * 3600, now) == "3 h 0 min left, ends Fri 25 Dec 14:00"


def test_estimate_counts_calls_not_buildings(monkeypatch):
    clock = iter([0.0, 100.0])
    monkeypatch.setattr(time_left.time, "monotonic", lambda: next(clock))
    estimate = time_left.TimeLeft(planned_calls=100)
    assert estimate.text(1) == "estimating"
    estimate.finished = 8
    assert estimate.text(2).startswith("15 min left")  # 10 calls took 100 s; 90 remain

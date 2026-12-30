"""Estimate how long an experiment still needs."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import time
from datetime import datetime, timedelta
from typing import Sequence

import numpy as np


def normal_sample_size(normal: int, setting: str) -> int:
    """Return how many of ``normal`` windows a --normal-windows setting tests."""
    if setting == "off" or not normal:
        return 0
    if setting == "all":
        return normal
    if setting.endswith("%"):
        return max(1, round(normal * float(setting[:-1]) / 100))
    return min(int(setting), normal)


def anomalous_windows(labels: Sequence[int], window: int, stride: int, max_windows: int | None = None) -> np.ndarray:
    """Return, for each window of one building, whether it contains an anomaly.

    Cuts windows like the runner: without overlap, leftover hours form a shorter last window.
    """
    total = np.concatenate([[0], np.cumsum(np.asarray(labels) > 0)])
    hours = len(total) - 1
    starts = np.arange(0, hours if stride == window else hours - window + 1, stride)[:max_windows]
    return total[np.minimum(starts + window, hours)] > total[starts]


def format_duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 1:
        return "under 1 min"
    days, minutes = divmod(minutes, 24 * 60)
    hours, minutes = divmod(minutes, 60)
    if days:
        return f"{days} d {hours} h"
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def format_time_left(seconds: float, now: datetime | None = None) -> str:
    """Return the time left and the finish time, such as ``3 h 10 min left, ends Sat 26 Dec 14:30``."""
    if seconds < 60:
        return "under 1 min left"
    finish = (now or datetime.now()) + timedelta(seconds=seconds)
    return f"{format_duration(seconds)} left, ends {finish:%a %d %b %H:%M}"


class TimeLeft:
    """Estimate from the model calls answered since this object was created.

    Counting calls instead of buildings matters because buildings with more
    anomalies need far more calls, and skipped windows take no time.
    """

    def __init__(self, planned_calls: int):
        self.planned = planned_calls
        self.finished = 0
        self.started = time.monotonic()

    def text(self, calls_in_building: float = 0) -> str:
        done = self.finished + calls_in_building
        if done < 3:  # The first answers include loading the model
            return "estimating"
        elapsed = time.monotonic() - self.started
        return format_time_left(elapsed / done * max(0, self.planned - done))

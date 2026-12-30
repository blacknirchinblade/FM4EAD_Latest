"""Measure how many tokens a model writes per second over all answers that it works on at the same time."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Iterator

PERIOD = 60  # Seconds; long enough for a calm number and short enough to show a change


class _Answer:
    def __init__(self, streams: bool):
        self.started, self.ended = time.monotonic(), None
        self.streams = streams
        self.pieces = 0  # Parts that arrived so far; one part may hold several tokens
        self.tokens: int | None = None  # The exact number, known at the end


class TokenSpeed:
    """The tokens of an answer count evenly over the time that the answer took."""

    def __init__(self) -> None:
        self._active: list[_Answer] = []
        self._finished: deque[_Answer] = deque(maxlen=1000)
        self._per_piece: float | None = None  # Known after the first answer
        self._began: float | None = None
        self._lock = threading.Lock()

    @contextmanager
    def answer(self, streams: bool) -> Iterator[_Answer]:
        """Measure one answer. One that fails has no number of tokens and is forgotten."""
        answer = _Answer(streams)
        with self._lock:
            self._active.append(answer)
            self._began = self._began or answer.started
        try:
            yield answer
        finally:
            with self._lock:
                self._active.remove(answer)
                answer.ended = time.monotonic()
                if answer.tokens:
                    self._finished.append(answer)
                    if answer.pieces:
                        self._per_piece = answer.tokens / answer.pieces

    def read(self) -> tuple[float | None, int]:
        """Return the tokens per second of the last minute, or None while unknown, and the answers written now."""
        now = time.monotonic()
        with self._lock:
            unknown = self._per_piece is None and any(answer.streams for answer in self._active)
            if self._began is None or now - self._began < 5 or unknown:
                return None, len(self._active)
            start = max(self._began, now - PERIOD)
            recent = [answer for answer in self._finished if answer.ended > start]
            rates = [(answer.tokens / max(answer.ended - answer.started, 0.001), answer.ended - max(answer.started, start)) for answer in recent]
            # An answer that arrives in one piece at its end is probably as fast as the ones before it
            usual = sum(rate for rate, _ in rates) / len(rates) if rates else None
            for answer in self._active:
                age = max(now - answer.started, 0.001)
                rate = answer.pieces * self._per_piece / age if answer.streams else usual
                if rate is not None:
                    rates.append((rate, now - max(answer.started, start)))
            tokens = sum(rate * seconds for rate, seconds in rates)
            return (tokens / (now - start) if tokens else None), len(self._active)

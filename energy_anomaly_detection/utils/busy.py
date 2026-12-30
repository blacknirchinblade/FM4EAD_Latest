"""Moving dots for everything that takes time, so that the terminal never looks frozen, and the bar of all screens."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import time
from contextlib import contextmanager
from functools import lru_cache
from typing import Iterator

import rich.console
from rich.color import Color, blend_rgb
from rich.live import Live
from rich.measure import Measurement
from rich.segment import Segment
from rich.style import Style
from rich.table import Table
from rich.text import Text

from energy_anomaly_detection import palette

DOTS = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"  # Dots that turn around
PARTS = " ▏▎▍▌▋▊▉"  # Eighths of a block, so that a bar grows smoothly
EMPTY = "⣿"  # Small dots for what is still to do
BAR_WIDTH = 24


def dots(now: float) -> str:
    """Return the dots that are seen at this moment."""
    return DOTS[int(now * 10) % len(DOTS)]


@lru_cache(maxsize=2048)
def _blend(start: str, end: str, share: float) -> Style:
    first, last = Color.parse(start).get_truecolor(), Color.parse(end).get_truecolor()
    return Style(color=Color.from_triplet(blend_rgb(first, last, share)))


class Bar:
    """A thick bar that shows how much is done, as wide as its place. Its colour changes along the bar.

    With ``finishes`` it goes towards the colour of finished work, and has only that colour when all is done.
    """

    def __init__(self, done: float, total: float, finishes: bool = False):
        self.share = min(1.0, max(0.0, done / total)) if total else 0.0
        self.colours = (palette.ACCENT, palette.GOOD) if finishes else (palette.ACCENT_DARK, palette.ACCENT_LIGHT)
        if finishes and self.share == 1:
            self.colours = (palette.GOOD, palette.GOOD)

    def __rich_console__(self, console: rich.console.Console, options: rich.console.ConsoleOptions) -> rich.console.RenderResult:
        width = options.max_width
        full, part = divmod(int(self.share * width * 8), 8)
        filled = "#" * full if options.ascii_only else "█" * full + (PARTS[part] if part else "")
        for place, block in enumerate(filled):
            yield Segment(block, _blend(*self.colours, round(place / max(1, width - 1), 3)))
        yield Segment(("-" if options.ascii_only else EMPTY) * (width - len(filled)), console.get_style("dim"))

    def __rich_measure__(self, console: rich.console.Console, options: rich.console.ConsoleOptions) -> Measurement:
        return Measurement(4, options.max_width)


def _seconds(seconds: float) -> str:
    return f"{int(seconds)} s" if seconds < 60 else f"{int(seconds) // 60} min {int(seconds) % 60} s"


class Busy:
    """What is done now, for how long, and how much of it when that is known."""

    def __init__(self, text: str):
        self.text = text
        self.share: float | None = None
        self._started = time.monotonic()

    def update(self, text: str) -> None:
        self.text = text

    def progress(self, done: float, total: float) -> None:
        self.share = min(1.0, done / total) if total else None

    def __rich__(self) -> Table:
        now = time.monotonic()
        line = Table.grid(padding=(0, 1))
        line.add_column(no_wrap=True)
        if self.share is not None:
            line.add_column(width=BAR_WIDTH)
        line.add_column(overflow="fold")
        text = Text(self.text)
        if now - self._started >= 2:
            text.append(f"  {_seconds(now - self._started)}", "dim")
        bar = [] if self.share is None else [Bar(self.share, 1)]
        line.add_row(Text(dots(now), "cyan"), *bar, text)
        return line


@contextmanager
def working(text: str, console: rich.console.Console | None = None) -> Iterator[Busy]:
    """Show moving dots until the block ends. Without a terminal, such as in a log file, nothing is drawn."""
    busy = Busy(text)
    with Live(busy, console=console or palette.Console(), refresh_per_second=10, transient=True):
        yield busy

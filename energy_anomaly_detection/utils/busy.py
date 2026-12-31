"""Moving dots for everything that takes time, so that the terminal never looks frozen."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import time
from contextlib import contextmanager
from typing import Iterator

import rich.console
from rich.console import Group, RenderableType
from rich.live import Live
from rich.padding import Padding
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from energy_anomaly_detection import palette

DOTS = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"  # Dots that turn around
BAR_WIDTH = 24


def dots(now: float) -> str:
    """Return the dots that are seen at this moment."""
    return DOTS[int(now * 10) % len(DOTS)]


def _seconds(seconds: float) -> str:
    return f"{int(seconds)} s" if seconds < 60 else f"{int(seconds) // 60} min {int(seconds) % 60} s"


class Busy:
    """What is done now, for how long, and how much of it when that is known."""

    def __init__(self, text: str):
        self.text = text
        self.share: float | None = None
        self.marks: list[str] = []  # A colour for each part, such as a CPU core
        self._started = time.monotonic()

    def update(self, text: str) -> None:
        self.text = text

    def progress(self, done: float, total: float) -> None:
        self.share = min(1.0, done / total) if total else None

    def show_parts(self, colours: list[str]) -> None:
        self.marks = colours

    def __rich__(self) -> RenderableType:
        now = time.monotonic()
        line = Table.grid(padding=(0, 1))
        line.add_column(no_wrap=True)
        if self.share is not None:
            line.add_column(width=BAR_WIDTH)
        line.add_column(overflow="fold")
        text = Text(self.text)
        if now - self._started >= 2:
            text.append(f"  {_seconds(now - self._started)}", "dim")
        bar = [] if self.share is None else [ProgressBar(total=1, completed=self.share, complete_style="cyan", finished_style="cyan")]
        line.add_row(Text(dots(now), "cyan"), *bar, text)
        if not self.marks:
            return line
        return Group(line, Text.assemble("  ", *(("■ ", colour) for colour in self.marks)))


@contextmanager
def working(text: str, console: rich.console.Console | None = None) -> Iterator[Busy]:
    """Show moving dots until the block ends. Without a terminal, such as in a log file, nothing is drawn."""
    busy = Busy(text)
    console = console or palette.Console()
    shown = Padding(busy, (0, 0, 0, getattr(console, "indent", 0)))  # Below the messages of the menu
    with Live(shown, console=console, refresh_per_second=10, transient=True):
        yield busy

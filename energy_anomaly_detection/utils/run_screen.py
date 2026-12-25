"""Live view of a running experiment, drawn by the runner and by the dashboard."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import os
import time
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

STATE_FILE = ".live.json"


def read_state(folder: Path) -> dict[str, Any]:
    """Return what a running experiment last reported, or nothing."""
    try:
        state = json.loads((folder / STATE_FILE).read_text())
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def _bar(name: str, done: int, total: int, unit: str) -> tuple:
    done = min(done, total)
    return (Text(name, "dim"), ProgressBar(total=max(total, 1), completed=done, complete_style="cyan", finished_style="green"),
            Text(f"{done:,}/{total:,} {unit}", no_wrap=True))


def run_panel(state: dict[str, Any], title: str | None = None) -> Panel:
    """Draw one experiment. Only the building in progress and the latest finished one are shown."""
    bars = Table.grid(padding=(0, 2), expand=True)
    bars.add_column(no_wrap=True, min_width=9)
    bars.add_column(ratio=1)
    bars.add_column(justify="right", no_wrap=True)
    bars.add_row(*_bar("Buildings", state.get("done", 0), state.get("total") or 0, "done"))
    if state.get("building") is not None:
        bars.add_row(*_bar("Windows", state.get("window_index", 0), state.get("windows", 0), "seen"))

    facts = Table.grid(padding=(0, 2))
    facts.add_column(style="dim", no_wrap=True, min_width=9)
    facts.add_column(overflow="fold")
    if state.get("building") is not None:
        facts.add_row("Now", f"building {state['building']}")
    latest = state.get("latest")
    if latest:
        text = Text(f"building {latest['building']}: ")
        if latest.get("f1") is None:
            text.append("no anomalies to test", "dim")
        else:
            text.append(f"F1 {latest['f1']:.3f}", "bold")
            text.append(f"  precision {latest['precision']:.3f}  recall {latest['recall']:.3f}")
        facts.add_row("Latest", text)
    if state.get("mean_f1") is not None:
        facts.add_row("Average", Text(f"F1 {state['mean_f1']:.3f} so far", "bold green"))
    answers, failed = state.get("answers", 0), state.get("failed", 0)
    if answers:
        facts.add_row("Answers", Text(f"{answers:,}, {failed:,} failed", "red" if failed else ""))
    facts.add_row("Time left", Text(state.get("time_left") or "estimating", "yellow"))

    heading = title or f"{state.get('model', '?')}, {state.get('window_size', '?')}h, thinking {state.get('thinking', '?')}"
    return Panel(Group(bars, facts), title=Text(heading, "bold"), title_align="left", border_style="cyan",
                 subtitle=Text(state["position"], "dim") if state.get("position") else None, subtitle_align="right",
                 box=box.ROUNDED, padding=(0, 1))


class RunScreen:
    """Show one experiment on the whole terminal and report its state for the dashboard.

    The view fills the terminal and is redrawn when it is resized. Without a terminal,
    such as in a log file, nothing is drawn.
    """

    def __init__(self, console: Console, folder: Path, **state: Any):
        self.console = console
        self.folder = folder
        self.state = {"position": os.environ.get("RUN_POSITION", ""), **state}
        self._saved = 0.0
        self._live = Live(get_renderable=self._draw, console=console, screen=True, refresh_per_second=2) \
            if console.is_terminal else None

    def _draw(self) -> Group:
        leave = "Ctrl+B then D leaves it running. " if os.environ.get("TMUX") else ""
        return Group(
            run_panel(self.state),
            Text(f" {leave}Ctrl+C stops; finished buildings are saved.", "dim"),
            Text(f" {self.folder}", "dim", overflow="fold"),
        )

    def update(self, **changes: Any) -> None:
        self.state.update(changes)
        # Windows can pass quickly, so save at most once per second, but never miss a finished building
        if "latest" in changes or time.monotonic() - self._saved >= 1:
            self._saved = time.monotonic()
            try:
                temporary = self.folder / f"{STATE_FILE}.tmp"
                temporary.write_text(json.dumps(self.state))
                temporary.replace(self.folder / STATE_FILE)
            except OSError:
                pass  # Only the display depends on this file

    def stop(self) -> None:
        if self._live:
            self._live.stop()

    def __enter__(self) -> "RunScreen":
        self.update()
        if self._live:
            self._live.start()
        return self

    def __exit__(self, *details: Any) -> None:
        self.stop()
        (self.folder / STATE_FILE).unlink(missing_ok=True)

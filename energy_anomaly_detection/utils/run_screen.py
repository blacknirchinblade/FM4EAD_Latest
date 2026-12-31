"""Live view of a running experiment, drawn by the runner and by the dashboard."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import os
import select
import sys
import termios
import threading
import time
import tty
from collections import deque
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from energy_anomaly_detection.utils import tmux
from energy_anomaly_detection.utils.busy import dots
from energy_anomaly_detection.utils.computer_usage import ComputerMonitor, count_lines
from energy_anomaly_detection.utils.time_left import format_duration
from energy_anomaly_detection.utils.token_speed import TokenSpeed

STATE_FILE = ".live.json"
KEYS = {"m": "menu", "d": "dashboard"}  # Opened beside the run, which goes on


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


def _short(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds} s" if seconds < 60 else f"{seconds // 60} min {seconds % 60} s" if seconds < 3600 else format_duration(seconds)


def is_stuck(state: dict[str, Any], now: float) -> bool:
    last = state.get("last_answer")
    return bool(last) and now - last > max(300, 10 * (state.get("seconds_per_answer") or 0))


def _activity(state: dict[str, Any], now: float) -> Text:
    """Say how long the model has worked on this answer, because a spinner also turns when a model is stuck."""
    waited = now - state["last_answer"]
    speed = state.get("seconds_per_answer")
    if is_stuck(state, now):
        return Text(f"no answer for {_short(waited)}; the model may be stuck", "bold yellow")
    if not speed:
        return Text(f"waiting {_short(waited)} for the first answers", "cyan")
    return Text(f"on answer {state.get('answers', 0) + 1:,} for {_short(waited)}", "cyan")


def _last_result(result: dict[str, Any]) -> Text:
    """Describe the last answer in one line, so that a model which flags nothing or everything is noticed early."""
    if result["failed"]:
        return Text(f"last answer not usable, building {result['building']}", "red")
    return Text(f"{result['correct']} of {result['true']} anomalies, {result['flagged']} of {result['hours']} hours flagged, building {result['building']}")


def describe_parallel(windows: int) -> str:
    return "1 window at a time" if windows == 1 else f"{windows} windows at once"


def _speed(state: dict[str, Any]) -> str:
    """Tokens per second tell how well the GPU is used, better than its percentage."""
    seconds, tokens = state.get("seconds_per_answer"), state.get("tokens_per_second")
    if tokens:
        parts = [f"{tokens:,.0f} tokens/s", *([f"{seconds:.1f} s per window"] if seconds else [])]
        return ", ".join(parts)
    rate = 60 / max(seconds, 0.01)
    return f"{seconds:.1f} s per window, " + (f"{rate:.0f} per minute" if rate >= 2 else f"{rate * 60:.0f} per hour")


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
    now = time.time()
    if state.get("last_answer"):
        facts.add_row("Working", _activity(state, now))
    if state.get("last_result"):
        facts.add_row("Found", _last_result(state["last_result"]))
    if state.get("building") is not None:
        facts.add_row("Now", f"building {state['building']}")
    latest = state.get("latest")
    if latest:
        text = Text(f"building {latest['building']}: ")
        if latest.get("f1") is None:
            text.append("no anomalies to test", "dim")
        else:
            text.append(f"F1 {latest['f1']:.3f}", "bold")
            if latest.get("range_f1") is not None:
                text.append(f"  Range F1 {latest['range_f1']:.3f}")
            text.append(f"  precision {latest['precision']:.3f}  recall {latest['recall']:.3f}")
        facts.add_row("Latest", text)
    if state.get("mean_f1") is not None:
        ranged = f"  Range F1 {state['mean_range_f1']:.3f}" if state.get("mean_range_f1") is not None else ""
        facts.add_row("Average", Text(f"F1 {state['mean_f1']:.3f}{ranged} so far", "bold green"))
    answers, failed = state.get("answers", 0), state.get("failed", 0)
    if answers:
        facts.add_row("Answers", Text(f"{answers:,}, {failed:,} failed", "red" if failed else ""))
    if state.get("seconds_per_answer") or state.get("tokens_per_second"):
        facts.add_row("Speed", _speed(state))
    if state.get("parallel"):
        facts.add_row("Parallel", describe_parallel(state["parallel"]))
    if state.get("started"):
        facts.add_row("Running", f"for {_short(now - state['started'])}")
    facts.add_row("Time left", Text(state.get("time_left") or "estimating", "yellow"))

    heading = title or f"{state.get('model', '?')}, {state.get('window_size', '?')}h, thinking {state.get('thinking', '?')}"
    if state.get("gpu") is not None:
        heading = f"GPU {state['gpu']}: {heading}"
    heading = f"{dots(now)} {heading}"
    return Panel(Group(bars, facts), title=Text(heading, "bold"), title_align="left", border_style="cyan",
                 subtitle=Text(state["position"], "dim") if state.get("position") else None, subtitle_align="right",
                 box=box.ROUNDED, padding=(0, 1))


class WindowKeys:
    """Open the menu or dashboard beside a run with one key. Needs tmux; without it, keys do nothing here."""

    def __init__(self) -> None:
        self._terminal: list | None = None
        self._closed = threading.Event()

    def line(self) -> Text:
        """Explain the keys that work now."""
        keys = Text(" ")
        for key, name in KEYS.items() if self._terminal else ():
            keys.append(key, "bold cyan").append(f" {name}   ", "dim")
        keys.append("Ctrl+C", "bold cyan").append(" stop; finished buildings are saved", "dim")
        if not self._terminal:
            keys.append("\n Menu or dashboard: run ./start.sh in a second terminal", "dim")
        return keys

    def _read(self) -> None:
        while not self._closed.is_set():
            if select.select([sys.stdin], [], [], 0.3)[0]:
                key = os.read(sys.stdin.fileno(), 32).decode(errors="ignore").lower()
                if key in KEYS:
                    tmux.open_window(KEYS[key])
                elif not key:
                    return

    def __enter__(self) -> "WindowKeys":
        if os.environ.get("TMUX") and sys.stdin.isatty():
            self._terminal = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin)  # Ctrl+C still stops the run
            threading.Thread(target=self._read, daemon=True).start()
        return self

    def __exit__(self, *details: Any) -> None:
        self._closed.set()
        if self._terminal:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._terminal)
            self._terminal = None


class RunScreen:
    """Show one experiment on the whole terminal and report its state for the dashboard.

    The view fills the terminal and is redrawn when it is resized. Without a terminal,
    such as in a log file, nothing is drawn.
    """

    def __init__(self, console: Console, folder: Path, speed: TokenSpeed | None = None, **state: Any):
        self.console = console
        self.folder = folder
        self.state = {"position": os.environ.get("RUN_POSITION", ""), "gpu": os.environ.get("RUN_GPU"),
                      "started": time.time(), "last_answer": time.time(), **state}
        self._answered = deque([time.time()], maxlen=21)  # The speed of the latest 20 answers
        self._speed, self._measured = speed, 0.0
        self._saved = 0.0
        self._unsaved = False
        self._lock = threading.Lock()  # The drawing thread also saves
        self._closed = threading.Event()
        self._keys = WindowKeys()
        self._usage = ComputerMonitor()
        self._live = Live(get_renderable=self._draw, console=console, screen=True, refresh_per_second=5) \
            if console.is_terminal else None

    def _measure(self) -> None:
        """Long answers are written for minutes without any other news, so the speed is read by itself."""
        if self._speed and time.monotonic() - self._measured >= 2:
            self._measured = time.monotonic()
            self.update(tokens_per_second=self._speed.read()[0])

    def _draw(self) -> Group:
        self._measure()
        if self._unsaved:
            self._save()  # A slow answer must not hide the updates just before it
        run, end = run_panel(self.state), [self._keys.line(), Text(f" {self.folder}", "dim", overflow="fold")]
        usage = self._usage.panel(cores=True)
        if usage and count_lines(self.console, self.console.width, run, usage, *end) > self.console.height:
            usage = self._usage.panel()
        return Group(run, *([usage] if usage else []), *end)

    def update(self, **changes: Any) -> None:
        self.state.update(changes)
        self._save("latest" in changes)

    def answered(self, result: dict[str, Any] | None = None) -> None:
        """Count one model answer, keep what it found and measure the speed."""
        now = time.time()
        self._answered.append(now)
        # The first answer includes loading the model, so the speed starts after it
        times = list(self._answered) if len(self._answered) == self._answered.maxlen else list(self._answered)[1:]
        speed = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else None
        self.state.update(answers=self.state.get("answers", 0) + 1, last_answer=now, seconds_per_answer=speed, last_result=result)

    def _save(self, important: bool = False) -> None:
        """Save at most once per second, because windows can pass quickly, but never miss a finished building."""
        with self._lock:
            self._unsaved = not important and time.monotonic() - self._saved < 1
            if self._unsaved or self._closed.is_set():
                return
            self._saved = time.monotonic()
            try:
                temporary = self.folder / f"{STATE_FILE}.tmp"
                temporary.write_text(json.dumps(dict(self.state)))
                temporary.replace(self.folder / STATE_FILE)
            except OSError:
                pass  # Only the display depends on this file

    def _keep_saving(self) -> None:
        """Without a screen, nothing else saves an update that came too soon after the last."""
        while not self._closed.wait(1):
            self._measure()
            if self._unsaved:
                self._save()

    def stop(self) -> None:
        self._closed.set()
        if self._live:
            self._live.stop()
            self._keys.__exit__()
            self._usage.stop()

    def __enter__(self) -> "RunScreen":
        self.update()
        if self._live:
            self._keys.__enter__()
            self._usage.start()
            self._live.start()
        else:
            threading.Thread(target=self._keep_saving, daemon=True).start()
        return self

    def __exit__(self, *details: Any) -> None:
        self.stop()
        with self._lock:
            (self.folder / STATE_FILE).unlink(missing_ok=True)

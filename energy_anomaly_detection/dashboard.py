"""Full-screen dashboard: running experiments, best scores, stopped runs and the computer."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import os
import select
import shutil
import socket
import subprocess
import sys
import termios
import threading
import tty
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from rich import box
from rich.console import Console, Group, RenderableType
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from energy_anomaly_detection import menu
from energy_anomaly_detection.utils import tmux
from energy_anomaly_detection.utils.run_screen import read_state, run_panel

WIDE = 110  # Columns needed to show two columns of panels
KEYS = {"m": ("menu", "menu"), "w": ("watch", "watch run"), "r": ("run", "new run"), "c": ("resume", "continue"), "a": ("add", "add model"),
        "v": ("results", "results"), "s": ("stop", "stop"), "q": (None, "close")}


@dataclass
class Snapshot:
    """Everything the dashboard shows, read at one moment."""

    running: list[dict] = field(default_factory=list)
    scores: list[tuple[menu.SavedRun, float | None, int]] = field(default_factory=list)
    stopped: list[menu.SavedRun] = field(default_factory=list)
    computer: list[tuple[str, str]] = field(default_factory=list)
    can_watch: bool = False  # The run has a window in this tmux session


def read_gpus() -> list[tuple[str, str]]:
    if not shutil.which("nvidia-smi"):
        return [("GPU", "not found")]
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True).stdout
        rows = [[part.strip() for part in line.split(",")] for line in output.splitlines() if line.strip()]
        return [("GPU", f"{name.removeprefix('NVIDIA GeForce ')}: {used}% busy, "
                        f"{float(memory) / 1024:.0f}/{float(total) / 1024:.0f} GB, {heat}°C")
                for name, used, memory, total, heat in rows]
    except (OSError, ValueError, subprocess.SubprocessError):
        return [("GPU", "could not be read")]


class Reader:
    """Read saved runs again and again, opening unchanged runs only once."""

    def __init__(self) -> None:
        self._scores: dict[tuple, tuple[float | None, int]] = {}

    def _score(self, run: menu.SavedRun) -> tuple[float | None, int]:
        key = (run.folder, run.done, run.config.get("resumed_at") and len(run.config["resumed_at"]))
        if key not in self._scores:
            self._scores[key] = (menu.read_scores(run)["F1"], menu.count_failures(run))
        return self._scores[key]

    def read(self) -> Snapshot:
        runs = [run for root in menu.saved_roots() for run in menu.find_runs(root)]
        snapshot = Snapshot(can_watch=tmux.find_window("running") is not None)
        for run in runs:
            if run.running:
                config = run.config
                snapshot.running.append({
                    "model": config.get("model"), "window_size": config["window_size"],
                    "thinking": config.get("thinking_mode", "default"), "done": run.done, "total": run.total,
                    "time_left": "starting", **read_state(run.folder)})
            elif not run.finished:
                snapshot.stopped.append(run)
            if run.done:
                snapshot.scores.append((run, *self._score(run)))
        snapshot.scores.sort(key=lambda item: (item[0].config["window_size"], not item[0].finished, -(item[1] or 0)))
        installed = menu.installed_models()
        snapshot.computer = [
            *read_gpus(),
            ("Ollama", "not running" if installed is None else f"running, {len(installed)} models installed"),
            ("Free disk", menu.describe_disk()),
            ("Dataset", "found" if menu.DATA_PATH.is_file() else "missing"),
        ]
        return snapshot


def _panel(content: RenderableType, title: str, style: str = "blue") -> Panel:
    return Panel(content, title=Text(title, "bold"), title_align="left", border_style=style, box=box.ROUNDED, padding=(0, 1))


def _cut(table: Table, rows: list[tuple], limit: int, columns: int) -> None:
    """Add at most ``limit`` rows and say how many are left out."""
    shown = rows if len(rows) <= limit else rows[:max(1, limit - 1)]
    if limit <= 1:
        rows = shown
    for row in shown:
        table.add_row(*row)
    if len(shown) < len(rows):
        table.add_row(Text(f"and {len(rows) - len(shown)} more", "dim"), *[""] * (columns - 1))


def _scores_panel(snapshot: Snapshot, width: int, limit: int) -> Panel:
    if not snapshot.scores:
        return _panel(Text("No results yet. They appear when the first building finishes.", "dim"), "Best scores")
    table = Table(box=None, header_style="dim", padding=(0, 2, 0, 0), expand=True)
    table.add_column("Model", ratio=1, no_wrap=True, overflow="ellipsis")
    names = ["Window", "Thinking", "F1", "Buildings", "Failed"] if width >= 70 else ["Window", "F1", "Buildings"]
    for name in names:
        table.add_column(name, justify="left" if name in ("Window", "Thinking") else "right", no_wrap=True)
    rows, best = [], set()
    for run, f1, failed in snapshot.scores:
        size = run.config["window_size"]
        first = size not in best and run.finished  # Few buildings say little, so only finished runs can be best
        best.add(size)
        cells = {"Window": f"{size}h", "Thinking": run.config.get("thinking_mode", "default"),
                 "F1": Text("-" if f1 is None else f"{f1:.3f}", "bold green" if first else ""),
                 "Buildings": run.progress, "Failed": Text(f"{failed:,}", "red" if failed else "")}
        rows.append((str(run.config.get("model", "?")), *(cells[name] for name in names)))
    _cut(table, rows, limit, len(names) + 1)
    return _panel(table, "Best scores for each window size")


def _stopped_panel(snapshot: Snapshot, limit: int) -> Panel:
    if not snapshot.stopped:
        return _panel(Text("Nothing is waiting to be continued.", "dim"), "Stopped runs")
    table = Table.grid(padding=(0, 2), expand=True)
    table.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
    table.add_column(justify="right", no_wrap=True)
    _cut(table, [(f"{run.config.get('model', '?')}, {run.config['window_size']}h, "
                  f"thinking {run.config.get('thinking_mode', 'default')}", run.progress)
                 for run in snapshot.stopped], limit, 2)
    return _panel(table, "Stopped runs, press c to continue", "yellow")


def _computer_panel(snapshot: Snapshot) -> Panel:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="dim", no_wrap=True)
    table.add_column(overflow="fold")
    for name, value in snapshot.computer:
        table.add_row(name, Text(value, "red" if value in ("missing", "not found") else ""))
    return _panel(table, f"Computer: {socket.gethostname()}")


def draw(snapshot: Snapshot | None, console: Console) -> Layout:
    """Lay out the dashboard for the current size of the terminal."""
    width, height = console.size
    header = Table.grid(expand=True)
    header.add_column(no_wrap=True)
    header.add_column(justify="right", no_wrap=True)
    header.add_row(Text(" Energy Anomaly Detection", "bold cyan"), Text(f"{datetime.now():%a %d %b %H:%M:%S} ", "dim"))
    footer = Text(" ", no_wrap=True, overflow="ellipsis")
    for key, (_, name) in KEYS.items():
        if key == "w" and not (snapshot and snapshot.can_watch):
            continue
        footer.append(key, "bold cyan").append(f" {name}   ", "dim")

    room = max(3, height - 2)

    def lines(*panels: RenderableType, columns: int = width) -> int:
        options = console.options.update(width=columns, height=None)
        return sum(len(console.render_lines(panel, options)) for panel in panels)

    if snapshot is None:
        body: RenderableType = Text("\n Reading saved results", "dim")
    else:
        running = [run_panel(state) for state in snapshot.running] or [
            _panel(Text("No experiment is running. Press r to start one.", "dim"), "Running", "cyan")]
        if width >= WIDE:
            side = 48 if width < 150 else 60
            main = width - side
            scores = _scores_panel(snapshot, main, max(3, room - lines(*running, columns=main) - 3))
            computer = _computer_panel(snapshot)
            stopped = _stopped_panel(snapshot, max(2, room - lines(computer, columns=side) - 2))
            columns = Layout()
            columns.split_row(Layout(Group(*running, scores)), Layout(Group(computer, stopped), size=side))
            body = columns
        else:
            stopped = _stopped_panel(snapshot, 3)
            computer = _computer_panel(snapshot)
            left = room - lines(*running)
            panels = list(running)
            # Drop the least important panels first when the terminal is low
            extra = []
            for panel in (stopped, computer):
                if left - lines(panel) >= 4:  # The smallest scores panel
                    left -= lines(panel)
                    extra.append(panel)
            if left >= 4:
                panels.append(_scores_panel(snapshot, width, left - 3))
            panels += extra
            body = Group(*panels)
    layout = Layout()
    layout.split_column(Layout(header, size=1), Layout(body), Layout(footer, size=1))
    return layout


def show(refresh: float = 2.0) -> str | None:
    """Show the dashboard until a key is pressed, and return the chosen menu section."""
    console = Console()
    state: dict[str, Snapshot | None] = {"snapshot": None}
    closed = threading.Event()

    def keep_reading() -> None:
        reader = Reader()
        while not closed.is_set():
            try:
                state["snapshot"] = reader.read()
            except (OSError, ValueError, KeyError):
                pass  # A run was saving at this moment; the next read gets it
            closed.wait(refresh)

    descriptor = sys.stdin.fileno()
    saved = termios.tcgetattr(descriptor)
    worker = threading.Thread(target=keep_reading, daemon=True)
    try:
        tty.setcbreak(descriptor)
        worker.start()
        with Live(get_renderable=lambda: draw(state["snapshot"], console), console=console, screen=True, refresh_per_second=5):
            while True:
                if select.select([descriptor], [], [], 0.5)[0]:
                    key = os.read(descriptor, 32).decode(errors="ignore").lower()
                    if key == "w":
                        tmux.show_window("running")
                    elif key in KEYS:
                        return KEYS[key][0]
                    if key in ("\x1b", "\x04", ""):  # Esc, Ctrl+D or a closed terminal
                        return None
    except KeyboardInterrupt:
        return None
    finally:
        closed.set()
        termios.tcsetattr(descriptor, termios.TCSADRAIN, saved)

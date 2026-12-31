"""Full-screen dashboard: running experiments, the whole plan, scores, problems and the computer."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import os
import select
import socket
import sys
import termios
import threading
import time
import tty
from dataclasses import dataclass, field
from datetime import datetime

from rich import box
from rich.console import Console, Group, RenderableType
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from energy_anomaly_detection import about, menu, palette
from energy_anomaly_detection.plan import Plan, Score, find_problems, read_plan, read_score
from energy_anomaly_detection.utils import tmux
from energy_anomaly_detection.utils.busy import dots
from energy_anomaly_detection.utils.computer_usage import ComputerMonitor, count_lines
from energy_anomaly_detection.utils.run_screen import read_state, run_panel

WIDE = 110  # Columns needed to show two columns of panels
KEYS = {"m": ("menu", "menu"), "w": ("watch", "watch run"), "r": ("run", "new run"), "c": ("resume", "continue"), "a": ("add", "add model"),
        "v": ("results", "results"), "e": ("queue", "edit queue"), "s": ("stop", "stop"), "q": (None, "close")}


@dataclass
class Snapshot:
    """Everything the dashboard shows, read at one moment."""

    running: list[dict] = field(default_factory=list)
    scores: list[tuple[menu.SavedRun, Score]] = field(default_factory=list)
    stopped: list[menu.SavedRun] = field(default_factory=list)
    computer: list[tuple[str, str]] = field(default_factory=list)
    usage: ComputerMonitor = field(default_factory=ComputerMonitor)
    plan: Plan | None = None
    problems: list[tuple[str, str]] = field(default_factory=list)
    can_watch: bool = False  # The run has a window in this tmux session


class Reader:
    """Read saved runs again and again, opening unchanged runs only once."""

    def __init__(self) -> None:
        self._scores: dict[tuple, Score] = {}
        self._usage = ComputerMonitor()

    def _score(self, run: menu.SavedRun) -> Score:
        key = (run.folder, run.done, run.config.get("resumed_at") and len(run.config["resumed_at"]))
        if key not in self._scores:
            self._scores[key] = read_score(run)
        return self._scores[key]

    def read(self) -> Snapshot:
        runs = [run for root in menu.saved_roots() for run in menu.find_runs(root)]
        self._usage.read()
        snapshot = Snapshot(usage=self._usage, can_watch=tmux.find_window("running") is not None)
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
                score = self._score(run)
                snapshot.scores.append((run, score))
        snapshot.scores.sort(key=lambda item: (item[0].config["window_size"], not item[0].finished, -(item[1].f1 or 0)))
        installed = menu.installed_models()
        snapshot.plan = read_plan(sorted(runs, key=lambda run: str(run.config.get("timestamp", "")), reverse=True), self._score)
        snapshot.problems = find_problems(snapshot.plan, snapshot.running, self._usage)
        snapshot.computer = [
            *([] if self._usage.gpus else [("GPU", "not found")]),
            ("Ollama", "not running" if installed is None else f"running, {len(installed)} models installed"),
            ("Free disk", menu.describe_disk()),
            *([] if snapshot.problems else [("Problems", "none")]),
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


def _number(value: float | None, best: bool = False) -> Text:
    return Text("-" if value is None else f"{value:.3f}", "bold green" if best and value is not None else "")


def _scores_panel(snapshot: Snapshot, width: int, limit: int) -> Panel:
    if not snapshot.scores:
        return _panel(Text("No results yet. They appear when the first building finishes.", "dim"), "Best scores")
    table = Table(box=None, header_style="dim", padding=(0, 2, 0, 0), expand=True)
    table.add_column("Model", ratio=1, no_wrap=True, overflow="ellipsis")
    names = ["Window", "Thinking", "F1", "Range F1", "Buildings", "Failed"] if width >= 80 else ["Window", "F1", "Buildings"]
    for name in names:
        table.add_column(name, justify="left" if name in ("Window", "Thinking") else "right", no_wrap=True)
    rows, best = [], set()
    for run, score in snapshot.scores:
        size = run.config["window_size"]
        first = size not in best and run.finished  # Few buildings say little, so only finished runs can be best
        best.add(size)
        cells = {"Window": f"{size}h", "Thinking": run.config.get("thinking_mode", "default"),
                 "F1": _number(score.f1, first), "Range F1": _number(score.range_f1),
                 "Buildings": run.progress, "Failed": Text(f"{score.failed:,}", "red" if score.failed else "")}
        rows.append((str(run.config.get("model", "?")), *(cells[name] for name in names)))
    _cut(table, rows, limit, len(names) + 1)
    return _panel(table, "Best scores for each window size")


def _other_scores(snapshot: Snapshot) -> bool:
    """Whether there are results that the plan table does not show."""
    return any(run.folder not in snapshot.plan.folders for run, _ in snapshot.scores)


def _plan_facts(plan: Plan) -> Table:
    row = Table.grid(padding=(0, 2), expand=True)
    row.add_column(ratio=1)
    row.add_column(justify="right", no_wrap=True)
    row.add_row(ProgressBar(total=max(1, plan.total), completed=plan.finished, complete_style="cyan", finished_style="green"),
                f"{plan.finished} of {plan.total} runs finished")
    return row


def _plan_panel(plan: Plan, width: int, limit: int) -> Panel | None:
    """Show every model with every window size. Returns None when that does not fit."""
    windows = list(dict.fromkeys(cell.window for cell in plan.cells))
    several = len({cell.mode for cell in plan.cells}) > 1
    if width < 22 + 9 * len(windows) or limit < 2:
        return None
    table = Table(box=None, header_style="dim", padding=(0, 2, 0, 0), expand=True)
    table.add_column("Model", ratio=1, no_wrap=True, overflow="ellipsis")
    for window in windows:
        table.add_column(f"{window}h", justify="right", no_wrap=True, min_width=7)
    names = ("f1", "range_f1") if width >= 22 + 15 * len(windows) else ("f1",)
    best = {(window, name): max((value for cell in plan.cells if cell.window == window and cell.state == "finished"
                                 and (value := getattr(cell.score, name)) is not None), default=None)
            for window in windows for name in names}
    rows: dict[tuple[str, str], list] = {}
    for cell in plan.cells:
        rows.setdefault((cell.model, cell.mode), []).append(cell)
    shown = sorted(rows.items(), key=lambda row: not any(cell.state == "running" for cell in row[1])) if len(rows) > limit else rows.items()
    lines = []
    for (model, mode), cells in shown:
        values = []
        for cell in cells:
            scores = [(getattr(cell.score, name), best[cell.window, name]) for name in names]
            values.append(
                Text(" / ").join(_number(value, value == highest) for value, highest in scores)
                if cell.state == "finished" else Text(cell.state, "dim") if cell.state in ("waiting", "left out")
                else Text(f"{'▶' if cell.state == 'running' else '■'} {cell.share:.0%}", "cyan" if cell.state == "running" else "yellow"))
        lines.append((f"{model}, {mode}" if several else model, *values))
    _cut(table, lines, limit, len(windows) + 1)
    return _panel(Group(_plan_facts(plan), Text(plan.time_left, "yellow"), table), f"Whole plan: {'F1 / Range F1' if len(names) > 1 else 'F1'}, ▶ running, ■ stopped")


def _short_plan_panel(plan: Plan) -> Panel:
    return _panel(Group(_plan_facts(plan), Text(plan.time_left, "yellow", no_wrap=True, overflow="ellipsis")), "Whole plan")


def _problems_panel(problems: list[tuple[str, str]], limit: int = 5) -> Panel:
    shown = problems if len(problems) <= limit else problems[:limit - 1]
    text = Text("\n").join(Text(f"! {problem}", style) for problem, style in shown)
    if len(shown) < len(problems):
        text.append(f"\nand {len(problems) - len(shown)} more", "dim")
    return _panel(text, "Problems", "red" if any(style == "red" for _, style in problems) else "yellow")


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
    header.add_row(Text(f" {about.NAME}", "bold cyan"), Text(f"{datetime.now():%a %d %b %H:%M:%S} ", "dim"))
    footer = Text(" ", no_wrap=True, overflow="ellipsis")
    for key, (_, name) in KEYS.items():
        if key == "w" and not (snapshot and snapshot.can_watch):
            continue
        if key == "e" and not (snapshot and snapshot.plan and snapshot.plan.finished < len(snapshot.plan.cells)):
            continue
        footer.append(key, "bold cyan").append(f" {name}   ", "dim")

    room = max(3, height - 2)

    def lines(*panels: RenderableType, columns: int = width) -> int:
        return count_lines(console, columns, *panels)

    if snapshot is None:
        body: RenderableType = Text.assemble("\n ", (dots(time.monotonic()), "cyan"), (" Reading saved results", "dim"))
    else:
        running = [run_panel(state) for state in snapshot.running] or [
            _panel(Text("No experiment is running. Press r to start one.", "dim"), "Running", "cyan")]
        if width >= WIDE:
            side = 48 if width < 150 else 60
            main = width - side
            left = room - lines(*running, columns=main)
            results = []
            if snapshot.plan:
                full = _plan_panel(snapshot.plan, main, left - 5)
                panel = full or _short_plan_panel(snapshot.plan)
                if lines(panel, columns=main) <= left:
                    results.append(panel)
                    left -= lines(panel, columns=main)
            if not results or left >= 5 and (not full or _other_scores(snapshot)):
                results.append(_scores_panel(snapshot, main, max(3, left - 3)))
            problems = [_problems_panel(snapshot.problems)] if snapshot.problems else []
            computer = _computer_panel(snapshot)
            usage = [panel for panel in [snapshot.usage.panel(detailed=True)] if panel]
            if usage and lines(*problems, *usage, computer, columns=side) + 4 > room:
                usage = [snapshot.usage.panel(cores=True)]
                if lines(*problems, *usage, computer, columns=side) + 4 > room:
                    usage = [snapshot.usage.panel()]
            stopped = _stopped_panel(snapshot, max(2, room - lines(*problems, *usage, computer, columns=side) - 2))
            columns = Layout()
            columns.split_row(Layout(Group(*running, *results)), Layout(Group(*problems, *usage, computer, stopped), size=side))
            body = columns
        else:
            stopped = _stopped_panel(snapshot, 3)
            computer = _computer_panel(snapshot)
            left = room - lines(*running)
            panels = list(running)
            # Drop the least important panels first when the terminal is low
            extra = []
            usage = snapshot.usage.panel()
            problems = _problems_panel(snapshot.problems, 3) if snapshot.problems else None
            plan = _short_plan_panel(snapshot.plan) if snapshot.plan else None
            for panel in filter(None, (problems, plan, usage, stopped, computer)):
                if left - lines(panel) >= 4:  # The smallest scores panel
                    left -= lines(panel)
                    extra.append(panel)
            panels += [panel for panel in extra if panel in (problems, plan)]
            if left >= 4:
                full = _plan_panel(snapshot.plan, width, left + lines(plan) - 5) if plan in extra and snapshot.plan else None
                if full:
                    panels[panels.index(plan)] = full
                    left -= lines(full) - lines(plan)
                if left >= 4 and (not full or _other_scores(snapshot)):
                    panels.append(_scores_panel(snapshot, width, left - 3))
            panels += [panel for panel in extra if panel not in (problems, plan)]
            with_cores = [snapshot.usage.panel(cores=True) if panel is usage else panel for panel in panels]
            if usage and lines(*with_cores) <= room:
                panels = with_cores
            body = Group(*panels)
    layout = Layout()
    layout.split_column(Layout(header, size=1), Layout(body), Layout(footer, size=1))
    return layout


def show(refresh: float = 2.0) -> str | None:
    """Show the dashboard until a key is pressed, and return the chosen menu section."""
    console = palette.Console()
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
                    # Esc, Ctrl+D, a closed terminal, or Ctrl+B, which only arrives here outside tmux
                    if key in ("\x1b", "\x04", "") or key.startswith("\x02"):
                        return None
    except KeyboardInterrupt:
        return None
    finally:
        closed.set()
        termios.tcsetattr(descriptor, termios.TCSADRAIN, saved)

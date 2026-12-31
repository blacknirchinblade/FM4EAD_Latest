"""Progress of the whole plan, which is every model with every window size, and problems worth knowing."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from typing import Any, Callable

import requests

from energy_anomaly_detection import menu, run_queue
from energy_anomaly_detection.utils.computer_usage import CPU_HOT, HOT, ComputerMonitor
from energy_anomaly_detection.utils.run_screen import is_stuck
from energy_anomaly_detection.utils.time_left import format_time_left, normal_sample_size

LOW_DISK = 20  # GB
UNREADABLE = 0.05  # Share of answers that is worth a warning
RESTART_DAYS = 7


@dataclass(frozen=True)
class Score:
    """What the finished buildings of one run say. Read once for each number of finished buildings."""

    f1: float | None = None
    range_f1: float | None = None
    failed: int = 0
    calls: int = 0
    seconds: float | None = None  # For each model call


@dataclass
class Cell:
    model: str
    mode: str
    window: int
    state: str = "waiting"  # Or running, stopped, finished, left out
    share: float = 0
    score: Score = field(default_factory=Score)
    calls_left: int = 0


@dataclass
class Plan:
    cells: list[Cell]
    active: bool  # Running now
    time_left: str
    folders: set[Path] = field(default_factory=set)  # The saved runs it shows

    @property
    def finished(self) -> int:
        return sum(cell.state == "finished" for cell in self.cells)

    @property
    def total(self) -> int:
        return sum(cell.state != "left out" for cell in self.cells)


def read_score(run: menu.SavedRun) -> Score:
    buildings = menu.notify.scored_buildings(run.folder)
    def mean(key: str) -> float | None:
        values = [building[key] for building in buildings if building.get(key) is not None]
        return fmean(values) if values else None

    calls = sum(building.get("total_llm_calls") or 0 for building in buildings)
    seconds = sum(building.get("total_processing_time") or 0 for building in buildings)
    return Score(mean("overall_f1"), mean("overall_range_f_score"), sum(building.get("total_errors") or 0 for building in buildings), calls,
                 seconds / calls if calls and seconds else None)


@lru_cache
def _describe_model(model: str) -> bool:
    """Ask Ollama whether a model can think. This does not load the model, unlike a real test of its modes."""
    from energy_anomaly_detection.models.ollama_models import get_ollama_base_url

    response = requests.post(get_ollama_base_url().removesuffix("/generate") + "/show", json={"model": model}, timeout=3)
    response.raise_for_status()
    return "thinking" in response.json().get("capabilities", [])


def can_think(model: str) -> bool:
    try:
        return _describe_model(model)
    except (requests.RequestException, ValueError, AttributeError):
        return True  # Unknown, such as a model that is not downloaded yet


def modes_of(model: str, requested: str, runs: list[menu.SavedRun]) -> list[str]:
    """Return the thinking modes that run for a model. One with a single mode runs once."""
    seen = {run.config.get("thinking_mode", "default") for run in runs if run.config.get("model") == model}
    if requested != "both":
        return [requested] if requested in seen or not seen else sorted(seen)[:1]
    if "on" in seen and "off" not in seen:
        return ["on"]  # Off always runs first, so this model cannot switch thinking off
    return ["off", "on"] if "on" in seen or can_think(model) else ["off"]


def last_settings() -> tuple[menu.Settings, bool] | None:
    """Return the settings of the last full run and whether it is running."""
    saved = menu._read_json(menu.LAST_RUN)
    settings = saved.get("settings") if isinstance(saved, dict) else None
    settings = menu.read_settings({"seed": None, **settings}) if isinstance(settings, dict) else None
    return (settings, menu._is_locked(menu.LAST_RUN)) if settings else None


def _finished_buildings(run: menu.SavedRun) -> set[int]:
    return {int(path.parent.name.removeprefix("building_")) for path in run.folder.glob("building_*/building_summary.json")
            if path.parent.name.removeprefix("building_").isdecimal()}


def read_plan(runs: list[menu.SavedRun], score: Callable[[menu.SavedRun], Score]) -> Plan | None:
    """Combine the settings of the last run with what is saved. ``runs`` are sorted from new to old."""
    last = last_settings()
    if not last:
        return None
    settings, active = last
    root = (menu.PROJECT_ROOT / settings.output_root).resolve()
    counts = menu.count_windows(settings.windows) or {}
    calls = {size: {building: buildings[building][0] + normal_sample_size(buildings[building][1], settings.normal_windows)
                    for building in menu.selected_buildings(settings, sorted(buildings))} for size, buildings in counts.items()}
    own = [run for run in runs if run.folder.resolve().is_relative_to(root) and run.config["window_size"] in settings.windows
           and run.config.get("prompt_profile", menu.PROMPT) == menu.PROMPT
           and (not calls or run.total in (None, len(calls[run.config["window_size"]])))]
    cells, folders, left_out = [], set(), run_queue.left_out()
    for model in settings.models:
        for mode in modes_of(model, settings.thinking, own):
            for window in settings.windows:
                cell = Cell(model, mode, window)
                planned = calls.get(window, {})
                found = [run for run in own if (run.config.get("model"), run.config.get("thinking_mode", "default"),
                                                run.config["window_size"]) == (model, mode, window)]
                done: set[int] = set()
                if found:
                    run = min(found, key=lambda run: (not run.running, not run.finished))  # The newest of equal ones
                    cell.state = "running" if run.running else "finished" if run.finished else "stopped"
                    cell.share = run.done / run.total if run.total else 0
                    cell.score = score(run)
                    folders.add(run.folder)
                    done = _finished_buildings(run)
                if model in left_out and cell.state in ("waiting", "stopped"):
                    cell.state = "left out"  # Runs on another computer, or not at all
                elif cell.state != "finished":
                    cell.calls_left = sum(count for building, count in planned.items() if building not in done)
                cells.append(cell)
    return Plan(cells, active, _time_left(cells, max(1, len(settings.gpus or [])), bool(calls)), folders)


def _time_left(cells: list[Cell], gpus: int, known: bool) -> str:
    """Estimate from measured speeds: of the same run, else of the same model, else of all models."""
    if all(cell.state in ("finished", "left out") for cell in cells):
        return "finished"
    speeds = [(cell, cell.score.seconds) for cell in cells if cell.score.seconds]
    if not speeds or not known:
        return "time left: known after the first building"
    seconds, guessed, total = 0.0, 0, 0
    for cell in cells:
        same = [speed for other, speed in speeds if (other.model, other.mode) == (cell.model, cell.mode)]
        seconds += cell.calls_left * (cell.score.seconds or fmean(same or [speed for _, speed in speeds]))
        total += cell.calls_left
        guessed += 0 if same else cell.calls_left
    text = format_time_left(seconds / gpus, datetime.now())
    return f"roughly {text}" if guessed * 2 > total else f"about {text}"


# Problems

def _restarts(settings: menu.Settings | None) -> str | None:
    root = menu.PROJECT_ROOT / (settings or menu.load_settings()).output_root
    try:
        lines = (root / "restarts.log").read_text().splitlines()
    except OSError:
        return None
    since = datetime.now() - timedelta(days=RESTART_DAYS)
    recent = []
    for line in lines:
        found = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\s+(\S+)\s*(\d+h)?", line)
        try:
            moment = datetime.strptime(found[1], "%Y-%m-%d %H:%M:%S") if found else None
        except ValueError:
            continue
        if moment and moment >= since:
            recent.append((moment, ", ".join(filter(None, found.groups()[1:]))))
    if not recent:
        return None
    moment, what = recent[-1]
    return f"{len(recent)} restart{'s' * (len(recent) != 1)} after a crash, last {moment:%a %H:%M} ({what})"


def find_problems(plan: Plan | None, running: list[dict[str, Any]], usage: ComputerMonitor) -> list[tuple[str, str]]:
    """Return (text, colour) for everything that needs attention, the most serious first."""
    problems = []
    now = time.time()
    for state in running:
        name = f"{state.get('model')}, {state.get('window_size')}h"
        if is_stuck(state, now):
            problems.append((f"{name}: no answer for a long time, may be stuck", "red"))
        answers, failed = state.get("answers") or 0, state.get("failed") or 0
        if answers >= 20 and failed / answers >= UNREADABLE:
            problems.append((f"{name}: {failed / answers:.0%} of answers failed", "red"))
    problems += [(f"GPU {gpu.index} is {gpu.heat:.0f}°C hot", "red") for gpu in usage.gpus if gpu.heat and gpu.heat >= HOT]
    if usage.cpu and usage.cpu.heat and usage.cpu.heat >= CPU_HOT:
        problems.append((f"CPU is {usage.cpu.heat:.0f}°C hot", "red"))
    free = menu.free_gb(menu.PROJECT_ROOT)
    if free < LOW_DISK:
        problems.append((f"Only {free:.0f} GB free for results", "red"))
    last = last_settings()
    if restarts := _restarts(last and last[0]):
        problems.append((restarts, "yellow"))
    for cell in plan.cells if plan else ():
        name = f"{cell.model}, {cell.window}h"
        if plan.active and cell.state == "stopped":
            problems.append((f"{name}: stopped before the end", "yellow"))
        if cell.state != "running" and cell.score.calls and cell.score.failed / cell.score.calls >= UNREADABLE:
            problems.append((f"{name}: {cell.score.failed / cell.score.calls:.0%} of answers failed", "yellow"))
    return problems

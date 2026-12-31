"""Add results that another computer calculated, after checking that they can be compared with those here."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import csv
import json
import getpass
import os
import shlex
import shutil
import socket
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from questionary import Choice
from rich.markup import escape
from rich.panel import Panel

from energy_anomaly_detection import menu, result_check
from energy_anomaly_detection.evaluation.advanced_metrics import METRICS_VERSION
from energy_anomaly_detection.menu import SavedRun, Settings, console
from energy_anomaly_detection.models import model_names
from energy_anomaly_detection.utils.busy import working

REPLACED = ".replaced"  # Folders with a dot are not shown as results
INCOMING = ".incoming"
SPARE_GB = 5
NOT_COPIED = shutil.ignore_patterns(".run.lock", ".live.json", result_check.CHECKED)
COPIED = "~/from_server"


@dataclass
class Incoming:
    run: SavedRun
    model: str  # Its name here
    replaces: list[SavedRun] = field(default_factory=list)


def _address() -> str:
    """Return the address of this computer that others can reach, without sending anything."""
    if len(parts := os.environ.get("SSH_CONNECTION", "").split()) == 4:
        return parts[2]  # This session already came in through it
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # Only chooses the network card; UDP sends nothing yet
            return probe.getsockname()[0]
    except OSError:
        return socket.gethostname()


def explain_copy() -> str:
    """Return which folder to copy and commands to paste, with the names of this experiment and computer."""
    from energy_anomaly_detection import plan

    last = plan.last_settings()
    settings = last[0] if last else menu.load_settings()
    folder = shlex.quote(settings.output_root)
    sizes = ", ".join(f"ws{size}" for size in settings.windows)
    return escape(f"""Copy the whole results folder, which has {sizes} inside. Here it is:
  {settings.output_root}

On the other computer, in its FM4EAD_Latest folder, paste:
  scp -r {folder} {getpass.getuser()}@{_address()}:{COPIED}

Or on this computer, with the name and address of the other one:
  scp -r USER@SERVER:FM4EAD_Latest/{folder} {COPIED}

If the folder has another name there, use that name. Then press Enter here.""")


def check_source(value: str) -> Path:
    if not value.strip():
        raise ValueError("Type the copied folder, such as ~/from_server")
    folder = (menu.PROJECT_ROOT / Path(value.strip()).expanduser()).resolve()
    if not folder.is_dir():
        raise ValueError("This folder does not exist")
    for root in menu.saved_roots():
        if folder.is_relative_to(root.resolve()) or root.resolve().is_relative_to(folder):
            raise ValueError("Use a folder outside results, such as ~/from_server, or everything would be shown twice")
    return folder


def _reference(run: SavedRun, own: list[SavedRun], key: str, same: str) -> Any:
    """Return a setting of the results here that share ``same``, or that of ``run`` itself without any."""
    saved = [other.config[key] for other in own if key in other.config and other.config.get(same) == run.config.get(same)]
    return saved[0] if saved else run.config.get(key)


def difference(run: SavedRun, settings: Settings, own: list[SavedRun], hours: int | None) -> str:
    """Return the first setting that makes a run incomparable with the results here, or an empty text."""
    config = {"normal_windows": "off", "seed": None, "time_range": "all", "stride": run.config["window_size"], **run.config}
    period = config.get("temporal_filter") or {}
    readings = period.get("original_count")
    checks = [
        ("prompt", config.get("prompt_profile") == menu.PROMPT and config.get("explanation_needed", True)
         and config.get("prompt_technique", "base") == "base" and not config.get("num_few_shot") and not config.get("include_explanation")
         and config.get("reasoning_variant", "universal") == "universal"),
        ("scoring version", config.get("metrics_version") == METRICS_VERSION),
        (f"seed, {menu._seed(config['seed'])} and not {menu._seed(settings.seed)}", config["seed"] == settings.seed),
        ("model provider", config.get("provider", "ollama") == "ollama"),
        ("input features", not config.get("features")),
        ("normal windows", config["normal_windows"] == settings.normal_windows),
        ("window steps", config["stride"] == config["window_size"] and not config.get("max_windows")),
        ("time period", config["time_range"] == "all" and not period.get("last_months") and not period.get("last_percent")),
        ("buildings", (config.get("buildings") or "") == ",".join(map(str, settings.buildings))
         and (config.get("max_buildings") or None) == (None if settings.buildings else settings.max_buildings)),
        ("dataset", None in (hours, readings) or hours == readings),
        ("temperature", config.get("temperature") == _reference(run, own, "temperature", "thinking_mode")),
        ("last short window", config.get("leftover_window") == _reference(run, own, "leftover_window", "window_size")),
    ]
    return next((f"other {name}" for name, fits in checks if not fits), "")


def _key(run: SavedRun, model: str | None = None) -> tuple:
    return model or run.config.get("model"), run.config.get("thinking_mode", "default"), run.config["window_size"]


def _own_runs(settings: Settings) -> list[SavedRun]:
    return menu.find_runs((menu.PROJECT_ROOT / settings.output_root).resolve())


def find_target(found: list[SavedRun], hours: int | None) -> tuple[Settings, list[SavedRun]] | None:
    """Return the experiment here that fits most of the copied runs. The last one wins when several fit equally."""
    from energy_anomaly_detection import plan

    last = plan.last_settings()
    options = [(settings, _own_runs(settings)) for settings in [*([last[0]] if last else []), *(study for study, _ in menu.find_studies())]]
    return max(options, key=lambda option: sum(not difference(run, *option, hours) for run in found), default=None)


def _describe(run: SavedRun) -> str:
    try:
        started = f"{datetime.strptime(str(run.config.get('timestamp')), '%Y%m%d_%H%M%S'):%d %b %Y, %H:%M}"
    except ValueError:
        started = "at an unknown time"
    return f"Started {started}, in the folder {run.folder.parent.name}."


def _choose(found: list[SavedRun], settings: Settings, own: list[SavedRun], hours: int | None) -> list[SavedRun] | None:
    """Show every copied run. Those that cannot be compared say why and cannot be chosen."""
    choices, best = [], {}
    for run in sorted(found, key=lambda run: run.done, reverse=True):
        best.setdefault(_key(run), run)
    for run in sorted(found, key=lambda run: (str(run.config.get("model")), run.config["window_size"], run.config.get("thinking_mode", ""))):
        reason = difference(run, settings, own, hours)
        if not reason and not run.done:
            reason = "no finished building"
        if not reason and any(other.folder.name == run.folder.name and other.done >= run.done for other in own):
            reason = "already here"
        if not reason and best[_key(run)] is not run:
            reason = "a fuller one is in the same folder"
        choices.append(menu.run_choice(run, disabled=reason or None, checked=not reason, description=_describe(run)))
    if all(choice.disabled for choice in choices):
        lines = [f"{' '.join(choice.value.label.split())}: {choice.disabled}" for choice in choices]
        menu._tell("Nothing can be added", lines)
        return None
    return menu._checkbox("Results to add", choices, show=lambda run: f"{run.config['model']} {run.config['window_size']}h")


def _names(chosen: list[SavedRun], settings: Settings, own: list[SavedRun]) -> dict[str, str] | None:
    """Ask once for each model that has another name here."""
    here = list(dict.fromkeys([*settings.models, *(run.config["model"] for run in own if "model" in run.config)]))
    names = {}
    for model in dict.fromkeys(run.config["model"] for run in chosen):
        names[model] = model
        if model in here:
            continue
        for other in here:
            base, version = model_names.split_name(model)
            other_base, other_version = model_names.split_name(other)
            if base != other_base:
                continue
            with working("Comparing model names", console):
                same = model_names.same_model(model, other)
            if same is False or (same is None and "latest" not in (version, other_version)):
                continue
            answer = menu._select(f"Is {model} the same model as {other} here?", [
                Choice(f"Yes, show it as {other}", True, description="Ollama offers the same files under both names. The first name is noted in the results."
                       if same else "Ollama could not be asked. Choose this only if you are sure."),
                Choice("No, keep them apart", False, description="Both are shown as different models."),
            ], bool(same), page=True)
            if answer is None:
                return None
            if answer:
                names[model] = other
                break
    return names


def _same_run(run: SavedRun, model: str, settings: Settings, own: list[SavedRun], hours: int | None) -> list[SavedRun]:
    """Return the comparable runs here with the same model, thinking and window size, the fullest first."""
    same = [other for other in own if other.folder.name == run.folder.name
            or (_key(other) == _key(run, model) and not difference(other, settings, own, hours))]
    return sorted(same, key=lambda other: (other.running, other.done), reverse=True)


def _settle(chosen: list[SavedRun], names: dict[str, str], settings: Settings, own: list[SavedRun], hours: int | None) -> list[Incoming] | None:
    """Ask which results count when both computers have them."""
    accepted: dict[tuple, Incoming] = {}
    for run in sorted(chosen, key=lambda run: run.done, reverse=True):
        model = names[run.config["model"]]
        if _key(run, model) in accepted:
            continue  # Two names of one model in the copied folder; the fuller one is taken
        same = _same_run(run, model, settings, own, hours)
        if same and same[0].running:
            console.print(f"[yellow]{model}, {run.config['window_size']}h runs here now, so its copy is not added.[/yellow]")
            continue
        if same:
            answer = menu._select(f"{model}, {run.config['window_size']}h, thinking {run.config.get('thinking_mode')}: which results count?", [
                Choice(f"Those here, {same[0].progress} buildings", False, description="The copy is not added."),
                Choice(f"The copied ones, {run.progress} buildings", True, description=f"Those here are moved to {settings.output_root}/{REPLACED}, not deleted."),
            ], run.done > same[0].done, page=True)
            if answer is None:
                return None
            if not answer:
                continue
        accepted[_key(run, model)] = Incoming(run, model, same)
    return list(accepted.values())


def _rename(folder: Path, old: str, new: str) -> None:
    """Use the name of this computer in the settings and scores. The model's answers stay as they are."""
    def change(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: new if key in ("model", "model_name") and part == old else change(part) for key, part in value.items()}
        return [change(part) for part in value] if isinstance(value, list) else value

    for path in [folder / "experiment_config.json", folder / "experiment_summary.json",
                 *folder.glob("building_*/building_summary.json"), *folder.glob("building_*/building_config.json")]:
        if path.is_file():
            path.write_text(json.dumps(change(json.loads(path.read_text())), indent=2))
    table = folder / "all_buildings_metrics.csv"
    if table.is_file():
        with open(table, newline="") as file:
            rows = list(csv.reader(file))
        column = rows[0].index("model_name") if rows and "model_name" in rows[0] else None
        if column is not None:
            for row in rows[1:]:
                row[column] = new if row[column] == old else row[column]
            with open(table, "w", newline="") as file:
                csv.writer(file, lineterminator="\n").writerows(rows)


def copy_run(item: Incoming, root: Path, source: Path) -> Path | None:
    """Copy one run into the results. It appears there only when it is complete. Returns None when its place is in use."""
    folder, stamp = item.run.folder, f"{datetime.now():%Y%m%d_%H%M%S}"
    target = root / f"ws{item.run.config['window_size']}" / folder.name
    new = root / INCOMING / f"{folder.name}_{os.getpid()}"
    new.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(folder, new, ignore=NOT_COPIED)
        old = item.run.config["model"]
        if old != item.model:
            _rename(new, old, item.model)
        path = new / "experiment_config.json"
        config = json.loads(path.read_text())
        config["imported"] = {"folder": source.name, "model": old, "added": stamp}
        path.write_text(json.dumps(config, indent=2))
        if any(menu.is_running(old_run.folder) for old_run in item.replaces):
            return None  # Continued since the question
        for old_run in item.replaces:
            (root / REPLACED).mkdir(exist_ok=True)
            os.rename(old_run.folder, root / REPLACED / f"{old_run.folder.name}_{stamp}")
        target.parent.mkdir(parents=True, exist_ok=True)
        os.rename(new, target)
        return target
    finally:
        shutil.rmtree(new, ignore_errors=True)  # Only what was just copied
        if not any(new.parent.iterdir()):
            new.parent.rmdir()


def main() -> int:
    with menu._without_answers():
        return _add()


def _add() -> int:
    how = explain_copy()
    source = menu._text("Copied folder", "Enter accepts; Ctrl+C back", check_source, COPIED, page=True, above=lambda: Panel(
        how, title="[bold]Add results from another computer[/bold]", title_align="left", border_style="cyan", padding=(0, 1)))
    if source is None:
        return 0
    with working("Reading the copied results", console):
        found = menu.find_runs(source)
        labels = menu.read_labels()
        hours = sum(map(len, labels.values())) if labels else None
        target = find_target(found, hours) if found else None
    if not found:
        menu._tell("Nothing can be added", [escape(f"No results were found in {source}.")])
        return 1
    if not target:
        menu._tell("Nothing can be added", ["This computer has no experiment yet to compare with."])
        return 1
    settings, own = target
    root = (menu.PROJECT_ROOT / settings.output_root).resolve()
    chosen = _choose(found, settings, own, hours)
    names = _names(chosen, settings, own) if chosen else None
    items = _settle(chosen, names, settings, own, hours) if names is not None else None
    if items is None:
        return 0
    if not items:
        return menu._tell("Nothing was added. The results here stay as they are.")
    root.mkdir(parents=True, exist_ok=True)
    size = sum(path.stat().st_size for item in items for path in item.run.folder.rglob("*") if path.is_file()) / 1e9
    if size + SPARE_GB > (free := menu.free_gb(root)):
        menu._tell("Nothing was added", [f"The copy needs {size:.1f} GB, and only {free:.0f} GB are free."])
        return 1
    lines, code = [], 0
    with working("Checking the scores", console) as status:
        for number, item in enumerate(items):
            name = f"{item.model}, {item.run.config['window_size']}h, thinking {item.run.config.get('thinking_mode')}"
            status.update(f"Checking and copying {name}")
            status.progress(number, len(items))
            wrong = result_check.check_buildings(item.run.folder, labels)
            if wrong:
                lines.append(f"[red]✗ {name}: not added, {len({building for building, _ in wrong})} buildings do not match the model's answers[/red]")
            elif not copy_run(item, root, source):
                lines.append(f"[yellow]✗ {name}: not added, it runs here now[/yellow]")
            else:
                left = "" if item.run.finished else ". Finish it here with Continue a stopped run"
                lines.append(f"[green]✓[/green] {name}: {item.run.progress} buildings{left}")
                continue
            code = 1
    menu._tell("Results are added" if code == 0 else "Some results were not added", [*lines, "", f"Folder: {settings.output_root}"])
    return code

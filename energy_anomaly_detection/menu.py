"""Interactive terminal menu for running experiments and reading their results."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import fcntl
import json
import os
import re
import shlex
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, Callable

import questionary
import requests
from questionary import Choice
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from energy_anomaly_detection.cli import COMMANDS, DESCRIPTIONS, PROJECT_ROOT, _run

DATA_PATH = PROJECT_ROOT / "data" / "final" / "train_features_cleaned.csv"
RESULTS_ROOT = PROJECT_ROOT / "results"
LAST_SETTINGS = RESULTS_ROOT / ".last_menu_settings.json"
RUN_SCRIPT = "experiments/zero_shot_llm/run_all_buildings.sh"
CHECK_SCRIPT = "scripts/test_all_models.sh"
WINDOWS = (24, 48, 72)
THINKING = {
    "both": "Off, then on, as two separate experiments. A model with one mode runs once.",
    "off": "Fast answers without reasoning. A model that always thinks still runs with thinking on.",
    "on": "The model reasons first. Much slower. A model that cannot think runs with thinking off.",
}
STYLE = questionary.Style([
    ("qmark", "fg:ansicyan bold"), ("question", "bold"), ("answer", "fg:ansicyan"),
    ("pointer", "fg:ansicyan bold"), ("highlighted", "fg:ansicyan bold"), ("selected", "fg:ansigreen"),
    ("instruction", "fg:ansibrightblack"), ("disabled", "fg:ansibrightblack italic"),
])
console = Console()


@dataclass
class Settings:
    """Choices for one experiment, kept between menu sessions."""

    models: list[str] = field(default_factory=lambda: ["qwen3.8:latest"])
    windows: list[int] = field(default_factory=lambda: list(WINDOWS))
    thinking: str = "both"
    max_buildings: int | None = None
    buildings: list[int] = field(default_factory=list)
    normal_windows: str = "off"
    output_root: str = "results/meter_indices_v1_explanations"


# Prompts. Each returns None when the user presses Ctrl+C, which means "go back".

def _select(message: str, choices: list, default: Any = None) -> Any:
    return questionary.select(message, choices=choices, default=default, style=STYLE, qmark="", pointer="❯",
                              instruction="(↑↓ to move, Enter to choose)").ask(kbi_msg="")


def _checkbox(message: str, choices: list) -> list | None:
    return questionary.checkbox(
        message, choices=choices, style=STYLE, qmark="", pointer="❯",
        validate=lambda chosen: bool(chosen) or "Choose at least one with Space",
        instruction="(Space to tick, Enter to accept)").ask(kbi_msg="")


def _text(message: str, example: str, check: Callable[[str], Any], default: str = "") -> Any:
    """Ask for typed input until ``check`` accepts it, and return what ``check`` returns."""
    def validate(value: str) -> bool | str:
        try:
            check(value)
        except ValueError as error:
            return str(error)
        return True

    value = questionary.text(message, default=default, instruction=f"({example}) ", validate=validate,
                             style=STYLE, qmark="").ask(kbi_msg="")
    return None if value is None else check(value)


# Checks for typed input. Each raises ValueError with a message for the user.

def check_model_name(value: str) -> str:
    name = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9][\w./-]*(:[\w.-]+)?", name):
        raise ValueError("Type an Ollama model name, such as gemma4:12b")
    return name if ":" in name else f"{name}:latest"


def check_building_count(value: str, total: int | None) -> int:
    limit = f" from 1 to {total}" if total else " above 0"
    if not value.strip().isdecimal() or int(value) < 1 or (total and int(value) > total):
        raise ValueError(f"Type a whole number{limit}")
    return int(value)


def check_building_ids(value: str, known: set[int] | None) -> list[int]:
    parts = [part for part in re.split(r"[\s,]+", value.strip()) if part]
    if not parts or not all(part.isdecimal() for part in parts):
        raise ValueError("Type building IDs separated by commas, such as 1, 18")
    ids = list(dict.fromkeys(int(part) for part in parts))
    missing = [str(i) for i in ids if known is not None and i not in known]
    if missing:
        raise ValueError(f"Not in the dataset: {', '.join(missing)}")
    return ids


def check_normal_windows(value: str) -> str:
    text = value.strip().replace(" ", "")
    if text.isdecimal() and int(text) > 0:
        return str(int(text))
    match = re.fullmatch(r"(\d+(?:\.\d+)?)%", text)
    if match and 0 < float(match[1]) < 100:
        return f"{float(match[1]):g}%"
    raise ValueError("Type a number per building such as 10, or a percentage such as 10%")


def check_folder(value: str) -> str:
    text = value.strip().rstrip("/")
    if not text:
        raise ValueError("Type a folder, such as results/my_run")
    path = PROJECT_ROOT / text
    if path.resolve() == PROJECT_ROOT.resolve():
        raise ValueError("Choose a folder inside the project, not the project itself")
    if path.exists() and not path.is_dir():
        raise ValueError("That is a file; type a folder")
    return text


# Facts shown beside the choices

def read_windows() -> dict[int, dict[int, tuple[int, int]]] | None:
    """Return {window size: {building: (windows with anomalies, normal windows)}}."""
    if not DATA_PATH.is_file():
        return None
    import pandas as pd

    data = pd.read_csv(DATA_PATH, usecols=["building_id", "timestamp", "anomaly"])
    data = data.sort_values(["building_id", "timestamp"])
    hour = data.groupby("building_id").cumcount()
    counts = {}
    for size in WINDOWS:
        windows = data.groupby(["building_id", hour // size])["anomaly"].agg(["sum", "size"])
        anomalous = (windows[windows["size"] == size]["sum"] > 0).groupby(level=0)
        counts[size] = {int(building): (int(group.sum()), int((~group).sum())) for building, group in anomalous}
    return counts


def installed_models() -> dict[str, float] | None:
    """Return installed Ollama models and their size in GB, or None when Ollama is not running."""
    from energy_anomaly_detection.models.ollama_models import get_ollama_base_url

    try:
        response = requests.get(get_ollama_base_url().replace("/generate", "/tags"), timeout=3)
        response.raise_for_status()
        return {model["name"]: model["size"] / 1e9 for model in response.json()["models"]}
    except (requests.RequestException, ValueError, KeyError):
        return None


def selected_buildings(settings: Settings, available: list[int]) -> list[int]:
    if settings.buildings:
        return [building for building in settings.buildings if building in available]
    return available[:settings.max_buildings]


def count_calls(settings: Settings, counts: dict) -> int:
    """Count model calls when every model runs in each requested thinking mode."""
    calls = 0
    for size in settings.windows:
        for building in selected_buildings(settings, sorted(counts[size])):
            anomalous, normal = counts[size][building]
            amount = settings.normal_windows
            if amount == "all":
                sample = normal
            elif amount.endswith("%"):
                sample = max(1, round(normal * float(amount[:-1]) / 100)) if normal else 0
            else:
                sample = 0 if amount == "off" else min(int(amount), normal)
            calls += anomalous + sample
    return calls * len(settings.models) * (2 if settings.thinking == "both" else 1)


# Run an experiment

def build_runs(settings: Settings) -> list[tuple[dict[str, str], list[str]]]:
    """Return the environment settings and command for each model."""
    runs = []
    for model in settings.models:
        env = {"THINKING": settings.thinking, "NORMAL_WINDOWS": settings.normal_windows,
               "OUTPUT_ROOT": settings.output_root}
        if settings.buildings:
            env["BUILDINGS"] = ",".join(map(str, settings.buildings))
        command = [f"./{RUN_SCRIPT}", model, " ".join(map(str, settings.windows))]
        if settings.max_buildings and not settings.buildings:
            command.append(str(settings.max_buildings))
        runs.append((env, command))
    return runs


def show_command(env: dict[str, str], command: list[str]) -> str:
    return " ".join([*(f"{key}={shlex.quote(value)}" for key, value in env.items()), shlex.join(command)])


def load_settings() -> Settings:
    try:
        settings = Settings(**json.loads(LAST_SETTINGS.read_text()))
        # The file can be edited by hand, so apply the same checks as typed input
        settings.models = [check_model_name(model) for model in settings.models]
        settings.output_root = check_folder(settings.output_root)
        if settings.normal_windows not in ("off", "all"):
            settings.normal_windows = check_normal_windows(settings.normal_windows)
        valid = settings.models and settings.windows and set(settings.windows) <= set(WINDOWS)
        return settings if valid and settings.thinking in THINKING else Settings()
    except (OSError, ValueError, TypeError, AttributeError):
        return Settings()


def save_settings(settings: Settings) -> None:
    LAST_SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    LAST_SETTINGS.write_text(json.dumps(asdict(settings), indent=2))


def choose_models(current: list[str]) -> list[str] | None:
    from energy_anomaly_detection.models.api_models import APIModel

    installed = installed_models()
    sizes = APIModel.OLLAMA_MODEL_SIZES_GB
    listed = list(dict.fromkeys([*APIModel.OLLAMA_ALL_MODELS, *current, *(installed or {})]))
    if installed is None:
        console.print("[yellow]Ollama is not running, so installed models are not marked. It starts with the run.[/yellow]")
    choices = []
    for model in listed:
        size = (installed or {}).get(model, sizes.get(model))
        size_text = f"{size:.1f} GB" if size else "size unknown"
        state = "" if installed is None else "installed" if model in installed else "will be downloaded"
        choices.append(Choice(f"{model:<26} {size_text:>12}  {state}", model, checked=model in current))
    choices.append(Choice("Type another model name", "type", description="Any model from ollama.com/library"))
    chosen = _checkbox("Models to run, one after another", choices)
    if chosen and "type" in chosen:
        chosen.remove("type")
        typed = _text("Model name", "for example gemma4:12b", check_model_name)
        if typed is None:
            return None
        chosen = list(dict.fromkeys([*chosen, typed]))
    return chosen


def choose_buildings(settings: Settings, known: list[int] | None) -> None:
    total = len(known) if known else None
    kind = _select("Buildings", [
        Choice(f"All{f' {total}' if total else ''} buildings", "all", description="The full experiment."),
        Choice("The first few", "first", description="Good for a trial. You type how many."),
        Choice("Chosen IDs", "ids", description="You type building IDs, such as 1, 18."),
    ])
    if kind == "all":
        settings.max_buildings, settings.buildings = None, []
    elif kind == "first":
        number = _text("How many buildings?", f"1 to {total}" if total else "for example 2",
                       lambda value: check_building_count(value, total), str(settings.max_buildings or 2))
        if number:
            settings.max_buildings, settings.buildings = number, []
    elif kind == "ids":
        some = f"for example {', '.join(map(str, known[:3]))}" if known else "for example 1, 18"
        ids = _text("Building IDs", some, lambda value: check_building_ids(value, set(known) if known else None),
                    ", ".join(map(str, settings.buildings)))
        if ids:
            settings.max_buildings, settings.buildings = None, ids


def choose_normal_windows(current: str) -> str | None:
    kind = _select("Test windows without labeled anomalies?", [
        Choice("Off", "off", description="Fastest. False alarms in normal windows are not measured."),
        Choice("A number or percentage per building", "sample",
               description="Measures false alarms on a fixed random sample. You type 10 or 10%."),
        Choice("All", "all", description="Measures every normal window. About ten times more model calls."),
    ])
    if kind != "sample":
        return kind
    return _text("How many per building?", "10 for ten windows, 10% for a tenth", check_normal_windows,
                 current if current not in ("off", "all") else "10")


def edit_setting(settings: Settings, name: str, known: list[int] | None) -> None:
    """Change one setting; going back keeps the old value."""
    if name == "models":
        settings.models = choose_models(settings.models) or settings.models
    elif name == "windows":
        choices = [Choice(f"{size} hours", size, checked=size in settings.windows,
                          description=f"The model reads {size} hourly readings at a time.") for size in WINDOWS]
        settings.windows = _checkbox("Window sizes, each a separate experiment", choices) or settings.windows
    elif name == "thinking":
        choices = [Choice(mode.capitalize(), mode, description=text) for mode, text in THINKING.items()]
        settings.thinking = _select("Thinking mode", choices, settings.thinking) or settings.thinking
    elif name == "buildings":
        choose_buildings(settings, known)
    elif name == "normal":
        settings.normal_windows = choose_normal_windows(settings.normal_windows) or settings.normal_windows
    elif name == "folder":
        folder = _text("Results folder", "inside the project, or a full path", check_folder, settings.output_root)
        settings.output_root = folder or settings.output_root


def describe_buildings(settings: Settings, known: list[int] | None) -> str:
    if settings.buildings:
        return "IDs " + ", ".join(map(str, settings.buildings))
    if settings.max_buildings:
        return f"first {settings.max_buildings}"
    return f"all {len(known)}" if known else "all"


def confirm_run(settings: Settings, counts: dict | None, known: list[int] | None) -> bool:
    from energy_anomaly_detection.models.api_models import APIModel

    summary = Table.grid(padding=(0, 3))
    summary.add_column(style="dim", no_wrap=True)
    summary.add_column()
    summary.add_row("Models", ", ".join(settings.models))
    summary.add_row("Windows", ", ".join(map(str, settings.windows)) + " hours")
    summary.add_row("Thinking", settings.thinking)
    summary.add_row("Buildings", describe_buildings(settings, known))
    summary.add_row("Normal windows", settings.normal_windows)
    if counts:
        calls = count_calls(settings, counts)
        note = " (fewer if a model has one thinking mode)" if settings.thinking == "both" else ""
        summary.add_row("Model calls", f"{calls:,}{note}")
    installed = installed_models()
    if installed is not None:
        missing = [model for model in settings.models if model not in installed]
        if missing:
            sizes = [APIModel.OLLAMA_MODEL_SIZES_GB.get(model) for model in missing]
            total = f", {sum(sizes):.0f} GB" if all(sizes) else ""
            summary.add_row("To download", f"{', '.join(missing)}{total}")
    summary.add_row("Results", ", ".join(f"{settings.output_root}/ws{size}/" for size in settings.windows))
    console.print(Panel(summary, title="[bold]Ready to run[/bold]", title_align="left", border_style="cyan", padding=(1, 2)))
    console.print("[dim]The same run as commands:[/dim]")
    for env, command in build_runs(settings):
        console.print(f"  {show_command(env, command)}", style="dim", highlight=False, markup=False, soft_wrap=True)
    console.print("\nCtrl+C stops the run. Finished buildings are saved, and the same settings continue it.")
    if not (os.environ.get("TMUX") or os.environ.get("STY")):
        console.print("[yellow]Closing this terminal also stops the run. For a long run, start tmux first.[/yellow]")
    return _select("Start?", [Choice("Start", True), Choice("Change settings", False)]) is True


def start_runs(settings: Settings) -> int:
    failed = []
    for env, command in build_runs(settings):
        code = _run(command, env={**os.environ, **env})
        if code == 130:
            console.print("Choose [bold]Continue a stopped run[/bold], or run the same settings again, to continue.")
            return 130
        if code:
            failed.append(command[1])
    if failed:
        console.print(f"[red]Did not finish: {', '.join(failed)}.[/red] Run the same settings again to continue.")
    console.print(f"Results: [bold]{settings.output_root}/[/bold]")
    return 1 if failed else 0


def run_experiment() -> int:
    settings = load_settings()
    with console.status("Reading the dataset"):
        counts = read_windows()
    known = sorted(counts[WINDOWS[0]]) if counts else None
    if not counts:
        console.print(f"[yellow]Dataset not found:[/yellow] {DATA_PATH.relative_to(PROJECT_ROOT)}. Copy it there before you start.")
    focus = "start"
    while True:
        calls = f"up to {count_calls(settings, counts):,} model calls" if counts else "dataset missing"
        focus = _select("Set up the experiment", [
            Choice(f"Start            {calls}", "start", disabled=None if counts else "dataset missing",
                   description="Shows a summary first. Nothing runs until you confirm."),
            Choice(f"Models           {', '.join(settings.models)}", "models",
                   description="Which language models to test. Missing ones are downloaded."),
            Choice(f"Window sizes     {', '.join(map(str, settings.windows))} hours", "windows",
                   description="How many hours of readings the model sees at once."),
            Choice(f"Thinking         {settings.thinking}", "thinking",
                   description="Whether the model reasons before it answers."),
            Choice(f"Buildings        {describe_buildings(settings, known)}", "buildings",
                   description="All buildings, the first few, or IDs that you type."),
            Choice(f"Normal windows   {settings.normal_windows}", "normal",
                   description="Also test windows without anomalies, to measure false alarms."),
            Choice(f"Results folder   {settings.output_root}", "folder",
                   description="Where results are saved, with one subfolder per window size."),
            Choice("Back", "back"),
        ], focus if counts or focus != "start" else "models")
        if focus in (None, "back"):
            return 0
        if focus != "start":
            edit_setting(settings, focus, known)
        elif confirm_run(settings, counts, known):
            save_settings(settings)
            return start_runs(settings)


# Saved experiments

@dataclass
class SavedRun:
    folder: Path
    config: dict[str, Any]
    done: int
    total: int | None
    running: bool
    finished: bool

    @property
    def progress(self) -> str:
        return f"{self.done}/{self.total or '?'}"

    @property
    def label(self) -> str:
        return (f"{self.config.get('model', '?'):<24} {self.config.get('window_size', '?')}h  "
                f"thinking {self.config.get('thinking_mode', 'default'):<8} {self.progress:>8} buildings")


def short_path(folder: Path) -> str:
    """Show folders in the project relative to it, and others in full."""
    return str(folder.relative_to(PROJECT_ROOT)) if folder.is_relative_to(PROJECT_ROOT) else str(folder)


def is_running(folder: Path) -> bool:
    """Check the lock that a running experiment holds."""
    try:
        with open(folder / ".run.lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    return False


def find_runs(root: Path) -> list[SavedRun]:
    """Find all-building experiments below ``root``, newest first."""
    runs = []
    for folder, children, files in os.walk(root):
        if "experiment_config.json" not in files:
            continue
        children.clear()  # Building folders hold no other experiments
        path = Path(folder)
        try:
            config = json.loads((path / "experiment_config.json").read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(config, dict) or "window_size" not in config:
            continue
        done = sum(1 for _ in path.glob("building_*/building_summary.json"))
        total = config.get("buildings_selected") or config.get("max_buildings")
        finished = (path / "experiment_summary.json").is_file() and (total is None or done >= total)
        runs.append(SavedRun(path, config, done, total, is_running(path), finished))
    return sorted(runs, key=lambda run: str(run.config.get("timestamp", "")), reverse=True)


def saved_roots() -> list[Path]:
    """Return the usual results folder and the last chosen one, when it lies elsewhere."""
    chosen = (PROJECT_ROOT / load_settings().output_root).resolve()
    return [RESULTS_ROOT] if chosen.is_relative_to(RESULTS_ROOT.resolve()) else [RESULTS_ROOT, chosen]


def all_runs() -> list[SavedRun]:
    with console.status("Reading saved results"):
        return [run for root in saved_roots() for run in find_runs(root)]


def resume_command(run: SavedRun) -> list[str]:
    """Rebuild the runner command from a saved experiment's settings."""
    config = run.config
    temporal = config.get("temporal_filter") or {}
    options = {
        "--provider": config.get("provider", "ollama"), "--model": config["model"],
        "--window-size": config["window_size"], "--stride": config.get("stride"),
        "--features": ",".join(config.get("features") or []) or "none",
        "--prompt-technique": config.get("prompt_technique", "base"),
        "--prompt-profile": config.get("prompt_profile", "standard"),
        "--thinking": config.get("thinking_mode", "default"),
        "--num-few-shot": config.get("num_few_shot", 0),
        "--reasoning-variant": config.get("reasoning_variant", "universal"),
        "--normal-windows": config.get("normal_windows", "off"),
        "--time-range": config.get("time_range", "all"),
        "--parallel-windows": config.get("parallel_windows", 1),
        "--data-path": config.get("data_path"),
        "--max-windows": config.get("max_windows"),
        "--last-months": temporal.get("last_months"), "--last-percent": temporal.get("last_percent"),
        "--buildings": config.get("buildings"), "--max-buildings": config.get("max_buildings"),
        "--output-dir": run.folder.parent,
    }
    command = ["./start.sh", "experiment", "run", "--"]
    for name, value in options.items():
        if value is not None:
            command += [name, str(value)]
    if config.get("explanation_needed"):
        command.append("--explanation-needed")
    if config.get("include_explanation"):
        command.append("--include-explanation")
    if options["--provider"] == "ollama":
        command += ["--api-sleep", "0"]
    return [*command, "--resume"]


def resume_run() -> int:
    from energy_anomaly_detection.evaluation.advanced_metrics import METRICS_VERSION

    choices = []
    for run in all_runs():
        if run.finished:
            continue
        reason = None
        if run.running:
            reason = "running now"
        elif run.config.get("metrics_version") != METRICS_VERSION:
            reason = "older metric definitions, start a new run"
        folder = short_path(run.folder)
        choices.append(Choice(run.label, run, disabled=reason, description=f"Saved in {folder}"))
    if not choices:
        console.print("No unfinished runs were found.")
        return 0
    if all(choice.disabled for choice in choices):
        for choice in choices:
            console.print(f"  {choice.title}  [dim]{choice.disabled}[/dim]", highlight=False)
        console.print("None of these can be continued now.")
        return 0
    run = _select("Continue which run?", [*choices, Choice("Back", "back")])
    if not isinstance(run, SavedRun):
        return 0
    console.print("[dim]Windows, thinking modes or models that never started are not included. "
                  "For those, run the same settings again; finished buildings are skipped.[/dim]")
    command = resume_command(run)
    console.print(shlex.join(command), style="dim", highlight=False, markup=False, soft_wrap=True)
    return _run(command)


def read_scores(run: SavedRun) -> dict[str, float | None]:
    """Average the saved scores over finished buildings."""
    summaries = [json.loads(path.read_text()) for path in run.folder.glob("building_*/building_summary.json")]

    def mean(key: str) -> float | None:
        values = [summary[key] for summary in summaries if summary.get(key) is not None]
        return fmean(values) if values else None

    return {"F1": mean("overall_f1"), "Precision": mean("overall_precision"), "Recall": mean("overall_recall"),
            "Range F1": mean("overall_range_f_score"), "False alarm rate": mean("false_alarm_rate")}


def show_run(run: SavedRun) -> None:
    folder = short_path(run.folder)
    console.print(Panel(folder, title="[bold]Results folder[/bold]", title_align="left", border_style="cyan"))
    files = Table.grid(padding=(0, 3))
    files.add_column(no_wrap=True)
    files.add_column(style="dim")
    for name, purpose in (
        ("all_buildings_metrics.csv", "One row per building with every score. Open this first."),
        ("experiment_summary.json", "Averages over all buildings."),
        ("experiment_config.json", "The settings of this run."),
        ("building_<ID>/predictions_detailed.csv", "Every hour: true label and predicted label."),
        ("building_<ID>/window_predictions.jsonl", "Every window: predictions and explanations."),
        ("building_<ID>/llm_interactions.jsonl", "Full prompts and model answers."),
    ):
        files.add_row(name, purpose)
    console.print(files)
    if not run.finished:
        console.print("[dim]The first two files are complete only when the run finishes.[/dim]")


def view_results() -> int:
    runs = [run for run in all_runs() if run.done]
    if not runs:
        console.print("No results yet. They are saved in [bold]results/[/bold] once a building finishes.")
        return 0
    with console.status("Averaging scores"):
        scored = [(run, read_scores(run)) for run in runs]
    scored.sort(key=lambda item: (item[0].config["window_size"], -(item[1]["F1"] or 0)))
    table = Table(title="Mean over buildings", title_justify="left", header_style="bold cyan", box=None, padding=(0, 2, 0, 0))
    for name in ("Model", "Window", "Thinking", "Prompt"):
        table.add_column(name, overflow="fold")
    for name in ("Buildings", *scored[0][1]):
        table.add_column(name, justify="right")
    choices = []
    for run, scores in scored:
        config = run.config
        profile = config.get("prompt_profile", "standard")
        prompt = config.get("prompt_technique", "base") if profile == "standard" else "meter only"
        state = "running" if run.running else "" if run.finished else "partial"
        table.add_row(config["model"], f"{config['window_size']}h", config.get("thinking_mode", "default"), prompt,
                      f"{run.progress} {state}".strip(),
                      *("-" if value is None else f"{value:.4f}" for value in scores.values()))
        choices.append(Choice(run.label, run, description=short_path(run.folder)))
    console.print(table)
    console.print("[dim]Compare runs with the same buildings and window size. "
                  "False alarm rate needs normal windows.[/dim]")
    while True:
        run = _select("Show the files of a run", [Choice("Back", "back"), *choices])
        if not isinstance(run, SavedRun):
            return 0
        show_run(run)


# Checks and other tools

def check_models() -> int:
    models = choose_models(load_settings().models)
    if not models:
        return 0
    console.print("Each model answers a few windows. Results go to [bold]results/model_tests/[/bold].")
    return _run([f"./{CHECK_SCRIPT}", *models])


def setup_computer() -> int:
    action = _select("Set up this computer", [
        Choice("Check only", "--check", description="Lists what is installed or missing. Changes nothing."),
        Choice("Install what is missing", "", description="Skips what is installed and asks before each install."),
        Choice("Update everything", "--update", description="Updates uv, Ollama and installed models. May take long."),
        Choice("Back", "back"),
    ])
    if action in (None, "back"):
        return 0
    return _run(["./start.sh", "setup", *([action] if action else [])])


def other_tools() -> int:
    import sys

    key = _select("Other tools", [
        *(Choice(f"{name:<22} {text}", name) for name, text in DESCRIPTIONS.items()), Choice("Back", "back")])
    if key in (None, "back"):
        return 0

    def check_options(value: str) -> list[str]:
        try:
            return shlex.split(value)
        except ValueError as error:
            raise ValueError(f"Could not read the options: {error}") from error

    options = _text("Options", "Enter for none, --help to list them", check_options)
    if options is None:
        return 0
    script = [str(COMMANDS[key])] if key in COMMANDS else ["-m", "pytest"]
    return _run([sys.executable, *script, *options])


def main(section: str = "menu") -> int:
    """Open one section, or the main menu until the user leaves it."""
    sections = {"run": run_experiment, "resume": resume_run, "results": view_results, "models": check_models,
                "setup": setup_computer, "tools": other_tools}
    if section != "menu":
        try:
            return sections[section]()
        except KeyboardInterrupt:
            return 130
    console.print(Panel.fit("[bold cyan]Energy Anomaly Detection[/bold cyan]\n"
                            "[dim]Results are saved in results/. Ctrl+C goes back.[/dim]", border_style="cyan"))
    while True:
        choice = _select("What would you like to do?", [
            Choice("Run an experiment", "run", description="Choose models, windows and buildings, then start."),
            Choice("Continue a stopped run", "resume", description="Pick up an unfinished run where it stopped."),
            Choice("View results", "results", description="Compare scores and see where the files are."),
            Choice("Check models", "models", description="Test models on a few windows before a long run."),
            Choice("Set up this computer", "setup", description="Check, install or update uv, Ollama, packages and models."),
            Choice("Other tools", "tools", description="Dataset, evaluation and test commands."),
            Choice("Exit", "exit"),
        ])
        if choice in (None, "exit"):
            return 0
        try:
            sections[choice]()
        except KeyboardInterrupt:
            pass  # Ctrl+C while something loads also goes back
        console.print()

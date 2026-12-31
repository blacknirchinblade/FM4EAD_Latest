"""Interactive terminal menu for running experiments and reading their results."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import fcntl
import json
import os
import re
import shlex
import shutil
import textwrap
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from typing import Any, Callable, Iterator

import questionary
import requests
from prompt_toolkit.layout import VSplit, Window
from prompt_toolkit.output import ColorDepth
from questionary import Choice, Separator
from questionary.prompts.common import InquirerControl
from rich.align import Align
from rich.console import Group
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from energy_anomaly_detection import about, palette
from energy_anomaly_detection.cli import COMMANDS, DESCRIPTIONS, PROJECT_ROOT, _open_menu, _run
from energy_anomaly_detection.utils import notify, tmux
from energy_anomaly_detection.utils.busy import working
from energy_anomaly_detection.utils.time_left import (
    anomalous_windows, format_duration, normal_sample_size,
)

DATA_PATH = PROJECT_ROOT / "data" / "final" / "train_features_cleaned.csv"
RESULTS_ROOT = PROJECT_ROOT / "results"
LAST_SETTINGS = RESULTS_ROOT / ".last_menu_settings.json"
LAST_RUN = RESULTS_ROOT / ".last_menu_run.json"
SKIPPED_OLLAMA = RESULTS_ROOT / ".skipped_ollama_version"
RUN_SCRIPT = "experiments/zero_shot_llm/run_all_buildings.sh"
CHECK_SCRIPT = "scripts/test_all_models.sh"
WINDOWS = (24, 48, 72)
MORE_WINDOWS = (6, 12, 96, 168)
MAX_WINDOW = 720
RETRY_WAIT = 5  # Seconds before a crashed run is started again
THINKING = {
    "both": "Off, then on, as two separate experiments. A model with one mode runs once.",
    "off": "Fast answers without reasoning. A model that always thinks still runs with thinking on.",
    "on": "The model reasons first. Much slower. A model that cannot think runs with thinking off.",
}
STYLE = questionary.Style([
    ("qmark", f"fg:{palette.ACCENT} bold"), ("question", "bold"), ("answer", f"fg:{palette.ACCENT}"),
    ("pointer", f"fg:{palette.ACCENT} bold"), ("highlighted", f"fg:{palette.ACCENT} bold"), ("selected", f"noreverse fg:{palette.GOOD}"),
    ("value", f"fg:{palette.VALUE} bold"), ("instruction", f"fg:{palette.QUIET}"), ("disabled", f"fg:{palette.QUIET} italic"),
    ("finished", f"fg:{palette.GOOD}"), ("stopped", f"fg:{palette.WARNING}"), ("running", f"fg:{palette.ACCENT}"), ("danger", f"fg:{palette.BAD}"),
])
PAGE_WIDTH, PAGE_HEIGHT = 72, 14  # The usual size of a menu, which is shown in the middle of the screen
console = palette.Console(indent=lambda: _margin() and _margin() + 1)  # Messages begin where the menus begin
# Both libraries draw the same colours, or leave them out together
COLOURS = {"color_depth": ColorDepth.TRUE_COLOR if console.color_system == "truecolor" else None}

STATE_COLOURS = {"running": "cyan", "finished": "green", "stopped": "yellow"}
PROMPT = "meter_indices_v2_types_time"  # The prompt that run_all_buildings.sh uses
OLD_RESULTS = "results/meter_indices_v1_explanations"  # The usual folder of the earlier prompt


@dataclass
class Settings:
    """Choices for one experiment, kept between menu sessions."""

    models: list[str] = field(default_factory=lambda: ["qwen3.8:latest"])
    windows: list[int] = field(default_factory=lambda: list(WINDOWS))
    thinking: str = "both"
    max_buildings: int | None = None
    buildings: list[int] = field(default_factory=list)
    normal_windows: str = "off"
    output_root: str = f"results/{PROMPT}"
    email: str = ""
    gpus: list[int] | None = None  # None: not chosen yet. Empty: one model after another, placed by Ollama
    seed: int | None = 42  # None continues experiments that were started without a seed


# Prompts. Each returns None when the user presses Ctrl+C, which means "go back".

def _margin(widest: int = 0) -> int:
    """Return the free columns left of a menu. The ``widest`` line is moved only as far as it still fits."""
    return max(0, min((console.width - PAGE_WIDTH) // 2, console.width - widest - 1))


def _place(content: Any) -> Any:
    """Put a table in the middle and text above the menu. Panels fill the width."""
    if isinstance(content, Table):
        return Align.center(content)
    return Padding(content, (0, 0, 0, _margin() and _margin() + 1)) if isinstance(content, Text) else content


class _Setting(Choice):
    """A setting with its present value, which is shown in its own colour."""

    NAME_WIDTH = 17

    def __init__(self, name: str, shown: str, value: str, **options: Any):
        super().__init__(f"{name:<{self.NAME_WIDTH}}{shown}", value, **options)


class Marked(Choice):
    """A choice that begins with a coloured word: the state of a run, or everything when it is dangerous."""

    def __init__(self, title: str, value: Any, mark: str, state: str = "", **options: Any):
        self.mark, self.marked = mark, len(state) or len(title)
        super().__init__(f"{state:<8}  {title}" if state else title, value, **options)


def run_choice(run: SavedRun, **options: Any) -> Choice:
    """Offer a saved run with its state in the colour that it has everywhere."""
    return Marked(run.label, run, run.state, run.state, **options)


class _Option(Choice):
    """A choice whose text is fitted to the terminal each time it is drawn, so resizing works."""

    def __init__(self, choice: Choice, label: str, key: str | None, indent: int, widest: int):
        self._label, self._text, self._indent, self.widest = label, choice.description, indent, widest
        self._name_width = len(label) - len(choice.title) + choice.NAME_WIDTH if isinstance(choice, _Setting) else None
        self._marked = (len(label) - len(choice.title), choice.marked, f"class:{choice.mark}") if isinstance(choice, Marked) else None
        super().__init__(label, choice.value, disabled=choice.disabled, checked=choice.checked, shortcut_key=key)

    @property
    def title(self) -> Any:
        room = max(20, console.width - _margin(self.widest) - self._indent - 1 - (len(f"-  ({self.disabled})") if self.disabled else 0))
        label = self._label if len(self._label) <= room else self._label[:room - 1] + "…"
        if self._marked:
            start, length, colour = self._marked
            rest = "class:disabled" if self.disabled else "class:text"
            return [(rest, label[:start]), (colour, label[start:start + length]), (rest, label[start + length:])]
        if self.disabled:
            return label
        if self._name_width:
            return [("class:text", label[:self._name_width]), ("class:value", label[self._name_width:])]
        return [("class:text", label)]

    @title.setter
    def title(self, value: Any) -> None:
        pass  # Built from the label above

    @property
    def description(self) -> str | None:
        room = console.width - _margin(self.widest) - 4
        return "\n   ".join(textwrap.wrap(self._text, max(20, min(room, 100)))) if self._text else None

    @description.setter
    def description(self, value: Any) -> None:
        pass


def _polish(control: InquirerControl) -> None:
    """Colour the chosen option and show its explanation below the list, without the word "Description"."""
    draw = control.text

    def drawn() -> list[tuple[str, str]]:
        tokens, chosen = [], False
        for style, text in draw():
            if text.startswith("  Description: "):
                style, text = "class:instruction", f"\n   {text.removeprefix('  Description: ')}"
            elif style == "class:pointer":
                chosen = True
            elif text == "\n":
                chosen = False
            elif chosen and style == "class:text":
                style = "class:highlighted"
            tokens.append((style, text))
        return tokens

    control.text = drawn


def _height(above: Callable[[], Any] | None) -> int:
    return len(console.render_lines(above(), console.options.update(height=None))) if above else 0


def _with_landing(content: Any, choices: int, gap: bool = False) -> Group:
    """Put the project name above ``content``, as large as the terminal allows with this many choices below."""
    taken = _height(lambda: content) + choices + 6 + gap  # The question, an empty line, the explanation of one choice and a free line
    return Group(*([Text()] if gap else []), about.landing(console, console.height - taken), content)


def _explain(choices: list, numbered: bool) -> list[Choice]:
    """Number the options. The explanation of the chosen one is shown below the list."""
    indent = 3 if numbered else 5
    labels: list[tuple[str | None, str]] = []
    for choice in choices:
        number = sum(key != "" for key, _ in labels) + 1
        if isinstance(choice, Separator):
            labels.append(("", ""))
            continue
        key = str(number) if numbered and number <= 9 else None
        labels.append((key, f"{f'{key}.' if key else '  '} {choice.title}" if numbered else choice.title))
    # A long setting is cut at the edge, so that the page stays in the middle whatever is chosen
    widest = max((indent + len(label) + (len(f"-  ({choice.disabled})") if getattr(choice, "disabled", None) else 0)
                  for choice, (_, label) in zip(choices, labels) if not isinstance(choice, _Setting)), default=0)
    return [choice if isinstance(choice, Separator) else _Option(choice, label, key, indent, widest)
            for choice, (key, label) in zip(choices, labels)]


_leave_answers = True  # Whether an answered question leaves a line with its answer


@contextmanager
def _without_answers() -> Iterator[None]:
    """Leave nothing behind from the questions asked here, because the screen that follows shows the answers."""
    global _leave_answers
    before, _leave_answers = _leave_answers, False
    try:
        yield
    finally:
        _leave_answers = before


def _ask(question: questionary.Question, above: Callable[[], Any] | None = None, keep: tuple = (), widest: int = 0,
         lines: int = 0) -> Any:
    """Ask in the middle with ``above`` shown over the question, and draw both again when the terminal is resized.

    A page of its own gives its number of ``lines``, and is also moved down when the terminal has room for that.
    ``above`` disappears with the question, so that going back does not show it twice. It stays after an answer in ``keep``.
    """
    app = question.application
    app.layout.container = VSplit([Window(width=lambda: _margin(widest)), app.layout.container])
    content = above

    def _page() -> Any:
        parts = [_place(content())] if content else []
        room = console.height - lines - _height(lambda: Group(*parts)) - 1
        return Group(*[Text()] * min((console.height - PAGE_HEIGHT) // 2, room), *parts)

    if lines:
        above = _page
    elif content:
        above = lambda: _place(content())  # noqa: E731
    # tmux copies the screen into its history when all of it is erased at once, so erase the first line on its own.
    # Save the cursor, erase this line, go one down, erase the rest and return.
    app.output.erase_down = lambda: app.output.write_raw("\x1b7\x1b[K\x1b[B\r\x1b[J\x1b8")
    if not _leave_answers:
        app.erase_when_done = True
    for window in app.layout.find_all_windows():
        if isinstance(window.content, InquirerControl):
            _polish(window.content)

    def redraw() -> None:
        # A terminal moves long lines when it is resized, so start again on an empty screen
        app.renderer.erase(leave_alternate_screen=False)
        app.output.cursor_goto(0, 0)
        app.output.erase_down()
        app.output.flush()
        if above:
            console.print(above())
        app._request_absolute_cursor_position()
        app._redraw()

    app._on_resize = redraw
    if above:
        console.print(above())
    try:
        answer = question.unsafe_ask()
    except KeyboardInterrupt:
        answer = None
    if above and (answer is None or answer not in keep):
        app.output.write_raw("\r")
        app.output.cursor_up(_height(above))
        app.output.erase_down()
        app.output.flush()
    return answer


def _fit(instruction: str, message: str) -> str:
    """Leave out the key help when it would wrap."""
    return instruction if len(message) + len(instruction) + 4 <= console.width - _margin() else " "


def _show_answer(message: str, answer: str) -> None:
    if _leave_answers:
        console.print(f"{'' if _margin() else ' '}[bold]{message}[/bold] [cyan]{answer}[/cyan]", highlight=False)


def _select(message: str, choices: list[Choice], default: Any = None, above: Callable[[], Any] | None = None,
            keep: tuple = (), page: bool = False) -> Any:
    shown = _explain(choices, numbered=True)
    answer = _ask(questionary.select(
        message, choices=shown, default=default, style=STYLE, qmark="", pointer="❯", **COLOURS,
        use_shortcuts=True, use_jk_keys=False, instruction=_fit("(↑↓ or number, Enter; Ctrl+C back)", message),
        erase_when_done=True), above, keep, shown[0].widest, len(shown) + 5 if page else 0)
    if answer is not None:
        _show_answer(message, next(" ".join(choice.title.split()) for choice in choices if choice.value is answer))
    return answer


def _tell(title: str, lines: list[str] | None = None) -> int:
    """Show a message on a page of its own until the user goes back."""
    _select(title, [Choice("Back", "back")], page=True,
            above=(lambda: Panel("\n".join(lines), border_style="cyan", padding=(0, 1))) if lines else None)
    return 0


def _checkbox(message: str, choices: list[Choice], show: Callable[[Any], str] = str, empty: bool = False) -> list | None:
    shown = _explain(choices, numbered=False)
    answer = _ask(questionary.checkbox(
        message, choices=shown, style=STYLE, qmark="", pointer="❯", **COLOURS,
        validate=lambda chosen: empty or bool(chosen) or "Choose at least one with Space",
        instruction=_fit("(Space ticks, a all, Enter accepts; Ctrl+C back)", message),
        erase_when_done=True), widest=shown[0].widest, lines=len(shown) + 5)
    if answer is not None:
        _show_answer(message, ", ".join(show(value) for value in answer if value != "type") or ("none" if empty else "typed below"))
    return answer


def _text(message: str, example: str, check: Callable[[str], Any], default: str = "", page: bool = False,
          above: Callable[[], Any] | None = None) -> Any:
    """Ask for typed input until ``check`` accepts it, and return what ``check`` returns."""
    def validate(value: str) -> bool | str:
        try:
            check(value)
        except ValueError as error:
            return str(error)
        return True

    value = _ask(questionary.text(message, default=default, instruction=f"({example}) ", validate=validate,
                                  style=STYLE, qmark="", **COLOURS), above, lines=3 if page else 0)
    return None if value is None else check(value)


# Checks for typed input. Each raises ValueError with a message for the user.

def check_model_name(value: str) -> str:
    name = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9][\w./-]*(:[\w.-]+)?", name):
        raise ValueError("Type an Ollama model name, such as gemma4:12b")
    return name if ":" in name else f"{name}:latest"


def check_model_names(value: str) -> list[str]:
    return [check_model_name(name) for name in re.split(r"[\s,]+", value.strip()) if name]


def check_window_sizes(value: str) -> list[int]:
    parts = [part for part in re.split(r"[\s,]+", value.strip().lower()) if part]
    sizes = [part.removesuffix("h") for part in parts]
    if not sizes or not all(size.isdecimal() and 2 <= int(size) <= MAX_WINDOW for size in sizes):
        raise ValueError(f"Type hours from 2 to {MAX_WINDOW}, such as 6 or 6, 96")
    return sorted({int(size) for size in sizes})


def check_optional_email(value: str) -> str:
    return check_email(value) if value.strip() else ""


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

@lru_cache(maxsize=1)
def read_labels() -> dict[int, Any] | None:
    """Return the hourly anomaly labels of every building, or None without a dataset."""
    if not DATA_PATH.is_file():
        return None
    import pandas as pd

    data = pd.read_csv(DATA_PATH, usecols=["building_id", "timestamp", "anomaly"])
    data = data.sort_values(["building_id", "timestamp"])
    return {int(building): labels.to_numpy() for building, labels in data.groupby("building_id")["anomaly"]}


def count_windows(sizes: list[int]) -> dict[int, dict[int, tuple[int, int]]] | None:
    """Return {window size: {building: (windows with anomalies, normal windows)}}."""
    labels = read_labels()
    if labels is None:
        return None
    counts = {}
    for size in sizes:
        flags = {building: anomalous_windows(values, size, size) for building, values in labels.items()}
        counts[size] = {building: (int(flag.sum()), int((~flag).sum())) for building, flag in flags.items()}
    return counts


def describe_leftover(sizes: list[int]) -> str:
    """Explain which window sizes end with a shorter window."""
    hours = max((len(values) for values in (read_labels() or {}).values()), default=0)
    return "; ".join(f"{size}h: the last window has only {hours % size} hours" for size in sizes if hours % size)


def installed_models() -> dict[str, float] | None:
    """Return installed Ollama models and their size in GB, or None when Ollama is not running."""
    from energy_anomaly_detection.models.ollama_models import get_ollama_base_url

    try:
        response = requests.get(get_ollama_base_url().replace("/generate", "/tags"), timeout=3)
        response.raise_for_status()
        return {model["name"]: model["size"] / 1e9 for model in response.json()["models"]}
    except (requests.RequestException, ValueError, KeyError):
        return None


def model_sizes() -> dict[str, float]:
    """Return known model sizes in GB, measured where installed."""
    from energy_anomaly_detection.models.api_models import APIModel

    return {**APIModel.OLLAMA_MODEL_SIZES_GB, **(installed_models() or {})}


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
            calls += anomalous + normal_sample_size(normal, settings.normal_windows)
    return calls * len(settings.models) * (2 if settings.thinking == "both" else 1)


# Run an experiment

def _seed(seed: int | None) -> str:
    return "none" if seed is None else str(seed)


def build_runs(settings: Settings) -> list[tuple[dict[str, str], list[str]]]:
    """Return the environment settings and command for each model."""
    runs = []
    for model in settings.models:
        env = {"THINKING": settings.thinking, "NORMAL_WINDOWS": settings.normal_windows,
               "OUTPUT_ROOT": settings.output_root, "SEED": _seed(settings.seed)}
        if settings.email or "ALERT_EMAIL" in notify.read_settings():
            env["ALERT_EMAIL"] = settings.email  # Empty turns off an address saved in .env
        if settings.buildings:
            env["BUILDINGS"] = ",".join(map(str, settings.buildings))
        command = [f"./{RUN_SCRIPT}", model, " ".join(map(str, settings.windows))]
        if settings.max_buildings and not settings.buildings:
            command.append(str(settings.max_buildings))
        runs.append((env, command))
    return runs


def show_command(env: dict[str, str], command: list[str]) -> str:
    return " ".join([*(f"{key}={shlex.quote(value)}" for key, value in env.items()), shlex.join(command)])


def read_settings(saved: Any) -> Settings | None:
    """Return saved settings, or None when they are damaged."""
    try:
        settings = Settings(**saved)
        # The file can be edited by hand, so apply the same checks as typed input
        settings.models = [check_model_name(model) for model in settings.models]
        settings.output_root = check_folder(settings.output_root)
        if settings.output_root == OLD_RESULTS:
            settings.output_root = Settings().output_root
        if settings.normal_windows not in ("off", "all"):
            settings.normal_windows = check_normal_windows(settings.normal_windows)
        settings.email = check_optional_email(settings.email)
        settings.windows = check_window_sizes(" ".join(map(str, settings.windows)))
        valid = bool(settings.models) and (settings.seed is None or isinstance(settings.seed, int))
        valid = valid and (settings.gpus is None or all(isinstance(gpu, int) for gpu in settings.gpus))
        return settings if valid and settings.thinking in THINKING else None
    except (ValueError, TypeError, AttributeError):
        return None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def load_settings() -> Settings:
    return read_settings(_read_json(LAST_SETTINGS)) or Settings()


def save_settings(settings: Settings) -> None:
    LAST_SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    LAST_SETTINGS.write_text(json.dumps(asdict(settings), indent=2))


# The last run. While it runs, its file is locked; the lock ends even if the computer restarts.

def save_last_run(settings: Settings, finished: bool) -> None:
    LAST_RUN.parent.mkdir(parents=True, exist_ok=True)
    LAST_RUN.write_text(json.dumps({"settings": asdict(settings), "finished": finished,
                                    "saved": f"{datetime.now():%a %d %b %H:%M}"}, indent=2))


def stopped_run() -> tuple[Settings, str] | None:
    """Return the settings and start time of the last run, when it stopped before the end."""
    saved = _read_json(LAST_RUN)
    if not isinstance(saved, dict) or saved.get("finished") or _is_locked(LAST_RUN):
        return None
    settings = saved.get("settings")
    settings = read_settings({"seed": None, **settings} if isinstance(settings, dict) else None)
    return (settings, str(saved.get("saved", ""))) if settings else None


def ollama_folder() -> Path:
    """Return an existing folder on the disk where Ollama keeps its models."""
    for folder in (os.environ.get("OLLAMA_MODELS"), "/usr/share/ollama/.ollama/models", Path.home() / ".ollama" / "models"):
        try:
            if folder and Path(folder).is_dir():
                return Path(folder)
        except OSError:  # Not readable for this user
            pass
    return Path("/")


def free_gb(folder: Path) -> float:
    return shutil.disk_usage(folder).free / 1e9


def describe_disk() -> str:
    models, results = free_gb(ollama_folder()), free_gb(PROJECT_ROOT)
    return f"{models:,.0f} GB" if round(models) == round(results) else f"{models:,.0f} GB models, {results:,.0f} GB results"


MODEL_EXAMPLES = """[dim]One model[/dim]        gemma4:12b
[dim]Several models[/dim]   gemma4:12b, qwen3.6:27b, llama3.1:8b
[dim]No version[/dim]       gemma4   [dim](the same as gemma4:latest)[/dim]

Separate names with commas or spaces. They run one after another.
Find names at [bold]ollama.com/library[/bold]. Missing models are downloaded."""


def correct_names(models: list[str]) -> list[str] | None:
    """Look up models that are not installed, and ask again for each one that does not exist."""
    from energy_anomaly_detection.models import model_names

    installed = installed_models() or {}
    correct: list[str] = []
    unknown: list[str] = []
    waiting = list(models)
    while waiting:
        model = waiting.pop(0)
        if model in installed:
            correct.append(model)
            continue
        with working(f"Looking up {model}", console):
            found = model_names.exists(model)
            similar = model_names.suggest(model, installed) if found is False else []
        if found is not False:
            correct.append(model)
            if found is None:
                unknown.append(model)
            continue
        answer = _select(f"Ollama has no model named {model}. Which one did you mean?", [
            *(Choice(name, name, description="Installed." if name in installed else "Downloaded when the run starts.") for name in similar),
            Choice("Type it again", "type", description="Names are listed at ollama.com/library."),
            Choice("Leave it out", "skip", description="The other models are kept."),
        ], page=True)
        if answer is None:
            return None
        if answer == "type":
            typed = _text(f"Correct name for {model}", "such as gemma4:12b", check_model_name, default=model, page=True)
            if typed is None:
                return None
            waiting.insert(0, typed)
        elif answer != "skip":
            correct.append(answer)
    if unknown:
        console.print(f"[yellow]Could not be looked up, so check the spelling: {', '.join(unknown)}[/yellow]")
    return list(dict.fromkeys(correct))


def choose_models(current: list[str]) -> list[str] | None:
    from energy_anomaly_detection.models.api_models import APIModel

    installed = installed_models()
    sizes = APIModel.OLLAMA_MODEL_SIZES_GB
    listed = list(dict.fromkeys([*APIModel.OLLAMA_ALL_MODELS, *current, *(installed or {})]))
    listed.sort(key=lambda model: model not in (installed or {}))  # Installed first, otherwise in the same order
    if installed is None:
        console.print("[yellow]Ollama is not running, so installed models are not marked. It starts with the run.[/yellow]")
    choices = [Choice("Type model names", "type", description="One or several, such as gemma4:12b, qwen3.6:27b.")]
    for model in listed:
        size = (installed or {}).get(model, sizes.get(model))
        size_text = f"{size:.1f} GB" if size else "size unknown"
        thinking = ("no thinking" if model in APIModel.OLLAMA_NO_THINKING
                    else "always thinks" if model in APIModel.OLLAMA_ALWAYS_THINKING
                    else "can think" if model in sizes else "")
        state = "" if installed is None else "installed" if model in installed else "to download"
        choices.append(Choice(f"{model:<24} {size_text:>12}  {state:<11}  {thinking}".rstrip(), model, checked=model in current))
    chosen = _checkbox("Models to run", choices)
    if chosen and "type" in chosen:
        chosen.remove("type")
        typed = _text("Model names", "Enter accepts; empty to skip", check_model_names, page=True, above=lambda: Panel(
            MODEL_EXAMPLES, title="[bold]How to type models[/bold]", title_align="left", border_style="cyan"))
        if typed is None:
            return None
        typed = correct_names(typed)
        if typed is None:
            return None
        chosen = list(dict.fromkeys([*chosen, *typed]))
    return chosen


def choose_windows(current: list[int]) -> list[int] | None:
    sizes = sorted({*WINDOWS, *MORE_WINDOWS, *current})
    chosen = _checkbox("Window sizes", [
        *(Choice(f"{size} hours", size, checked=size in current,
                 description=f"The model reads {size} hourly readings at a time.") for size in sizes),
        Choice("Type other sizes", "type", description=f"Tick this to enter any number of hours from 2 to {MAX_WINDOW}."),
    ])
    if chosen and "type" in chosen:
        chosen.remove("type")
        typed = _text("Window sizes in hours", "for example 36, or 36, 120; empty to skip",
                      lambda value: check_window_sizes(value) if value.strip() else [], page=True)
        if typed is None:
            return None
        chosen = sorted({*chosen, *typed})
    return chosen


def choose_email(current: str) -> str | None:
    """Ask for an optional address, and for a sending account the first time."""
    address = _text("Email address", "for example you@example.com; leave empty for no emails", check_optional_email, current,
                    page=True)
    if address and "SMTP_HOST" not in notify.read_settings() and not set_up_sender(address):
        console.print("Without a sending account no email can be sent, so alerts stay off.")
        return ""
    return address


def choose_buildings(settings: Settings, known: list[int] | None) -> None:
    total = len(known) if known else None
    kind = _select("Buildings", [
        Choice(f"All{f' {total}' if total else ''} buildings", "all", description="The full experiment."),
        Choice("The first few", "first", description="Good for a trial. You type how many."),
        Choice("Chosen IDs", "ids", description="You type building IDs, such as 1, 18."),
    ], page=True)
    if kind == "all":
        settings.max_buildings, settings.buildings = None, []
    elif kind == "first":
        number = _text("How many buildings?", f"1 to {total}" if total else "for example 2",
                       lambda value: check_building_count(value, total), str(settings.max_buildings or 2), page=True)
        if number:
            settings.max_buildings, settings.buildings = number, []
    elif kind == "ids":
        some = f"for example {', '.join(map(str, known[:3]))}" if known else "for example 1, 18"
        ids = _text("Building IDs", some, lambda value: check_building_ids(value, set(known) if known else None),
                    ", ".join(map(str, settings.buildings)), page=True)
        if ids:
            settings.max_buildings, settings.buildings = None, ids


def choose_normal_windows(current: str) -> str | None:
    kind = _select("Test windows without labeled anomalies?", [
        Choice("Off", "off", description="Fastest. False alarms in normal windows are not measured."),
        Choice("A number or percentage per building", "sample",
               description="Measures false alarms on a fixed random sample. You type 10 or 10%."),
        Choice("All", "all", description="Measures every normal window. About ten times more model calls."),
    ], page=True)
    if kind != "sample":
        return kind
    return _text("How many per building?", "10 for ten windows, 10% for a tenth", check_normal_windows,
                 current if current not in ("off", "all") else "10", page=True)


def edit_setting(settings: Settings, name: str, known: list[int] | None) -> None:
    """Change one setting; going back keeps the old value."""
    if name == "models":
        settings.models = choose_models(settings.models) or settings.models
    elif name == "windows":
        settings.windows = choose_windows(settings.windows) or settings.windows
    elif name == "thinking":
        choices = [Choice(mode.capitalize(), mode, description=text) for mode, text in THINKING.items()]
        settings.thinking = _select("Thinking mode", choices, settings.thinking, page=True) or settings.thinking
    elif name == "buildings":
        choose_buildings(settings, known)
    elif name == "normal":
        settings.normal_windows = choose_normal_windows(settings.normal_windows) or settings.normal_windows
    elif name == "gpus":
        from energy_anomaly_detection import gpus

        chosen = gpus.choose_gpus(settings.gpus)
        settings.gpus = settings.gpus if chosen is None else chosen
    elif name == "folder":
        folder = _text("Results folder", "inside the project, or a full path", check_folder, settings.output_root, page=True)
        settings.output_root = folder or settings.output_root
    elif name == "email":
        address = choose_email(settings.email)
        settings.email = settings.email if address is None else address


def describe_buildings(settings: Settings, known: list[int] | None) -> str:
    if settings.buildings:
        return "IDs " + ", ".join(map(str, settings.buildings))
    if settings.max_buildings:
        return f"first {settings.max_buildings}"
    return f"all {len(known)}" if known else "all"


def estimate_time(settings: Settings, counts: dict) -> str:
    """Estimate from the measured speed of earlier runs with the same model, window and thinking mode."""
    speeds = {}
    for run in reversed(all_runs()):  # Newest last, so it wins
        speed = seconds_per_call(run)
        if speed:
            config = run.config
            speeds[config["model"], config["window_size"], config.get("thinking_mode", "default")] = speed
    seconds = 0.0
    for model in settings.models:
        for size in settings.windows:
            for mode in ("off", "on") if settings.thinking == "both" else (settings.thinking,):
                if (model, size, mode) not in speeds:
                    return "not known yet; shown during the run"
                one = Settings([model], [size], mode, settings.max_buildings, settings.buildings, settings.normal_windows)
                seconds += speeds[model, size, mode] * count_calls(one, counts)
    return f"about {format_duration(seconds)}, from the speed of earlier runs"


def confirm_run(settings: Settings, counts: dict | None, known: list[int] | None) -> str | None:
    """Show the whole plan and return ``start``, ``trial`` or None."""
    from energy_anomaly_detection.models.api_models import APIModel

    summary = Table.grid(padding=(0, 3))
    summary.add_column(style="dim", no_wrap=True)
    summary.add_column()
    summary.add_row("Models", ", ".join(settings.models))
    summary.add_row("Windows", ", ".join(map(str, settings.windows)) + " hours")
    if leftover := describe_leftover(settings.windows):
        summary.add_row("", f"[dim]{leftover}[/dim]")
    summary.add_row("Thinking", settings.thinking)
    summary.add_row("Buildings", describe_buildings(settings, known))
    summary.add_row("Normal windows", settings.normal_windows)
    from energy_anomaly_detection import gpus

    if chosen := gpus.chosen_gpus(settings) if settings.gpus else []:
        jobs, large = gpus.plan_jobs(settings, chosen, model_sizes())
        summary.add_row("GPUs", f"{gpus.describe(settings)}; {len(jobs)} jobs in the queue")
        if large:
            summary.add_row("", f"[yellow]Too large for one GPU, run afterwards: {', '.join(job.model for job in large)}[/yellow]")
    if counts:
        calls = count_calls(settings, counts)
        note = " (fewer if a model has one thinking mode)" if settings.thinking == "both" else ""
        summary.add_row("Model calls", f"{calls:,}{note}")
        shared = " on one GPU" if len(chosen) > 1 else ""
        summary.add_row("Expected time", (estimate := estimate_time(settings, counts)) + (shared if estimate.startswith("about") else ""))
    installed = installed_models()
    if installed is not None:
        missing = [model for model in settings.models if model not in installed]
        if missing:
            sizes = [APIModel.OLLAMA_MODEL_SIZES_GB.get(model) for model in missing]
            total = f", {sum(sizes):.0f} GB" if all(sizes) else ""
            summary.add_row("To download", f"{', '.join(missing)}{total}")
            needed, free = sum(size or 0 for size in sizes), free_gb(ollama_folder())
            summary.add_row("Free disk", f"{free:,.0f} GB" if needed + 5 < free else
                            f"[red]{free:,.0f} GB, which is not enough for these models[/red]")
    summary.add_row("Email alert", settings.email or "off")
    summary.add_row("Results", f"{settings.output_root}/ with {', '.join(f'ws{size}' for size in settings.windows)}")
    notes = [Panel(summary, title="[bold]Ready to run[/bold]", title_align="left", border_style="cyan", padding=(0, 1)),
             "[dim]Ctrl+C stops the run. Finished buildings are saved, and it can be continued later.[/dim]"]
    if tmux.inside():
        notes.append("[green]Closing the terminal is safe:[/green] the run goes on. Return with ./start.sh")
    else:
        notes.append("[yellow]Closing this terminal also stops the run, because tmux is not used here.[/yellow]")
    choices = [Choice("Start", "start", description="Runs everything shown above.")]
    if len(settings.buildings) != 1 and settings.max_buildings != 1:
        choices.append(Choice("Try 1 building first", "trial",
                              description="A short check of every model and window size. Its results are kept for the full run."))
    choices += [Choice("Show the commands", "commands", description="To copy them, or to run without this menu."),
                Choice("Change settings", "change")]
    answer = _select("Start?", choices, above=lambda: Group(notes[0], *(_place(Text.from_markup(note)) for note in notes[1:])), keep=("start", "trial", "commands"))
    while answer == "commands":
        for env, command in build_runs(settings):
            console.print(show_command(env, command), highlight=False, markup=False, soft_wrap=True)
        answer = _select("Start?", choices)
    return answer if answer in ("start", "trial") else None


def try_one_building(settings: Settings) -> int:
    """Run the first building with every chosen setting, then offer the full run."""
    trial = replace(settings, buildings=settings.buildings[:1], max_buildings=None if settings.buildings else 1)
    code = start_runs(trial, remember=False)
    if code:
        return code
    with working("Averaging scores", console):
        scored = [(run, read_scores(run), count_failures(run)) for run in runs_of(settings) if run.done]
    if _select("The trial finished. Start the full run now?", [
        Choice("Start the full run", True, description="The tested building is not repeated."),
        Choice("Not now", False),
    ], above=lambda: results_table(scored)):
        return start_runs(settings)
    return 0


def start_runs(settings: Settings, remember: bool = True) -> int:
    """Run every model in turn. A remembered run is offered again if it stops before the end."""
    with tmux.window_role("running"):
        return _start_runs(settings, remember)


def _start_runs(settings: Settings, remember: bool) -> int:
    code = _start_and_check(settings, remember)
    if remember and code != 130 and (failed := redoable_runs(runs_of(settings))):
        offer_to_redo(failed)
    return code


def _start_and_check(settings: Settings, remember: bool) -> int:
    from energy_anomaly_detection import result_check, run_queue

    if not remember:
        return _run_models(settings)
    save_last_run(settings, finished=False)
    with open(LAST_RUN) as lock, ExitStack() as ending:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            ending.enter_context(run_queue.owned())
        except BlockingIOError:
            pass  # Another menu is running an experiment; its own folder locks prevent mix-ups
        code = _run_models(settings)
        while code != 130 and result_check.ask_to_repeat(result_check.check_results(runs_of(settings))):
            code = _run_models(settings)
        save_last_run(settings, finished=code == 0)
    return code


def _run_models(settings: Settings) -> int:
    from energy_anomaly_detection import gpus, run_queue

    failed: list[str] = []
    waiting = list(settings.models)
    if settings.gpus and (chosen := gpus.chosen_gpus(settings)):
        code = 0
        while code != 130 and run_queue.staying(waiting):  # Again when a model that was left out came back
            code, broken, later, waiting = gpus.run_on_gpus(replace(settings, models=waiting), chosen)
            failed += broken
            if code != 130:
                code = _run_in_turn(settings, later, failed)
                waiting += later
    else:
        if installed_models() is not None:  # Otherwise Ollama starts with the first run
            gpus.download(run_queue.staying(waiting), gpus.service_address())
        code = _run_in_turn(settings, waiting, failed)
    if code == 130:
        console.print("Choose [bold]Continue a stopped run[/bold] to go on later. Finished buildings are saved.")
        return 130
    if failed:
        console.print(f"[red]Did not finish: {', '.join(failed)}.[/red] Choose [bold]Continue a stopped run[/bold] to try again.")
    if away := [model for model in settings.models if model in run_queue.skipped()]:
        console.print(f"Left out on this computer: {', '.join(away)}")
    console.print(f"Results: [bold]{settings.output_root}/[/bold]")
    return 1 if failed else 0


def _run_in_turn(settings: Settings, waiting: list[str], failed: list[str]) -> int:
    """Run the models one after another. Those that are left out stay in ``waiting``."""
    from energy_anomaly_detection import cleanup, run_queue

    number = 0
    while left := run_queue.staying(waiting):  # Read again each time, because it can change during the run
        model = left[0]
        waiting.remove(model)
        run_queue.mark_started(model)
        number += 1
        [(env, command)] = build_runs(replace(settings, models=[model]))
        code = _run(command, env={**os.environ, **env, "RUN_POSITION": f"model {number} of {number + len(left) - 1}"})
        cleanup.free_gpu([model])
        if code == 130:
            return 130
        if code:
            failed.append(model)
    return 0


def _name_models(models: list[str]) -> str:
    return (f"{len(models)} models: " if len(models) > 3 else "") + ", ".join(models)


def run_experiment(settings: Settings | None = None) -> int:
    from energy_anomaly_detection import gpus

    own = settings is None  # Not the settings of an earlier experiment
    settings = settings or load_settings()
    with working("Reading the dataset", console):
        labels = read_labels()
        several = len(gpus.list_gpus()) > 1
    known = sorted(labels) if labels else None
    if not known:
        console.print(f"[yellow]Dataset not found:[/yellow] {DATA_PATH.relative_to(PROJECT_ROOT)}. Copy it there before you start.")
    focus = "start"
    while True:
        counts = count_windows(settings.windows)
        calls = f"up to {count_calls(settings, counts):,} model calls" if counts else "dataset missing"
        with _without_answers():
            focus = _select("Set up the experiment", [
                _Setting("Start", calls, "start", disabled=None if counts else "dataset missing",
                         description="Shows a summary first. Nothing runs until you confirm."),
                _Setting("Models", _name_models(settings.models), "models",
                         description="Tick models or type a name. Missing ones are downloaded."),
                _Setting("Window sizes", f"{', '.join(map(str, settings.windows))} hours", "windows",
                         description="How many hours the model sees at once. Tick sizes or type your own, such as 6 or 96."),
                _Setting("Thinking", settings.thinking, "thinking",
                         description="Whether the model reasons before it answers."),
                _Setting("Buildings", describe_buildings(settings, known), "buildings",
                         description="All buildings, the first few, or IDs that you type."),
                _Setting("Normal windows", settings.normal_windows, "normal",
                         description="Also test windows without anomalies, to measure false alarms."),
                *([_Setting("GPUs", gpus.describe(settings), "gpus",
                            description="Run one model on each GPU at the same time, or one after another.")] if several else []),
                _Setting("Results folder", settings.output_root, "folder",
                         description="Where results are saved, with one subfolder per window size."),
                _Setting("Email alert", settings.email or "off", "email",
                         description="Optional. Type an address to hear when a model finishes or a run fails."),
                Choice("Back", "back"),
            ], focus if counts or focus != "start" else "models", page=True)
        if focus in (None, "back"):
            return 0
        if focus == "start" and several and settings.gpus is None:
            with _without_answers():
                edit_setting(settings, "gpus", known)
            if settings.gpus is None:
                continue
        if focus != "start":
            with _without_answers():
                edit_setting(settings, focus, known)
            if own:
                save_settings(settings)
            continue
        models = correct_names(settings.models)  # Also saved names from an earlier session
        if not models:
            focus = "models"
            continue
        settings.models = models
        if answer := confirm_run(settings, counts, known):
            from energy_anomaly_detection import cleanup, computer_check, run_queue

            if not cleanup.prepare_start(settings) or not computer_check.before_start():
                continue
            if not _is_locked(LAST_RUN):
                run_queue.leave_out([])  # Everything that was chosen now runs
            save_settings(settings)
            return try_one_building(settings) if answer == "trial" else start_runs(settings)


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
    def state(self) -> str:
        return "running" if self.running else "finished" if self.finished else "stopped"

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
    return _is_locked(folder / ".run.lock")


def _is_locked(path: Path) -> bool:
    try:
        with open(path) as lock:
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
            children[:] = [child for child in children if not child.startswith(".")]  # Such as replaced results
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
    with working("Reading saved results", console):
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
        "--seed": _seed(config.get("seed")),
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


def describe_plan(settings: Settings) -> str:
    return (f"{', '.join(settings.models)}; {', '.join(map(str, settings.windows))}h; thinking {settings.thinking}; "
            f"buildings: {describe_buildings(settings, None)}")


def runs_of(settings: Settings) -> list[SavedRun]:
    """Return the saved experiments that these settings start or continue."""
    root = (PROJECT_ROOT / settings.output_root).resolve()
    return [run for run in find_runs(root) if run.config.get("model") in settings.models
            and run.config["window_size"] in settings.windows and run.config.get("prompt_profile", PROMPT) == PROMPT]


def offer_ollama_update() -> None:
    """Update Ollama when the menu opens, so that no experiment has to stop for it later."""
    from energy_anomaly_detection import cleanup
    from energy_anomaly_detection.models import ollama_version

    if any(run.running for run in all_runs()):
        return  # The update restarts Ollama
    with working("Looking for a newer Ollama", console):
        found = ollama_version.newer_version()
        in_use = cleanup.loaded_models() if found else {}
    if not found:
        return
    installed, latest = found
    if SKIPPED_OLLAMA.is_file() and SKIPPED_OLLAMA.read_text().strip() == latest:
        return
    note = f" Ollama is in use now ({', '.join(in_use)}), and the update interrupts that." if in_use else ""
    answer = _select(f"Ollama {latest} is available. This computer has {installed}. Update now?", [
        Choice("Yes, update it", "yes", description=f"Needs your sudo password. Models stay installed.{note}"),
        Choice("Not now", "later", description="Asks again when the menu opens next time."),
        Choice("Skip this version", "skip", description="Asks again only for a newer one."),
    ], "later" if in_use else "yes", page=True)
    if answer == "yes":
        _run(["bash", str(ollama_version.SETUP), "--update-ollama"])
    elif answer == "skip":
        SKIPPED_OLLAMA.parent.mkdir(parents=True, exist_ok=True)
        SKIPPED_OLLAMA.write_text(latest)


def offer_to_continue() -> None:
    """At the start, ask about a run that stopped before the end."""
    from energy_anomaly_detection import run_queue

    stopped = stopped_run()
    if not stopped:
        return
    settings, started = stopped
    runs = [run for run in runs_of(settings) if not run.running]
    facts = Table.grid(padding=(0, 2))
    facts.add_column(style="dim", no_wrap=True)
    facts.add_column(overflow="fold")
    facts.add_row("Models", ", ".join(settings.models))
    if away := [model for model in settings.models if model in run_queue.left_out()]:
        facts.add_row("Left out here", ", ".join(away))
    facts.add_row("Windows", ", ".join(map(str, settings.windows)) + " hours")
    facts.add_row("Buildings", describe_buildings(settings, None))
    facts.add_row("Last saved", started)
    finished = sum(run.finished for run in runs)
    partial = [run for run in runs if not run.finished]
    facts.add_row("Progress", f"{finished} runs finished, {len(partial)} partly done")
    for run in partial[:2]:
        facts.add_row("", f"{run.config['model']}, {run.config['window_size']}h, thinking "
                          f"{run.config.get('thinking_mode', 'default')}: {run.progress} buildings")
    tips = ["Finished buildings are kept; only the interrupted one starts again."]
    if not shutil.which("tmux"):
        tips.append("Install tmux with ./start.sh setup, so closing the terminal cannot stop a run.")
    more = ["Models and window sizes that never started are run too.",
            "If a model failed to answer, test it first with Check models."]
    if partial:
        more.append(f"Why it stopped: see *_main.log in {short_path(partial[0].folder)}")

    def box() -> Panel:
        shown = tips + (more if console.height >= 32 else [])
        return Panel(Group(facts, *(Text(f"Tip: {tip}", "dim", overflow="fold") for tip in shown)),
                     title="[bold]Your previous run stopped before the end[/bold]", title_align="left",
                     border_style="yellow", padding=(0, 1))

    answer = _select("Continue the previous run?", [
        Choice("Yes, continue it", "yes", description="Runs only what is still missing."),
        Choice("Change GPUs or models first", "change", description="Then runs what is still missing."),
        Choice("Start it again from the beginning", "fresh",
               description="You choose whether the old results are kept or deleted."),
        Choice("Not now", "later", description="Asks again next time. It also stays under Continue a stopped run."),
        Choice("No, and do not ask again", "never", description="Its saved results are kept."),
    ], above=lambda: _with_landing(box(), 5))
    if answer == "yes":
        start_runs(settings)
    elif answer == "change":
        continue_with_changes(settings)
    elif answer == "fresh":
        from energy_anomaly_detection import cleanup

        if cleanup.prepare_start(settings, ask=False):
            start_runs(settings)
    elif answer == "never":
        save_last_run(settings, finished=True)


def continue_with_changes(settings: Settings) -> int:
    """Continue the last run with other GPUs, models or window sizes. What decides the results stays the same."""
    from energy_anomaly_detection import computer_check, gpus, run_queue

    settings = replace(settings)
    with working("Reading the dataset", console):
        several = len(gpus.list_gpus()) > 1
    skipped = run_queue.left_out()
    focus: str | None = "start"
    while True:
        models = [model for model in settings.models if model not in skipped]
        with _without_answers():
            focus = _select("Continue with changes", [
                _Setting("Start", "runs what is still missing", "start", disabled=None if models else "no model",
                         description="Thinking, buildings, seed and prompt stay the same, so all results can be compared."),
                _Setting("Models", _name_models(models), "models",
                         description="Tick more models, or remove some that run on another computer. Saved results stay."),
                _Setting("Window sizes", f"{', '.join(map(str, settings.windows))} hours", "windows",
                         description="Saved results of removed sizes stay."),
                *([_Setting("GPUs", gpus.describe(settings), "gpus", description="Use another GPU, or more or fewer of them.")] if several else []),
                _Setting("Email alert", settings.email or "off", "email", description="Who hears when a model finishes or a run fails."),
                Choice("Back", "back"),
            ], focus if models or focus != "start" else "models", page=True)
        if focus in (None, "back"):
            return 0
        if focus == "models":
            with _without_answers():
                chosen = correct_names(choose_models(models) or models)
            if chosen:  # Removed models stay in the plan, so that results from another computer can fill their place
                settings.models = list(dict.fromkeys([*settings.models, *chosen]))
                skipped = set(settings.models) - set(chosen)
        elif focus != "start":
            with _without_answers():
                edit_setting(settings, focus, None)
        elif computer_check.before_start():
            run_queue.leave_out(skipped)
            return start_runs(settings)


def run_again_after_crash(command: list[str], env: dict[str, str], log: Path, attempts: int = 3) -> int:
    """Run ``command``, which resumes, and start it again after a crash, like run_all_buildings.sh does."""
    for attempt in range(1, attempts + 1):
        code = _run(command, env=env)
        if code in (0, 2, 130) or attempt == attempts:  # Finished, wrong options or Ctrl+C
            break
        with open(log, "a") as file:
            file.write(f"{datetime.now():%F %T}  {command[command.index('--model') + 1]}  "
                       f"attempt {attempt} ended with code {code}\n")
        console.print(f"[yellow]Stopped unexpectedly. Starting again (attempt {attempt + 1} of {attempts}); "
                      "finished buildings are kept.[/yellow]")
        with working("Starting again in a moment", console):
            time.sleep(RETRY_WAIT)
    return code


def redoable_runs(runs: list[SavedRun]) -> list[tuple[SavedRun, int]]:
    """Return the runs that have failed windows and are not running, with the number of failed windows."""
    from energy_anomaly_detection.evaluation.advanced_metrics import METRICS_VERSION

    with working("Looking for failed windows", console):
        found = [(run, count_failures(run)) for run in runs
                 if not run.running and run.config.get("metrics_version") == METRICS_VERSION]
    return [(run, failed) for run, failed in found if failed]


def redo_runs(runs: list[SavedRun]) -> int:
    """Ask the models again for the failed windows of these runs, then show how many are left."""
    from energy_anomaly_detection import cleanup

    email = load_settings().email
    before = sum(map(count_failures, runs))
    worst = 0
    with tmux.window_role("running"):
        for number, run in enumerate(runs, 1):
            env = {**os.environ, "ALERT_EMAIL": email, "RUN_POSITION": f"redo {number} of {len(runs)}"}
            code = run_again_after_crash([*resume_command(run), "--redo-failed"], env, run.folder.parent.parent / "restarts.log")
            cleanup.free_gpu([run.config["model"]])
            if code == 130:
                console.print("Stopped. Finished buildings are saved; choose [bold]Redo failed windows[/bold] to go on.")
                return 130
            worst = worst or code
    left = sum(map(count_failures, runs))
    console.print(f"[bold]{before - left:,} of {before:,} failed windows now have an answer.[/bold]"
                  + (f" {left:,} still failed." if left else ""))
    if left:
        console.print("[dim]The seed is the same, so a window that failed twice will probably fail again: "
                      "the model cannot answer it, and that is a result too.[/dim]")
    return worst


def offer_to_redo(failed: list[tuple[SavedRun, int]]) -> int:
    """After an experiment, ask whether to try its failed windows again."""
    total = sum(count for _, count in failed)
    answer = _select(f"{total:,} windows failed. Ask the models again for only these?", [
        Choice("Yes, redo the failed windows", True,
               description="Good answers are kept and not asked again. Scores are calculated again."),
        Choice("Not now", False, description="Later: Redo failed windows in the main menu. Failed windows count as nothing found."),
    ])
    return redo_runs([run for run, _ in failed]) if answer else 0


def redo_failed() -> int:
    """Choose finished or stopped runs and redo only their failed windows."""
    failed = redoable_runs(all_runs())
    if not failed:
        console.print("[green]✓[/green] No failed windows in the saved results.")
        return 0
    choices = [Choice(f"{run.label}  {count:,} failed", run, description=f"Saved in {short_path(run.folder)}")
               for run, count in failed]
    if len(failed) > 1:
        total = sum(count for _, count in failed)
        choices.insert(0, Choice(f"All of them: {total:,} failed windows in {len(failed)} runs", "all",
                                 description="One run after another."))
    chosen = _select("Redo the failed windows of which run?", [*choices, Choice("Back", "back")], above=lambda: Text(
        "Only failed windows are asked again, with the same seed. Good answers are reused and the scores are "
        "calculated again. The old files are kept in the folder interrupted.", "dim"))
    if chosen != "all" and not isinstance(chosen, SavedRun):
        return 0
    from energy_anomaly_detection import computer_check

    if not computer_check.before_start():
        return 0
    return redo_runs([run for run, _ in failed] if chosen == "all" else [chosen])


def resume_run() -> int:
    from energy_anomaly_detection.evaluation.advanced_metrics import METRICS_VERSION

    choices = []
    if stopped := stopped_run():
        choices.append(Choice("Everything left of the last run", "last",
                              description=f"{describe_plan(stopped[0])}. Includes models that never started."))
        choices.append(Choice("Everything left, with other GPUs or models", "change", description="Change them first, then continue."))
    runs = all_runs()
    for run in runs:
        if run.finished:
            continue
        reason = None
        if run.running:
            reason = "running now"
        elif run.config.get("metrics_version") != METRICS_VERSION:
            reason = "older metric definitions; run ./start.sh evaluate first"
        folder = short_path(run.folder)
        choices.append(run_choice(run, disabled=reason, description=f"Saved in {folder}"))
    if failed := redoable_runs(runs):
        choices.append(Choice(f"Redo failed windows ({sum(count for _, count in failed):,})", "redo",
                              description="Ask again only for windows without a usable answer."))
    if not choices:
        console.print("No unfinished runs were found.")
        return 0
    if all(choice.disabled for choice in choices):
        for choice in choices:
            console.print(Text.assemble("  ", *((text, STATE_COLOURS.get(style.removeprefix("class:"), "dim")) for style, text in _explain([choice], False)[0].title),
                                        "" if choice.disabled == "running now" else f"  {choice.disabled}"))
        console.print("None of these can be continued now.", highlight=False)
        return 0
    run = _select("Continue which run?", [*choices, Choice("Back", "back")], page=True)
    if run == "redo":
        return redo_failed()
    if run == "change":
        return continue_with_changes(stopped[0])
    if run != "last" and not isinstance(run, SavedRun):
        return 0
    from energy_anomaly_detection import computer_check

    if not computer_check.before_start():
        return 0
    if run == "last":
        return start_runs(stopped[0])
    command = resume_command(run)
    console.print(shlex.join(command), style="dim", highlight=False, markup=False, soft_wrap=True)
    email = load_settings().email
    with tmux.window_role("running"):
        code = run_again_after_crash(command, {**os.environ, "ALERT_EMAIL": email}, run.folder.parent.parent / "restarts.log")
    from energy_anomaly_detection import cleanup

    cleanup.free_gpu([run.config["model"]])
    if email and code != 130:
        ending = "" if code == 0 else " did not finish"
        notify.send(f"{run.config['model']}, {run.config['window_size']}h{ending}", "" if code == 0 else "Continue it with: ./start.sh resume", email,
                    status="failed" if code else "finished", results=(run.folder.parent.parent, run.config["model"]))
    return code


def find_studies() -> list[tuple[Settings, set[str]]]:
    """Group comparable experiments that this menu can extend, newest first, with their models."""
    from energy_anomaly_detection.evaluation.advanced_metrics import METRICS_VERSION

    groups: dict[tuple, list[SavedRun]] = {}
    for run in all_runs():
        config = run.config
        size = config["window_size"]
        fits = (
            run.folder.parent.name == f"ws{size}" and config.get("stride", size) == size
            and config.get("provider") == "ollama" and config.get("prompt_profile") == PROMPT
            and config.get("explanation_needed") and not config.get("features") and not config.get("max_windows")
            and config.get("time_range", "all") == "all" and config.get("thinking_mode") in ("off", "on")
            and not any((config.get("temporal_filter") or {}).get(key) for key in ("last_months", "last_percent"))
            and config.get("metrics_version") == METRICS_VERSION
        )
        if fits:
            key = (run.folder.parent.parent, config.get("buildings"), config.get("max_buildings"),
                   config.get("normal_windows", "off"), config.get("seed"))
            groups.setdefault(key, []).append(run)
    studies = []
    for (root, buildings, max_buildings, normal, seed), runs in groups.items():
        modes = {run.config["thinking_mode"] for run in runs}
        settings = Settings(
            windows=sorted({run.config["window_size"] for run in runs}), thinking="both" if len(modes) == 2 else modes.pop(),
            max_buildings=None if buildings else max_buildings,
            buildings=[int(part) for part in buildings.split(",")] if buildings else [],
            normal_windows=normal, output_root=short_path(root), email=load_settings().email, seed=seed)
        studies.append((settings, {run.config["model"] for run in runs}))
    return studies


def add_model() -> int:
    """Run more models with exactly the settings of an earlier experiment."""
    studies = find_studies()
    if not studies:
        console.print("No earlier experiment was found that models can be added to. Choose Run an experiment first.")
        return 0
    choices = []
    for settings, models in studies:
        title = (f"{len(models)} model{'s' if len(models) > 1 else ''}, {', '.join(map(str, settings.windows))}h, "
                 f"buildings: {describe_buildings(settings, None)}, thinking {settings.thinking}, "
                 f"normal windows {settings.normal_windows}")
        choices.append(Choice(title, (settings, models),
                              description=f"{settings.output_root}: {', '.join(sorted(models))}"))
    chosen = _select("Add models to which experiment?", [*choices, Choice("Back", "back")], page=True)
    if not isinstance(chosen, tuple):
        return 0
    settings, done = chosen
    console.print(f"[dim]Already there: {', '.join(sorted(done))}. Choosing one of these again only finishes what is missing.[/dim]")
    models = choose_models([])
    if not models:
        return 0
    settings.models = models
    return run_experiment(settings)


def read_scores(run: SavedRun) -> dict[str, float | None]:
    """Average the saved scores over finished buildings where the model was called."""
    summaries = notify.scored_buildings(run.folder)

    def mean(key: str) -> float | None:
        values = [summary[key] for summary in summaries if summary.get(key) is not None]
        return fmean(values) if values else None

    return {"F1": mean("overall_f1"), "Precision": mean("overall_precision"), "Recall": mean("overall_recall"),
            "Range F1": mean("overall_range_f_score"), "False alarms": mean("false_alarm_rate")}


def count_failures(run: SavedRun) -> int:
    """Count windows whose answers failed; they are scored as if nothing was flagged."""
    return sum(building.get("total_errors") or 0 for building in notify.scored_buildings(run.folder))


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
        ("building_<ID>/predictions_detailed.csv", "Every hour: reading, true label, predicted label, reason."),
        ("building_<ID>/windows.csv", "Every window: answered or failed, scores, time and tokens."),
        ("building_<ID>/failed_windows.txt", "Why windows failed, with the model's text. Only if any failed."),
        ("building_<ID>/llm_interactions.jsonl", "Full prompts and model answers, also the rejected ones."),
    ):
        files.add_row(name, purpose)
    console.print(files)
    if not run.finished:
        console.print("[dim]The first two files are complete only when the run finishes.[/dim]")


def read_summaries(run: SavedRun) -> list[dict]:
    return [json.loads(path.read_text()) for path in run.folder.glob("building_*/building_summary.json")]


def seconds_per_call(run: SavedRun) -> float | None:
    summaries = read_summaries(run)
    calls = sum(summary.get("total_llm_calls", 0) for summary in summaries)
    return sum(summary.get("total_processing_time", 0) for summary in summaries) / calls if calls else None


def results_table(scored: list[tuple[SavedRun, dict, int]]) -> Table:
    """Show as many scores as the terminal has room for. The best F1 of each window size is green, as on the dashboard."""
    width = console.width
    names = ["F1", "Precision", "Recall", *(["Range F1", "False alarms"] if width >= 120 else [])] if width >= 90 else ["F1"]
    hidden = len(names) < 5
    table = Table(title="Mean over buildings", title_justify="left", title_style="bold", header_style="dim", box=None, padding=(0, 2, 0, 0),
                  caption=("Make the terminal wider to see more scores. " if hidden else "")
                  + "Compare runs with the same buildings and window size.", caption_justify="left", caption_style="dim")
    table.add_column("Model", overflow="fold", min_width=12)
    for name in ("Window", "Thinking", *(["Prompt"] if width >= 140 else [])):
        table.add_column(name, no_wrap=True)
    for name in ("Buildings", *names, "Failed"):
        table.add_column(name, justify="right", no_wrap=True)
    for run, scores, failed in scored:
        config = run.config
        profile = config.get("prompt_profile", "standard")
        prompt = config.get("prompt_technique", "base") if profile == "standard" else "meter only"
        colour = STATE_COLOURS[run.state]
        best = max((other["F1"] or 0 for run_, other, _ in scored if run_.config["window_size"] == config["window_size"]), default=0)
        table.add_row(config["model"], f"{config['window_size']}h", config.get("thinking_mode", "default"),
                      *([prompt] if width >= 140 else []), f"[{colour}]{run.progress}{'' if run.finished else f' {run.state}'}[/{colour}]",
                      *("-" if scores[name] is None else f"[bold green]{scores[name]:.4f}[/bold green]" if name == "F1" and scores[name] == best > 0
                        else f"{scores[name]:.4f}" for name in names),
                      Text(f"{failed:,}", "red" if failed else ""))
    return table


def view_results() -> int:
    runs = [run for run in all_runs() if run.done]
    if not runs:
        console.print("No results yet. They are saved in [bold]results/[/bold] once a building finishes.")
        return 0
    with working("Averaging scores", console):
        scored = [(run, read_scores(run), count_failures(run)) for run in runs]
    scored.sort(key=lambda item: (item[0].config["window_size"], not item[0].finished, -(item[1]["F1"] or 0)))
    choices = [run_choice(run, description=short_path(run.folder)) for run, _, _ in scored]
    above: Callable[[], Any] | None = lambda: results_table(scored)
    while True:
        run = _select("Show the files of a run", [
            Choice("Back", "back"),
            Choice("Check all saved results", "check", description="Recalculates every score from the saved model answers."),
            *choices], above=above)
        if run == "check":
            from energy_anomaly_detection import result_check

            if result_check.ask_to_repeat(result_check.check_results(runs)):
                console.print("Choose [bold]Continue a stopped run[/bold] to run them again.")
            return 0
        if not isinstance(run, SavedRun):
            return 0
        show_run(run)
        above = None


# Checks and other tools

def check_models() -> int:
    models = choose_models(load_settings().models)
    if not models:
        return 0
    console.print("Each model answers a few windows. Results go to [bold]results/model_tests/[/bold].")
    return _run([f"./{CHECK_SCRIPT}", *models])


def setup_computer() -> int:
    action = _select("Set up this computer", [
        Choice("Check the CPU for errors", "cpu", description="Tests every core. Those that fail are not used until the next test, because they crash runs or save wrong numbers."),
        Choice("Check only", "--check", description="Lists what is installed or missing. Changes nothing."),
        Choice("Install what is missing", "", description="Skips what is installed and asks before each install."),
        Choice("Update everything", "--update", description="Updates uv, Ollama and installed models. May take long."),
        Choice("Back", "back"),
    ], page=True)
    if action in (None, "back"):
        return 0
    if action == "cpu":
        from energy_anomaly_detection import computer_check

        return computer_check.main()
    return _run(["./start.sh", "setup", *([action] if action else [])])


SENDER = ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD")


def save_alert_settings(values: dict[str, str]) -> None:
    """Write alert settings to the private .env file and keep its other lines."""
    from dotenv import set_key, unset_key

    notify.ENV_FILE.touch(mode=0o600)
    notify.ENV_FILE.chmod(0o600)
    for name, value in values.items():
        if value:
            set_key(notify.ENV_FILE, name, value)
        elif name in notify.dotenv_values(notify.ENV_FILE):
            unset_key(notify.ENV_FILE, name)


def check_email(value: str) -> str:
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value.strip()):
        raise ValueError("Type an email address, such as name@example.com")
    return value.strip()


def check_host(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9.-]+", value.strip()):
        raise ValueError("Type a mail server, such as smtp.gmail.com")
    return value.strip()


def check_port(value: str) -> str:
    if not value.strip().isdecimal() or not 1 <= int(value) <= 65535:
        raise ValueError("Type a port number, usually 587 or 465")
    return value.strip()


def set_up_sender(address: str) -> bool:
    """Ask for the mail account that sends alerts, and check it with a test email."""
    console.print(Panel(
        "An email needs an account to send it from. You enter it once, here in the terminal.\n"
        "It is saved only in [bold].env[/bold] on this computer; Git ignores that file.\n\n"
        "[bold]Example[/bold]\n"
        "  Send alerts to    you@example.com          who receives them\n"
        "  Sending account   my.lab.alerts@gmail.com  who sends them; can be the same address\n"
        "  Password          abcd efgh ijkl mnop      a Gmail app password, 16 letters",
        title="[bold]Sending account[/bold]", title_align="left", border_style="cyan", padding=(1, 2)))
    provider = _select("Which mail service sends the alerts?", [
        Choice("Gmail", "gmail", description="Recommended. Needs an app password, which takes about 2 minutes to create."),
        Choice("Another mail server", "other", description="For example your institute's. Ask its IT team for the server and port."),
        Choice("Cancel", "cancel"),
    ])
    if provider == "gmail":
        console.print("\n  1. Turn on 2-Step Verification: [bold]myaccount.google.com/security[/bold]\n"
                      "  2. Create an app password:      [bold]myaccount.google.com/apppasswords[/bold]\n"
                      "  3. Copy its 16 letters and paste them below. Your normal Gmail password does not work.\n")
        host, port = "smtp.gmail.com", "587"
    elif provider == "other":
        host = _text("Mail server", "for example smtp.example.com", check_host)
        port = host and _text("Port", "usually 587, or 465", check_port, "587")
        if not port:
            return False
    else:
        return False
    user = _text("Sending account", "press Enter to use the same address, or change it", check_email, address)
    password = user and _ask(questionary.password("Password (hidden while you type or paste)", style=STYLE, qmark="", **COLOURS))
    if not password:
        return False
    if provider == "gmail":
        password = "".join(password.split())  # Google shows it in groups of four
    saved = notify.dotenv_values(notify.ENV_FILE)
    before = {name: saved.get(name) or "" for name in SENDER}
    save_alert_settings({"SMTP_HOST": host, "SMTP_PORT": port, "SMTP_USER": user, "SMTP_PASSWORD": password})
    if send_test(address):
        return True
    save_alert_settings(before)
    console.print("The account was not saved. Check the account and password, then try again.")
    return False


def send_test(address: str) -> bool:
    with working("Sending a test email", console):
        outcome = notify.send("Email alerts work", "You get an email when a model finishes or a run fails, and a regular status while something runs.", address,
                              status="test")
    console.print(f"[green]✓[/green] Test email sent to {address}" if outcome == "sent"
                  else f"[red]✗ Test email not sent:[/red] {outcome}")
    return outcome == "sent"


def alerts() -> int:
    settings = load_settings()
    ready = "SMTP_HOST" in notify.read_settings()
    hours = notify.status_hours()
    every = f"every {hours:g} hours" if hours else "off"
    choice = _select("Email alerts", [
        Choice(f"Address          {settings.email or 'off'}", "address",
               description="Who is told when a model finishes or a run fails. Empty means no emails."),
        Choice(f"Status email     {every}", "hours", disabled=None if settings.email else "no address yet",
               description="Regular email while something runs: progress, scores, time left and problems."),
        Choice("Send a test email", "test", disabled=None if settings.email and ready else "no address yet"),
        Choice("Change the sending account", "sender", disabled=None if settings.email else "no address yet"),
        Choice("Remove address and account", "remove", description="Also deletes the saved mail password."),
        Choice("Back", "back"),
    ], page=True)
    if choice == "address":
        address = choose_email(settings.email)
        settings.email = settings.email if address is None else address
        save_settings(settings)
        console.print(f"Email alerts: {settings.email or 'off'}")
    elif choice == "hours":
        chosen = _select("How often, while something runs?", [
            *(Choice(f"Every {number} hours", str(number)) for number in (3, 6, 12, 24)), Choice("Never", "0")],
            f"{hours:g}" if hours in (0, 3, 6, 12, 24) else None, page=True)
        if chosen is not None:
            save_alert_settings({"ALERT_HOURS": chosen})
            console.print("Status email: " + (f"every {chosen} hours" if chosen != "0" else "off") + ". It applies to the next window size or run.")
    elif choice == "test":
        send_test(settings.email)
    elif choice == "sender":
        set_up_sender(settings.email)
    elif choice == "remove":
        settings.email = ""
        save_settings(settings)
        save_alert_settings(dict.fromkeys(("ALERT_EMAIL", "ALERT_HOURS", *SENDER), ""))
        console.print("Email alerts are off, and the saved account was deleted.")
    return 0


def other_tools() -> int:
    import sys

    key = _select("Other tools", [
        *(Choice(f"{name:<22} {text}", name) for name, text in DESCRIPTIONS.items()), Choice("Back", "back")], page=True)
    if key in (None, "back"):
        return 0

    def check_options(value: str) -> list[str]:
        try:
            return shlex.split(value)
        except ValueError as error:
            raise ValueError(f"Could not read the options: {error}") from error

    options = _text("Options", "Enter for none, --help to list them", check_options, page=True)
    if options is None:
        return 0
    script = [str(COMMANDS[key])] if key in COMMANDS else ["-m", "pytest"]
    return _run([sys.executable, *script, *options])


def main(section: str = "menu") -> int:
    """Open one section, or the main menu until the user leaves it."""
    sections = {"run": run_experiment, "resume": resume_run, "redo": redo_failed, "results": view_results, "models": check_models,
                "setup": setup_computer, "tools": other_tools, "progress": open_dashboard, "dashboard": open_dashboard,
                "add": add_model, "alerts": alerts, "clean": clean_up, "stop": stop_running, "queue": edit_queue, "import": import_results}
    if section != "menu":
        try:
            return sections[section]()
        except KeyboardInterrupt:
            return 130
    with tmux.window_role("menu"):
        return main_menu(sections)


def main_menu(sections: dict[str, Any]) -> int:
    try:
        offer_ollama_update()
    except KeyboardInterrupt:
        pass
    try:
        offer_to_continue()
    except KeyboardInterrupt:
        pass
    returned = False
    while True:
        status = read_status()
        watch = [Choice("Watch the running experiment", "watch", description="Go to its window. This menu stays open.")] \
            if tmux.find_window("running") else []
        if _is_locked(LAST_RUN):
            watch.append(Choice("Edit the queue", "queue", description="Leave out waiting models, for example because they run on another computer."))
        gap = [Separator(" ")] if console.height >= 30 else []  # Between experiments, results and this computer
        choices = [
            *watch,
            Choice("Run an experiment", "run", description="Choose models, windows and buildings, then start."),
            Choice("Continue a stopped run", "resume", description="Go on where it stopped. Finished buildings are kept."),
            Choice("Redo failed windows", "redo", description="Ask again only for windows without a usable answer. Good answers are kept."),
            Choice("Add a model to an earlier experiment", "add",
                   description="Uses the same settings and folder, so all models can be compared."),
            *gap,
            Choice("Dashboard", "dashboard", description="Full screen: progress, time left, best scores and the GPU, live."),
            Choice("View results", "results", description="Compare scores and see where the files are."),
            Choice("Add results from another computer", "import", description="Checks a copied results folder and shows it together with the results here."),
            *gap,
            Choice("Check models", "models", description="Test models on a few windows before a long run."),
            Choice("Stop or clean up", "clean", description="Stop a run, free the GPU, delete old results, or close tmux."),
            Choice("Email alerts", "alerts", description="Optional email when a model finishes or a run fails."),
            Choice("Set up this computer", "setup", description="Check, install or update uv, Ollama, tmux and models."),
            Choice("Other tools", "tools", description="Dataset, evaluation and test commands."),
            Choice("Exit", "exit"),
        ]
        with _without_answers():
            choice = _select("What would you like to do?", choices, above=lambda: _with_landing(status, len(choices), gap=returned))
        if choice in (None, "exit"):
            return 0
        try:
            if choice == "dashboard":
                open_dashboard(in_menu=True)
            elif choice == "watch":
                tmux.show_window("running")
            else:
                sections[choice]()
        except KeyboardInterrupt:
            pass  # Ctrl+C while something loads also goes back
        returned = True


def clean_up() -> int:
    from energy_anomaly_detection import cleanup

    return cleanup.main()


def stop_running() -> int:
    from energy_anomaly_detection import cleanup

    return cleanup.stop_runs()


def edit_queue() -> int:
    from energy_anomaly_detection import run_queue

    return run_queue.edit()


def import_results() -> int:
    from energy_anomaly_detection import add_results

    return add_results.main()


def open_dashboard(in_menu: bool = False) -> int:
    from energy_anomaly_detection import dashboard

    with tmux.window_role("dashboard"):
        while (section := dashboard.show()) == "queue":
            edit_queue()
    if section is None or (in_menu and section == "menu"):
        return 0
    # Opened outside tmux, a run started from here must still survive a closed terminal
    return _open_menu(section)


def read_status() -> Panel:
    """Summarize what is running, what stopped and whether this computer is ready."""
    runs = all_runs()
    facts = Table.grid(padding=(0, 2))
    facts.add_column(style="dim", no_wrap=True)
    facts.add_column(overflow="fold")
    for run in runs:
        if run.running:
            facts.add_row("Running", f"[cyan]{run.config.get('model')}, {run.config['window_size']}h, {run.progress} buildings[/cyan]")
    stopped = sum(not run.finished and not run.running for run in runs)
    if stopped or stopped_run():
        facts.add_row("Stopped", f"[yellow]{max(stopped, 1)} can be continued[/yellow]")
    facts.add_row("Results", f"{sum(run.finished for run in runs)} finished, in results/")
    installed = installed_models()
    facts.add_row("Ready", ", ".join((
        "dataset found" if DATA_PATH.is_file() else "[red]dataset missing[/red]",
        "Ollama starts with a run" if installed is None else f"{len(installed)} models installed",
        f"{describe_disk()} free")))
    return Panel(facts, title="[bold]Status[/bold]", title_align="left", border_style="cyan", padding=(0, 1))

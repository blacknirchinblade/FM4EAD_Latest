"""Friendly command dispatcher for project workflows."""

from __future__ import annotations
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import argparse
import difflib
import logging
import signal
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

from rich.table import Table

from energy_anomaly_detection import about, palette
from energy_anomaly_detection.utils import cpu_guard

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = PROJECT_ROOT / "experiments" / "zero_shot_llm"
COMMANDS = {
    "experiment run": EXPERIMENTS / "run_all_buildings.py",
    "experiment screen": EXPERIMENTS / "run_model_screening.py",
    "experiment ablation": EXPERIMENTS / "run_ablation_study.py",
    "experiment single": EXPERIMENTS / "run_single_building.py",
    "experiment validate": EXPERIMENTS / "validate_setup.py",
    "evaluate": PROJECT_ROOT / "scripts" / "recalculate_metrics.py",
    "data validate": PROJECT_ROOT / "scripts" / "dataset" / "validate_data.py",
    "data build": PROJECT_ROOT / "scripts" / "dataset" / "build_dataset.py",
    "data split": PROJECT_ROOT / "scripts" / "dataset" / "split_dataset.py",
}
DESCRIPTIONS = {
    "experiment run": "Run zero shot inference across buildings",
    "experiment screen": "Screen configured LLMs on a small evaluation",
    "experiment ablation": "Run zero shot feature ablation",
    "experiment single": "Run inference for one building",
    "experiment validate": "Check data, dependencies, Ollama, and prompts",
    "evaluate": "Recalculate metrics for saved experiment results",
    "data validate": "Validate source and prepared dataset files",
    "data build": "Build the cleaned project dataset",
    "data split": "Create train and evaluation data splits",
    "test": "Run the project test suite",
}
MENU_SECTIONS = {
    "run": "Set up and start an experiment",
    "resume": "Continue a stopped run",
    "redo": "Ask again only for the windows that failed",
    "dashboard": "Live full-screen view of runs, scores and the GPU",
    "results": "Compare scores and find the result files",
    "add": "Add a model to an earlier experiment",
    "queue": "Choose which waiting models still run here",
    "import": "Add results from another computer",
    "stop": "Stop the running experiment, after asking",
    "clean": "Stop, free the GPU, delete old results or close tmux",
    "alerts": "Set up emails",
}
IN_TMUX = ("menu", "run", "resume", "redo", "add")  # These can start an experiment
console = palette.Console()
error_console = palette.Console(stderr=True)


def _show_commands() -> None:
    table = Table(title="Energy Anomaly Workflows", show_header=True, header_style="bold cyan")
    table.add_column("Command", style="green", no_wrap=True)
    table.add_column("Purpose")
    for command, description in DESCRIPTIONS.items():
        table.add_row(command, description)
    console.print(table)
    console.print("\nPass runner options after [bold]--[/bold], for example:")
    console.print("  [dim]./start.sh experiment run -- --model llama3:8b --max-buildings 2[/dim]")
    console.print("  [dim]./start.sh --debug experiment validate -- --quick[/dim]")


def _open_menu(section: str) -> int:
    """Open the interactive menu, which needs a real terminal."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        error_console.print("The menu needs an interactive terminal. Run [bold]./start.sh --help[/bold] for commands.")
        return 2
    if section in IN_TMUX:
        from energy_anomaly_detection.utils import tmux

        code = tmux.open_session(section)
        if code is not None:
            return code
    from energy_anomaly_detection import menu

    return menu.main(section)


def _show_help() -> None:
    def show(title: str, rows: dict[str, str]) -> None:
        table = Table.grid(padding=(0, 3))
        table.add_column(style="green", no_wrap=True, min_width=20)
        table.add_column()
        for name, text in rows.items():
            table.add_row(f"  {name}", text)
        console.print(f"\n[bold]{title}[/bold]")
        console.print(table)

    console.print(f"[bold cyan]{about.NAME}[/bold cyan]  [bold]{about.FULL_NAME}[/bold]\n"
                  f"[dim]{about.LAB}; {', '.join(about.AUTHORS)}[/dim]\n\nUsage: ./start.sh \\[command]")
    show("Start here", {"(no command)": "Open the menu, or return to it. Runs continue when the terminal closes",
                        "setup": "Install or check everything this computer needs", **MENU_SECTIONS})
    show("Without the menu, options go after --", {**DESCRIPTIONS, "commands": "Examples of these commands"})
    console.print("\n[bold]Terminal session[/bold] [dim](tmux)[/dim]\n"
                  "  Ctrl+B then D leaves it running; ./start.sh returns to it.\n"
                  "  The mouse wheel scrolls, dragging copies, and Shift+drag uses your terminal's own copy.\n"
                  "  ENERGY_NO_TMUX=1 ./start.sh opens the menu without it.", highlight=False)


def _suggest(word: str) -> str:
    known = ["menu", "setup", "progress", "commands", "experiment", "data", *MENU_SECTIONS, *DESCRIPTIONS]
    close = difflib.get_close_matches(word.strip(), known, n=1)
    return f"Did you mean: ./start.sh {close[0]}" if close else "See: ./start.sh --help"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="./start.sh",
        description="Run zero shot energy time series anomaly detection workflows.",
    )
    parser.add_argument("--debug", action="store_true", help="Print dispatcher diagnostics and command details.")
    parser.add_argument("workflow", nargs="?", help="experiment, evaluate, data, test, commands, or exec")
    parser.add_argument("action", nargs="?", help="Workflow action (run, screen, ablation, single, validate, build, split)")
    return parser


def _run(command: Sequence[str], cwd: Path = PROJECT_ROOT, *, debug: bool = False,
         env: dict[str, str] | None = None, watch: bool = False) -> int:
    if debug:
        console.print(f"[dim]cwd: {cwd}[/dim]")
        console.print(f"[dim]exec: {shlex.join(map(str, command))}[/dim]")
    started = time.monotonic()
    try:
        if watch:
            code = cpu_guard.run_watched(command, cwd=cwd, env=env)
        else:
            code = subprocess.run(command, cwd=cwd, check=False, env=env).returncode
    except FileNotFoundError as exc:
        error_console.print(f"[bold red]Command could not start:[/bold red] {exc}")
        return 127
    except KeyboardInterrupt:
        error_console.print("\n[yellow]Interrupted.[/yellow]")
        return 130

    elapsed = time.monotonic() - started
    if code == 0:
        console.print(f"[green] Completed[/green] [dim]({elapsed:.1f}s)[/dim]")
    elif code == 130:
        error_console.print("[yellow]Stopped.[/yellow]")
    elif code < 0:
        signal_number = -code
        try:
            signal_name = signal.Signals(signal_number).name
        except ValueError:
            signal_name = f"signal {signal_number}"
        error_console.print(
            f"[bold red]Workflow terminated by {signal_name} ({signal_number})[/bold red] "
            f"[dim]after {elapsed:.1f}s. Check the runner log and system journal for native crash details.[/dim]"
        )
    else:
        error_console.print(
            f"[bold red]Workflow exited with status {code}[/bold red] "
            f"[dim]after {elapsed:.1f}s; use --debug for the dispatched command[/dim]"
        )
    return code


def main(argv: Sequence[str] | None = None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    cpu_guard.apply_limit()
    parser = _parser()
    if not values and sys.stdin.isatty() and sys.stdout.isatty():
        return _open_menu("menu")
    if not values or values in (["--help"], ["-h"], ["help"]):
        _show_help()
        return 0

    debug = "--debug" in values
    values = [value for value in values if value != "--debug"]
    if debug:
        logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if values and values[0] == "commands":
        _show_commands()
        return 0
    if values and values[0] == "notify":
        from energy_anomaly_detection.utils.notify import main as notify

        return notify([value for value in values[1:] if value != "--"])
    if values and values[0] in ("menu", "progress", *MENU_SECTIONS):
        if len(values) > 1:
            parser.error(f"`{values[0]}` opens the interactive menu and takes no options; "
                         "use `experiment run -- [options]` instead")
        return _open_menu(values[0])

    if "--" in values:
        separator = values.index("--")
        prefix, args = values[:separator], values[separator + 1 :]
    else:
        prefix, args = values, []
    parsed, unknown = parser.parse_known_args(prefix)
    args = [*unknown, *args]

    if parsed.workflow == "experiment":
        key = f"experiment {parsed.action or ''}"
    elif parsed.workflow == "data":
        key = f"data {parsed.action or ''}"
    else:
        key = parsed.workflow or ""

    if parsed.workflow == "test":
        return _run([sys.executable, "-m", "pytest", *args], debug=debug)
    if parsed.workflow == "exec":
        if not args:
            parser.error("exec requires a command after --")
        return _run(args, debug=debug)
    if parsed.workflow == "train":
        parser.error("this project uses zero shot LLM inference and has no training workflow")

    script = COMMANDS.get(key)
    if script is None:
        error_console.print(f"[red]Unknown command:[/red] {key.strip()}\n{_suggest(key)}", highlight=False)
        return 2
    if not script.is_file():
        error_console.print(f"[bold red]Workflow script is missing:[/bold red] {script.relative_to(PROJECT_ROOT)}")
        return 2
    watch = key == "experiment run" and not {"-h", "--help"} & set(args)
    if watch:
        try:
            cpu_guard.before_run()
        except KeyboardInterrupt:
            return 130
    return _run([sys.executable, str(script), *args], debug=debug, watch=watch)


if __name__ == "__main__":
    raise SystemExit(main())

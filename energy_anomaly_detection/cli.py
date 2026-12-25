"""Friendly command dispatcher for project workflows."""

from __future__ import annotations
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import argparse
import logging
import signal
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = PROJECT_ROOT / "experiments" / "zero_shot_llm"
COMMANDS = {
    "experiment run": EXPERIMENTS / "run_all_buildings.py",
    "experiment screen": EXPERIMENTS / "run_model_screening.py",
    "experiment ablation": EXPERIMENTS / "run_ablation_study.py",
    "experiment single": EXPERIMENTS / "run_single_building.py",
    "experiment validate": EXPERIMENTS / "validate_setup.py",
    "evaluate": PROJECT_ROOT / "scripts" / "recalculate_vus_metrics.py",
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
console = Console()
error_console = Console(stderr=True)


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
    from energy_anomaly_detection import menu

    return menu.main(section)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="energy-anomaly",
        description="Run zero shot energy time series anomaly detection workflows.",
        epilog="Run without arguments, or with `menu`, for the interactive menu. Shortcuts: `run`, `add`, `resume`, `progress`, `results`, `alerts`. "
               "Use `commands` to browse workflows.",
    )
    parser.add_argument("--debug", action="store_true", help="Print dispatcher diagnostics and command details.")
    parser.add_argument("workflow", nargs="?", help="experiment, evaluate, data, test, commands, or exec")
    parser.add_argument("action", nargs="?", help="Workflow action (run, screen, ablation, single, validate, build, split)")
    return parser


def _run(command: Sequence[str], cwd: Path = PROJECT_ROOT, *, debug: bool = False,
         env: dict[str, str] | None = None) -> int:
    if debug:
        console.print(f"[dim]cwd: {cwd}[/dim]")
        console.print(f"[dim]exec: {shlex.join(map(str, command))}[/dim]")
    started = time.monotonic()
    try:
        result = subprocess.run(command, cwd=cwd, check=False, env=env)
    except FileNotFoundError as exc:
        error_console.print(f"[bold red]Command could not start:[/bold red] {exc}")
        return 127
    except KeyboardInterrupt:
        error_console.print("\n[yellow]Interrupted.[/yellow]")
        return 130

    elapsed = time.monotonic() - started
    if result.returncode == 0:
        console.print(f"[green] Completed[/green] [dim]({elapsed:.1f}s)[/dim]")
    elif result.returncode == 130:
        error_console.print("[yellow]Stopped.[/yellow]")
    elif result.returncode < 0:
        signal_number = -result.returncode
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
            f"[bold red]Workflow exited with status {result.returncode}[/bold red] "
            f"[dim]after {elapsed:.1f}s; use --debug for the dispatched command[/dim]"
        )
    return result.returncode


def main(argv: Sequence[str] | None = None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    if not values and sys.stdin.isatty() and sys.stdout.isatty():
        return _open_menu("menu")
    if not values or values == ["--help"] or values == ["-h"]:
        parser.print_help()
        console.print("\nRun [bold]commands[/bold] to see workflow descriptions.")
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
    if values and values[0] in ("menu", "run", "add", "resume", "results", "progress", "alerts"):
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
        parser.error(f"unknown workflow/action: {key!r}; run `energy-anomaly commands` for help")
    if not script.is_file():
        error_console.print(f"[bold red]Workflow script is missing:[/bold red] {script.relative_to(PROJECT_ROOT)}")
        return 2
    return _run([sys.executable, str(script), *args], debug=debug)


if __name__ == "__main__":
    raise SystemExit(main())

"""Unified command line entry point for project workflows."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = PROJECT_ROOT / "experiments" / "01_llm_experiments"

COMMANDS = {
    "experiment run": EXPERIMENTS / "run_all_buildings_test.py",
    "experiment screen": EXPERIMENTS / "run_model_screening.py",
    "experiment ablation": EXPERIMENTS / "run_ablation_study.py",
    "experiment single": EXPERIMENTS / "single_building_test.py",
    "evaluate": PROJECT_ROOT / "scripts" / "recalculate_vus_metrics.py",
    "data validate": PROJECT_ROOT / "scripts" / "data_preparation" / "validate_data.py",
    "data build": PROJECT_ROOT / "new_data" / "create_dataset.py",
    "data split": PROJECT_ROOT / "new_data" / "create_splits.py",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="energy-anomaly",
        description="Run energy time-series anomaly detection workflows.",
        epilog=(
            "Examples: experiment run -- --model llama3:8b; "
            "experiment screen -- --quick; evaluate -- --help; test"
        ),
    )
    parser.add_argument(
        "workflow",
        nargs="?",
        choices=("experiment", "evaluate", "data", "test", "train", "exec"),
        help="Workflow to run. Arguments after `--` are passed through to its existing script.",
    )
    parser.add_argument("action", nargs="?", help="Workflow action, such as run, screen, or validate.")
    return parser


def _run(command: Sequence[str], cwd: Path = PROJECT_ROOT) -> int:
    result = subprocess.run(command, cwd=cwd, check=False)
    return result.returncode


def main(argv: Sequence[str] | None = None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    if not values or values[0] in {"-h", "--help"}:
        parser.print_help()
        return 0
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

    if parsed.workflow == "train":
        parser.error(
            "this repository has no model-training pipeline; it evaluates LLM anomaly "
            "detection and provides data preparation and evaluation workflows"
        )
    if parsed.workflow == "test":
        return _run([sys.executable, "-m", "pytest", *args])
    if parsed.workflow == "exec":
        if not args:
            parser.error("exec requires a command after --")
        return _run(args)

    script = COMMANDS.get(key)
    if script is None:
        parser.error(f"unknown workflow/action: {key!r}")
    if not script.is_file():
        parser.error(f"workflow script is missing: {script.relative_to(PROJECT_ROOT)}")
    command = [sys.executable, str(script), *args]
    if key in {"data build", "data split"}:
        return _run(command, cwd=PROJECT_ROOT / "new_data")
    return _run(command)


if __name__ == "__main__":
    raise SystemExit(main())

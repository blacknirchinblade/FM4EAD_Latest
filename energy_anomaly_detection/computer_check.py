"""Find CPU cores that calculate wrongly, before a long experiment depends on them."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from questionary import Choice

from energy_anomaly_detection import menu
from energy_anomaly_detection.menu import Settings, console

VALID_DAYS = 7
# Loads the same libraries as an experiment, then calculates; every correct core prints the same text
WORK = """
import os, sys, hashlib
os.sched_setaffinity(0, {int(sys.argv[1])})
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy, sklearn.metrics
numbers = [(i * 7919) % 10007 for i in range(60000)]
words = sorted(str(n) for n in numbers)
total = 0
for i, n in enumerate(numbers):
    total = (total * 31 + n * i) % 1000000007
grid = numpy.arange(90000, dtype=numpy.int64).reshape(300, 300) % 97
print(hashlib.sha256(repr((total, words[::97], int((grid @ grid).sum()))).encode()).hexdigest())
"""


def _try_core(core: int) -> str:
    try:
        result = subprocess.run([sys.executable, "-c", WORK, str(core)], capture_output=True, text=True, timeout=120)
        return result.stdout.strip() if result.returncode == 0 else f"crashed on core {core}"
    except subprocess.TimeoutExpired:
        return f"no answer from core {core}"


def check_cores() -> dict[int, int]:
    """Return {core: failed tries}. Cores are tried one at a time at full speed, then twice all together."""
    cores = sorted(os.sched_getaffinity(0))
    outputs: list[tuple[int, str]] = []
    with console.status("Checking the CPU") as status:
        for number, core in enumerate(cores, 1):
            status.update(f"Checking CPU core {number} of {len(cores)}")
            outputs.append((core, _try_core(core)))
        status.update("Checking all CPU cores together")
        with ThreadPoolExecutor(len(cores)) as pool:
            for _ in range(2):
                outputs += zip(cores, pool.map(_try_core, cores))
    expected = Counter(output for _, output in outputs).most_common(1)[0][0]
    failed = Counter(core for core, output in outputs if output != expected)
    return {core: failed[core] for core in cores}


def _file() -> Path:
    return menu.RESULTS_ROOT / ".computer_check.json"


def save_check(failed: dict[int, int]) -> None:
    _file().parent.mkdir(parents=True, exist_ok=True)
    _file().write_text(json.dumps({"time": time.time(), "failed": [core for core, count in failed.items() if count]}))


def recently_passed(settings: Settings) -> bool:
    """Trust a passed check for a week, unless a run crashed after it."""
    saved = menu._read_json(_file())
    if not isinstance(saved, dict) or saved.get("failed") or time.time() - saved.get("time", 0) > VALID_DAYS * 86400:
        return False
    try:
        return (menu.PROJECT_ROOT / settings.output_root / "restarts.log").stat().st_mtime < saved["time"]
    except OSError:
        return True


def run_check() -> list[int]:
    """Check the CPU, show the outcome and return the cores that failed."""
    if any(run.running for run in menu.all_runs()):
        console.print("[yellow]An experiment is running, so the check may slow it down for a minute.[/yellow]")
    failed = check_cores()
    save_check(failed)
    bad = [core for core, count in failed.items() if count]
    if not bad:
        console.print(f"[green]✓[/green] CPU checked: all {len(failed)} cores gave the right results. "
                      "[dim]A rare fault can still be missed.[/dim]")
        return []
    console.print(f"[red]✗ CPU cores with errors: {', '.join(map(str, bad))}[/red] (of {len(failed)})")
    console.print("  This computer can crash or save wrong numbers. In the BIOS, turn off overclocking and XMP or EXPO,\n"
                  "  install the latest BIOS, and run a memory test.")
    return bad


def before_start(settings: Settings) -> bool:
    """Warn about an unreliable computer. The user decides; returns whether to start."""
    from energy_anomaly_detection import cleanup

    if recently_passed(settings):
        return True
    answer = menu._select("Check this computer first?", [
        Choice("Yes", "yes", description="Tests every CPU core, usually in about a minute. Asked again after a week or a crash."),
        Choice("No, start now", "no", description="Wrong calculations would go unnoticed until the results are checked."),
    ])
    if answer != "yes":
        return answer == "no"
    bad = run_check()
    if not bad:
        return True
    good = os.sched_getaffinity(0) - set(bad)
    if len(good) >= len(bad):
        answer = menu._select("Start anyway?", [
            Choice("No", "no", description="Recommended. Repair the computer first."),
            Choice("Yes, without these cores", "avoid",
                   description="This menu and its runs use only the other cores. An Ollama system service is not limited."),
            Choice("Yes, with all cores", "yes", description="Crashed runs start again, but results can be wrong."),
        ])
        if answer == "avoid":
            os.sched_setaffinity(0, good)  # Programs started from here inherit it
        return answer in ("avoid", "yes")
    return cleanup.ask_yes_no("Start anyway?", "Crashed runs start again, but results can be wrong.", "Recommended. Repair the computer first.")


def main() -> int:
    return 1 if run_check() else 0

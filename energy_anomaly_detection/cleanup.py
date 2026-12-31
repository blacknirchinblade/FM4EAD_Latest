"""Stop a running experiment, free the GPU, and delete results that are not needed."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import os
import shutil
import signal
import time
from pathlib import Path

import requests
from questionary import Choice
from rich.console import Group
from rich.panel import Panel
from rich.table import Table

from energy_anomaly_detection import menu
from energy_anomaly_detection.models.api_models import APIModel
from energy_anomaly_detection.utils import tmux
from energy_anomaly_detection.utils.busy import working

console = menu.console


def ask_yes_no(question: str, yes: str, no: str = "Nothing changes.", above=None) -> bool:
    """Ask with No first, so that a plain Enter never stops or deletes anything."""
    return menu._select(question, [Choice("No", "no", description=no), Choice("Yes", "yes", description=yes)], above=above, keep=("yes",)) == "yes"


# Stop a run

def _process(run: menu.SavedRun) -> int | None:
    """Return the process of a running experiment, after checking that it really is one."""
    try:
        process = int((run.folder / ".run.lock").read_text())
        command = Path(f"/proc/{process}/cmdline").read_bytes()
    except (OSError, ValueError):
        return None
    return process if b"run_all_buildings" in command else None


def stop_run(run: menu.SavedRun, wait: float = 30) -> bool:
    """Interrupt a run like Ctrl+C, which also stops the models and window sizes after it."""
    if not menu.is_running(run.folder):
        return True  # Runs on several GPUs stop together
    process = _process(run)
    if process is None:
        return False
    try:
        os.killpg(os.getpgid(process), signal.SIGINT)
    except OSError:
        return False
    end = time.monotonic() + wait
    while time.monotonic() < end:
        if not menu.is_running(run.folder):
            return True
        time.sleep(0.2)
    return False


def stop_runs() -> int:
    running = [run for run in menu.all_runs() if run.running]
    if not running:
        console.print("No experiment is running now.")
    for run in running:
        if not menu.is_running(run.folder):
            continue
        if not ask_yes_no(f"Stop {run.config.get('model')}, {run.config['window_size']}h ({run.progress} buildings)?",
                          "Also stops what waits after it and runs on other GPUs. Finished buildings are kept.", "It keeps running."):
            continue
        with working("Stopping; finished buildings are saved", console):
            stopped = stop_run(run)
        if stopped:
            console.print("[green]✓[/green] Stopped. Choose [bold]Continue a stopped run[/bold] to go on later.")
            free_gpu([run.config.get("model", "")])
        else:
            console.print("[red]It could not be stopped from here.[/red] Press Ctrl+C in the terminal where it runs.")
    return 0


# GPU memory

def _ollama(path: str) -> str:
    from energy_anomaly_detection.models.ollama_models import get_ollama_base_url

    return get_ollama_base_url().replace("/generate", path)


def loaded_models() -> dict[str, float]:
    """Return the models that Ollama keeps in memory, and their GPU memory in GB."""
    try:
        response = requests.get(_ollama("/ps"), timeout=3)
        response.raise_for_status()
        return {model["name"]: model.get("size_vram", 0) / 1e9 for model in response.json()["models"]}
    except (requests.RequestException, ValueError, KeyError):
        return {}


def free_gpu(models: list[str]) -> list[str]:
    """Remove ``models`` from GPU memory, except those that a running experiment uses. They stay installed."""
    used = {run.config.get("model") for root in menu.saved_roots() for run in menu.find_runs(root) if run.running}
    freed = []
    for model in loaded_models():
        if model in models and model not in used:
            try:
                with working(f"Removing {model} from GPU memory", console):
                    requests.post(_ollama("/generate"), json={"model": model, "keep_alive": 0}, timeout=30).raise_for_status()
                freed.append(model)
            except requests.RequestException:
                console.print(f"[yellow]{model} could not be removed from GPU memory.[/yellow]")
    if freed:
        console.print(f"[green]✓[/green] Removed from GPU memory: {', '.join(freed)}")
    return freed


def choose_gpu() -> int:
    loaded = loaded_models()
    if not loaded:
        console.print("No model is in GPU memory.")
        return 0
    names = ", ".join(f"{name} ({size:.1f} GB)" for name, size in loaded.items())
    if ask_yes_no(f"Remove from GPU memory: {names}?", "They stay installed and load again when needed. "
                  "Also affects other programs that use these models."):
        if len(free_gpu(list(loaded))) < len(loaded):
            console.print("A model that a running experiment uses was kept.")
    return 0


# Results

def folder_size(folder: Path) -> float:
    """Return the size in MB."""
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file() and not path.is_symlink()) / 1e6


def _size(megabytes: float) -> str:
    return f"{megabytes / 1000:.1f} GB" if megabytes >= 1000 else f"{megabytes:.0f} MB"


def delete_runs(runs: list[menu.SavedRun]) -> int:
    """Delete experiment folders. Running ones and anything that is not an experiment are left alone."""
    deleted = 0
    for run in runs:
        folder = run.folder
        if folder.is_symlink() or not (folder / "experiment_config.json").is_file() or menu.is_running(folder):
            console.print(f"[yellow]Kept, because it is in use or changed:[/yellow] {menu.short_path(folder)}")
            continue
        with working(f"Deleting {menu.short_path(folder)}", console):
            shutil.rmtree(folder)
        deleted += 1
        for parent in (folder.parent, folder.parent.parent):  # ws24, then the study
            if parent.resolve() == menu.RESULTS_ROOT.resolve() or any(parent.iterdir()):
                break
            parent.rmdir()
    return deleted


def confirm_delete(runs: list[menu.SavedRun]) -> bool:
    """Show exactly what would be deleted and ask. Finished runs also need a typed word."""
    table = Table(box=None, header_style="dim", padding=(0, 2, 0, 0))
    table.add_column("Run", overflow="fold")
    for name in ("Buildings", "Size"):
        table.add_column(name, justify="right", no_wrap=True)
    with working("Measuring the size of the results", console):
        for run in runs:
            table.add_row(f"{run.config.get('model')}, {run.config['window_size']}h, thinking "
                          f"{run.config.get('thinking_mode', 'default')}{', finished' if run.finished else ''}",
                          run.progress, _size(folder_size(run.folder)))
    folders = sorted({menu.short_path(run.folder.parent) for run in runs})
    panel = Panel(Group(table, "", f"[dim]In {', '.join(folders)}[/dim]"), title="[bold]Will be deleted for good[/bold]",
                  title_align="left", border_style="red", padding=(0, 1))
    if not ask_yes_no("Delete these results?", "They cannot be brought back.", "Everything is kept.", above=lambda: panel):
        return False
    if not any(run.finished for run in runs):
        return True

    def check(value: str) -> str:
        if value.strip().lower() not in ("delete", ""):
            raise ValueError("Type delete, or leave it empty to keep everything")
        return value.strip().lower()

    return menu._text("Finished results are included. Type delete to confirm", "empty keeps everything", check) == "delete"


def delete_results() -> int:
    runs = [run for run in menu.all_runs() if not run.running]
    if not runs:
        console.print("There are no saved results to delete.")
        return 0
    runs.sort(key=lambda run: (run.finished, run.config["window_size"]))  # Unfinished ones first
    chosen = menu._checkbox("Results to delete", [
        menu.run_choice(run, description=menu.short_path(run.folder))
        for run in runs], show=lambda run: run.config.get("model", "?"))
    if not chosen or not confirm_delete(chosen):
        console.print("Nothing was deleted.")
        return 0
    console.print(f"[green]✓[/green] Runs deleted: {delete_runs(chosen)}")
    forget_last_run()
    return 0


def forget_last_run() -> None:
    """Do not offer to continue a run when nothing of it is left."""
    stopped = menu.stopped_run()
    if stopped and not menu.runs_of(stopped[0]):
        menu.save_last_run(stopped[0], finished=True)


# A fresh start

def earlier_results(settings: menu.Settings) -> list[menu.SavedRun]:
    """Return saved runs with buildings that these settings would continue instead of starting again."""
    fixed = {*APIModel.OLLAMA_NO_THINKING, *APIModel.OLLAMA_ALWAYS_THINKING}
    return [run for run in menu.runs_of(settings) if run.done
            and run.config.get("normal_windows", "off") == settings.normal_windows
            and (settings.thinking in ("both", run.config.get("thinking_mode")) or run.config["model"] in fixed)]


def runs_table(runs: list[menu.SavedRun], most: int = 8) -> Table:
    """List earlier runs with their state in colour."""
    table = Table(box=None, header_style="dim", padding=(0, 2, 0, 1))
    for name in ("State", "Model", "Window", "Thinking"):
        table.add_column(name, no_wrap=True)
    table.add_column("Buildings", justify="right", no_wrap=True)
    for run in runs[:most]:
        colour = {"running": "cyan", "finished": "green", "stopped": "yellow"}[run.state]
        table.add_row(f"[{colour}]{run.state}[/{colour}]", str(run.config.get("model")), f"{run.config['window_size']}h",
                      str(run.config.get("thinking_mode", "default")), run.progress)
    if len(runs) > most:
        table.add_row("[dim]…[/dim]", f"[dim]and {len(runs) - most} more[/dim]")
    return table


def new_folder(settings: menu.Settings) -> str:
    """Return the next free results folder, such as results/study_2."""
    number = 2
    while (menu.PROJECT_ROOT / f"{settings.output_root}_{number}").exists():
        number += 1
    return f"{settings.output_root}_{number}"


def prepare_start(settings: menu.Settings, ask: bool = True) -> bool:
    """Decide what happens to earlier results of the same settings. Returns whether to start."""
    earlier = earlier_results(settings)
    if not earlier:
        return True
    if any(run.running for run in earlier):
        console.print("[yellow]This experiment is already running.[/yellow] Open the dashboard to follow it, or stop it first.")
        return False
    folder = new_folder(settings)
    done = sum(run.done for run in earlier)
    choices = [
        Choice("Start fresh in a new folder", "new", description=f"Keeps the old results. The new ones go to {folder}."),
        menu.Marked("Start fresh and delete the old results", "delete", "danger", description="Shows what will be deleted and asks again."),
        Choice("Back", "back"),
    ]
    if ask:
        choices.insert(0, Choice("Continue them", "continue", description="Finished buildings are kept and not run again."))
    answer = menu._select(f"Earlier results exist (runs: {len(earlier)}, buildings: {done})" if ask else "How to start again?", choices,
                          above=lambda: runs_table(earlier))
    if answer == "new":
        settings.output_root = folder
    elif answer == "delete":
        if not confirm_delete(earlier):
            console.print("Nothing was deleted.")
            return False
        if delete_runs(earlier) != len(earlier):
            return False
    elif answer == "continue":
        settings.seed = earlier[0].config.get("seed")  # Never mix runs with and without a seed
    return answer in ("continue", "new", "delete")


# The terminal session

def close_terminal() -> int:
    if not tmux.session_exists():
        console.print("No background terminal session is open.")
        return 0
    running = [run for run in menu.all_runs() if run.running]
    warning = "Stops the running experiment first; finished buildings are kept." if running else "Closes the menu and all its windows."
    if not ask_yes_no("Close the terminal session (tmux)?", warning, "Everything stays open."):
        return 0
    for run in running:
        with working("Stopping; finished buildings are saved", console):
            stopped = stop_run(run)
        if not stopped:
            console.print("[red]An experiment could not be stopped, so the session stays open.[/red]")
            return 1
    free_gpu([run.config.get("model", "") for run in running])
    tmux.close_session()
    console.print("[green]✓[/green] The terminal session is closed.")
    return 0


def main() -> int:
    """Show every way to stop or clean up."""
    actions = {"stop": stop_runs, "gpu": choose_gpu, "delete": delete_results, "close": close_terminal}
    while True:
        choice = menu._select("Stop or clean up", [
            Choice("Stop the running experiment", "stop", description="Asks first. Finished buildings are kept."),
            Choice("Free the GPU", "gpu", description="Removes models from GPU memory. They stay installed."),
            Choice("Delete results", "delete", description="Tick old or partial runs. Shows their size and asks before deleting."),
            Choice("Close the terminal session", "close", description="Ends tmux and everything in it. Asks first."),
            Choice("Back", "back"),
        ])
        if choice in (None, "back"):
            return 0
        actions[choice]()
        if choice == "close" and not tmux.session_exists():
            return 0

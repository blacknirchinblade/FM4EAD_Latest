"""Ask about, show and apply the CPU check in the menu."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import os
import subprocess

from questionary import Choice
from rich.panel import Panel

from energy_anomaly_detection import menu
from energy_anomaly_detection.menu import console
from energy_anomaly_detection.utils import cpu_guard
from energy_anomaly_detection.utils.busy import working

REPAIR = ("  In the BIOS, turn off overclocking and XMP or EXPO, choose the Intel default settings\n"
          "  on an Intel CPU, and install the latest BIOS. If errors remain, the CPU or memory needs\n"
          "  to be replaced.")


def run_check() -> bool:
    """Test the CPU, show the outcome and return whether enough good cores remain."""
    if any(run.running for run in menu.all_runs()):
        console.print("[yellow]An experiment is running, so the test may slow it down.[/yellow]")
    console.print(f"[dim]This computer has {cpu_guard.describe_cpus()}.[/dim]", highlight=False)
    with working("Testing the CPU", console) as status:
        bad, enough = cpu_guard.check(status.update, status.progress, status.show_parts)
    if not enough:
        console.print("[red]✗ Many CPU cores gave errors[/red], so this is probably not a single core.\n"
                      f"{REPAIR}\n  A damaged installation is also possible: ./start.sh setup")
    elif bad:
        show_cores(bad)
        console.print(f"[dim]{REPAIR}[/dim]")
    else:
        show_cores(set())
    return enough


def show_cores(bad: set[int]) -> None:
    """Show which cores passed the test and are used, and which failed and are not."""
    for cpus, line in ((cpu_guard.all_cpus() - bad, "[green]✓ {} passed[/green] and used: CPUs {}"),
                       (bad, "[red]✗ {} failed[/red] and not used: CPUs {}")):
        if cpus:
            cores = len({cpu_guard.same_core(cpu) for cpu in cpus})
            console.print(line.format(f"{cores} core{'s' * (cores != 1)}", cpu_guard.format_cpus(cpus)), highlight=False)


def _ollama_cpus() -> set[int] | None:
    """Return the CPUs the Ollama system service is limited to, or None without that service."""
    try:
        lines = subprocess.run(["systemctl", "show", "ollama", "-p", "ActiveState", "-p", "AllowedCPUs"],
                               capture_output=True, text=True, timeout=5).stdout.splitlines()
        values = dict(line.split("=", 1) for line in lines)
        return cpu_guard.parse_cpus(values["AllowedCPUs"]) if values["ActiveState"] == "active" else None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return None


def limit_ollama() -> None:
    """Offer to keep the Ollama service, which this project does not start, off the same cores."""
    from energy_anomaly_detection import cleanup

    bad, now = cpu_guard.bad_cpus(), _ollama_cpus()
    if now is None or (now or cpu_guard.all_cpus()).isdisjoint(bad):
        return
    if cpu_guard.read_state().get("ollama_declined") == sorted(bad):
        return
    good = cpu_guard.format_cpus(cpu_guard.all_cpus() - bad)
    if not cleanup.ask_yes_no("Keep Ollama off the faulty cores too?",
                              "Needs your sudo password. Works at once and after a restart of the computer.",
                              "Ollama may use a faulty core. Not asked again for these cores."):
        cpu_guard.save_state(ollama_declined=sorted(bad))
        return
    _set_ollama(good)


def _set_ollama(cpus: str) -> None:
    done = subprocess.run(["sudo", "systemctl", "set-property", "ollama.service", f"AllowedCPUs={cpus}"], check=False).returncode == 0
    console.print("[green]✓[/green] Ollama changed." if done else "[red]Ollama was not changed.[/red]")


def models_are_readable() -> bool:
    """Offer to open the model folder of the Ollama service, because each run starts its own Ollama. Returns whether to start."""
    from energy_anomaly_detection import gpus

    if not gpus.locked_folder(list(menu.installed_models() or {})):
        return True
    commands = gpus.unlock_commands()
    answer = menu._select("Your user cannot read the models of Ollama. Allow it?", [
        Choice("Yes, allow reading", "yes", description="Needs your sudo password once. Users can read the models, not change them."),
        Choice("Start anyway", "start", description="Only when your models are in another folder."),
        Choice("Back", "back"),
    ], page=True, above=lambda: Panel("Each run starts its own Ollama, which needs these files. This will run:\n\n  " + "\n  ".join(commands),
                                      border_style="yellow", padding=(0, 1)))
    if answer != "yes":
        return answer == "start"
    if all(subprocess.run(command.split(), check=False).returncode == 0 for command in commands) \
            and not gpus.locked_folder(list(menu.installed_models() or {})):
        console.print("[green]✓[/green] The models can be read now.")
        return True
    console.print("[red]✗ The models still cannot be read.[/red] Ask the administrator of this computer to run:\n  " + "\n  ".join(commands),
                  highlight=False, soft_wrap=True)
    return False


def before_start() -> bool:
    """Check that models can be read, test the CPU before every start and avoid faulty cores. Returns whether to start."""
    from energy_anomaly_detection import cleanup

    if not models_are_readable():
        return False
    if os.environ.get("ENERGY_ALL_CPUS"):
        return True
    console.print("Finding weak CPU cores before the experiment starts, about 2 minutes. Ctrl+C goes back.")
    try:
        enough = run_check()
    except KeyboardInterrupt:
        console.print("[yellow]Not started, because the CPU test did not finish.[/yellow]")
        return False
    if not enough and not cleanup.ask_yes_no("Start anyway?", "Crashed runs start again, but results can be wrong.",
                                             "Recommended. Repair the computer first."):
        return False
    os.environ[cpu_guard.TESTED] = "1"  # The runs of this start are not tested again
    if cpu_guard.bad_cpus():
        limit_ollama()
    return True


def main() -> int:
    if bad := cpu_guard.bad_cpus():
        answer = menu._select(f"CPUs {cpu_guard.format_cpus(bad)} are not used", [
            Choice("Test all cores", "test", description="Only cores that fail now are switched off; the others are used again."),
            Choice("Use all cores again", "all", description="Also ends the limit of the Ollama service. Then tests every core."),
            Choice("Back", "back"),
        ])
        if answer not in ("test", "all"):
            return 0
        if answer == "all":
            cpu_guard.forget()
            if _ollama_cpus():
                console.print("Ollama is still limited. Removing that needs your sudo password.")
                _set_ollama("")
    enough = run_check()
    if cpu_guard.bad_cpus():
        limit_ollama()
    return 0 if enough else 1

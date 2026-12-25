"""Ask about, show and apply the CPU check in the menu."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import subprocess

from questionary import Choice

from energy_anomaly_detection import menu
from energy_anomaly_detection.menu import console
from energy_anomaly_detection.utils import cpu_guard

REPAIR = ("  In the BIOS, turn off overclocking and XMP or EXPO, choose the Intel default settings on an Intel CPU,\n"
          "  and install the latest BIOS. If errors remain, the CPU or memory needs to be replaced.")


def run_check(quick: bool = False) -> bool:
    """Test the CPU, show the outcome and return whether enough good cores remain."""
    if any(run.running for run in menu.all_runs()):
        console.print("[yellow]An experiment is running, so the test may slow it down.[/yellow]")
    console.print(f"[dim]This computer has {cpu_guard.describe_cpus()}.[/dim]", highlight=False)
    with console.status("Testing the CPU") as status:
        bad, enough = cpu_guard.check(status.update, quick)
    if not enough:
        console.print("[red]✗ Many CPU cores gave errors[/red], so this is probably not a single core.\n"
                      f"{REPAIR}\n  A damaged installation is also possible: ./start.sh setup")
    elif bad:
        show_limit(bad)
        console.print(REPAIR)
    else:
        console.print(f"[green]✓[/green] CPU tested: no faulty core found on {len(cpu_guard.all_cpus())} CPUs. [dim]A rare fault can still be missed.[/dim]")
    return enough


def show_limit(bad: set[int]) -> None:
    good = cpu_guard.all_cpus() - bad
    console.print(f"[yellow]! Faulty CPU cores: not using CPUs {cpu_guard.format_cpus(bad)}[/yellow] "
                  f"({len(good)} of {len(good | bad)} are used).", highlight=False)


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


def before_start() -> bool:
    """Test the CPU when needed and avoid faulty cores. Returns whether to start."""
    from energy_anomaly_detection import cleanup

    due = cpu_guard.test_due()
    if not due:
        if bad := cpu_guard.apply_limit():
            show_limit(bad)
    else:
        console.print("Finding weak CPU cores before the experiment starts, "
                      f"about {'40 seconds' if due == 'quick' else '2 minutes'}. Ctrl+C goes back.")
        try:
            enough = run_check(due == "quick")
        except KeyboardInterrupt:
            console.print("[yellow]Not started, because the CPU test did not finish.[/yellow]")
            return False
        if not enough and not cleanup.ask_yes_no("Start anyway?", "Crashed runs start again, but results can be wrong.",
                                                 "Recommended. Repair the computer first."):
            return False
    if cpu_guard.bad_cpus():
        limit_ollama()
    return True


def main() -> int:
    if bad := cpu_guard.bad_cpus():
        answer = menu._select(f"CPUs {cpu_guard.format_cpus(bad)} are not used", [
            Choice("Test the other cores", "test", description="The faulty cores stay switched off for this project."),
            Choice("Use all cores again", "all", description="Only after a repair, such as a new CPU or BIOS. Tests every core again."),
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

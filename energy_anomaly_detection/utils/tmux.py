"""Keep the menu and its experiments running when the terminal closes, using tmux."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SESSION = "energy"


def _tmux() -> list[str]:
    """Return the tmux command with a server of its own for this project folder."""
    server = "energy-" + hashlib.sha1(str(PROJECT_ROOT).encode()).hexdigest()[:8]
    return ["tmux", "-u", "-L", server, "-f", str(PROJECT_ROOT / "scripts" / "tmux.conf")]


def inside() -> bool:
    """Check for tmux or screen, which both survive a closed terminal."""
    return bool(os.environ.get("TMUX") or os.environ.get("STY"))


def session_exists() -> bool:
    return subprocess.run([*_tmux(), "has-session", "-t", SESSION], capture_output=True).returncode == 0


def close_session() -> None:
    """End the session and everything in it. Called from inside, this also ends the caller."""
    subprocess.run([*_tmux(), "kill-server"], capture_output=True, check=False)


def _here(*command: str) -> str:
    """Run a tmux command in the session around this program."""
    try:
        return subprocess.run(["tmux", *command], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def find_window(role: str) -> str | None:
    """Return the window that now shows ``role``: menu, dashboard or running."""
    if not os.environ.get("TMUX"):
        return None
    windows = (line.split() for line in _here("list-windows", "-F", "#{window_id} #{@energy_role}").splitlines())
    return next((window[0] for window in windows if window[1:] == [role]), None)


def show_window(role: str) -> bool:
    window = find_window(role)
    if window:
        _here("select-window", "-t", window)
    return bool(window)


def open_window(section: str) -> None:
    """Show ``section`` in another window, without disturbing this one."""
    if not show_window(section):
        window = _here("new-window", "-P", "-F", "#{window_id}", "-n", section, "-c", str(PROJECT_ROOT),
                       f"{shlex.quote(sys.executable)} -m energy_anomaly_detection.cli {section}")
        _here("set-option", "-w", "-t", window, "@energy_role", section)


@contextmanager
def window_role(role: str) -> Iterator[None]:
    """Name this window after what it shows, so that it can be found again."""
    pane = os.environ.get("TMUX_PANE")
    if not (os.environ.get("TMUX") and pane):
        yield
        return
    before = _here("show-options", "-wqv", "-t", pane, "@energy_role")

    def name(value: str) -> None:
        _here("set-option", "-w", "-t", pane, "@energy_role", value)
        if value and "/energy-" in os.environ["TMUX"]:  # Leave the names of your own windows alone
            _here("rename-window", "-t", pane, value)

    name(role)
    try:
        yield
    finally:
        name(before)


def _section_command(section: str) -> str:
    """Open ``section``, then stay in the menu so its messages can still be read."""
    program = f"{shlex.quote(sys.executable)} -m energy_anomaly_detection.cli"
    first = "" if section == "menu" else f"{program} {section}; "
    return f"{first}{program} menu || {{ echo; echo 'Press Enter to close.'; read -r _; }}"


def open_session(section: str) -> int | None:
    """Open ``section`` inside tmux and wait until the user leaves or closes it.

    ``menu`` returns to an existing session. Returns None when tmux cannot be used here.
    """
    if inside() or os.environ.get("ENERGY_NO_TMUX") or not shutil.which("tmux"):
        return None
    window = ["-n", section, "-c", str(PROJECT_ROOT), _section_command(section)]
    if not session_exists():
        command = [*_tmux(), "new-session", "-s", SESSION, *window]
    else:
        if section != "menu":
            subprocess.run([*_tmux(), "new-window", "-t", f"{SESSION}:", *window], check=False)
        command = [*_tmux(), "attach-session", "-t", SESSION]
    started = time.monotonic()
    code = subprocess.run(command, check=False).returncode
    if session_exists():
        print("Still running in the background. Return with: ./start.sh")
        return 0
    # tmux also reports an error when the session is closed on purpose, but only a failed start ends at once
    return None if code and time.monotonic() - started < 2 else 0

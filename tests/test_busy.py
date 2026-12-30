"""Checks that the screen moves during everything that takes time, and that log files stay plain."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import io
import os
import pty
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from energy_anomaly_detection import palette
from energy_anomaly_detection.utils import busy, cpu_guard

ROOT = Path(__file__).resolve().parents[1]


def on_terminal(command, seconds=20, stop_after=None, **environment):
    """Run a command on a real terminal. Returns its exit code and everything that it wrote."""
    ours, theirs = pty.openpty()
    process = subprocess.Popen(command, stdin=theirs, stdout=theirs, stderr=theirs, cwd=ROOT, start_new_session=True,
                               preexec_fn=lambda: __import__("fcntl").ioctl(0, __import__("termios").TIOCSCTTY, 0),
                               env={**os.environ, "TERM": "xterm-256color", "PYTHONPATH": str(ROOT), **environment})
    os.close(theirs)
    written, begin, stopped = b"", time.monotonic(), False
    while time.monotonic() - begin < seconds:
        if stop_after and not stopped and time.monotonic() - begin > stop_after:
            os.write(ours, b"\x03")  # Ctrl+C
            stopped = True
        try:
            written += os.read(ours, 65536)
        except OSError:
            break
    os.close(ours)
    return process.wait(5), written.decode(errors="replace")


def turns(shown):
    return set(re.findall(f"[{busy.DOTS}]", shown))


def test_the_line_moves_and_shows_the_time_and_the_share():
    shown = io.StringIO()
    console = palette.Console(file=shown, force_terminal=True, width=90)
    with busy.working("Testing [1]", console) as line:
        time.sleep(0.5)
        line.progress(1, 2)
        line.update("Testing [2]")
        line._started -= 75
        time.sleep(0.3)
    assert len(turns(shown.getvalue())) >= 4
    assert "Testing [1]" in shown.getvalue() and "Testing [2]" in shown.getvalue() and "1 min 15 s" in shown.getvalue()
    plain = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", shown.getvalue())
    assert "█" * 12 + "⣿" * 12 in plain


@pytest.mark.parametrize("done, total, bar", [(0, 0, "⣿⣿⣿⣿"), (0, 4, "⣿⣿⣿⣿"), (1, 8, "▌⣿⣿⣿"), (5, 8, "██▌⣿"), (4, 4, "████"), (9, 4, "████")])
def test_a_bar_is_exactly_as_wide_as_its_place(done, total, bar):
    shown = io.StringIO()
    palette.Console(file=shown, width=4).print(busy.Bar(done, total), end="")
    assert shown.getvalue().strip("\n") == bar


def colours(bar):
    console = palette.Console(file=io.StringIO(), width=20)
    return [part.style.color.name for part in console.render(bar) if part.text == "█"]


def test_the_colour_of_a_bar_changes_until_all_is_done():
    half = colours(busy.Bar(1, 2, finishes=True))
    assert len(half) == len(set(half)) == 10 and half[0] == palette.ACCENT and palette.GOOD not in half
    assert set(colours(busy.Bar(2, 2, finishes=True))) == {palette.GOOD}
    memory = colours(busy.Bar(2, 2))
    assert (memory[0], memory[-1]) == (palette.ACCENT_DARK, palette.ACCENT_LIGHT) and palette.GOOD not in memory


def test_a_log_file_stays_plain():
    shown = io.StringIO()
    with busy.working("Testing", palette.Console(file=shown)):
        time.sleep(0.2)
    assert not shown.getvalue().strip()


def test_no_screen_uses_another_spinner():
    for path in [*(ROOT / "energy_anomaly_detection").rglob("*.py"), *(ROOT / "scripts").rglob("*.py"),
                 ROOT / "experiments/zero_shot_llm/run_all_buildings.py"]:
        assert "console.status(" not in path.read_text(), path


def test_the_cpu_test_reports_its_progress(monkeypatch):
    seen = []
    monkeypatch.setattr(cpu_guard, "all_cpus", lambda: set(range(8)))
    monkeypatch.setattr(cpu_guard, "same_core", lambda cpu: frozenset({cpu}))
    monkeypatch.setattr(cpu_guard, "_speed", lambda cpu: 6000 if cpu == 3 else 5000)
    monkeypatch.setattr(cpu_guard, "_try_cpu", lambda cpu: "same")
    monkeypatch.setattr(cpu_guard, "_read_log", lambda since: "")
    monkeypatch.setattr(os, "sched_setaffinity", lambda process, cpus: None)
    cpu_guard.check(progress=lambda done, total: seen.append(done / total))
    assert seen == sorted(seen) and seen[0] == 0 and 0.9 < seen[-1] < 1


def test_the_screen_moves_while_a_program_loads(tmp_path):
    program = tmp_path / "program.py"
    program.write_text("import time; time.sleep(1)\nfrom energy_anomaly_detection.utils import cpu_guard\n"
                       "cpu_guard.mark_started(); print('first line'); print('second line')\n")
    code, shown = on_terminal([sys.executable, "-c", "import sys; from energy_anomaly_detection.utils import cpu_guard; "
                               f"sys.exit(cpu_guard.run_watched([sys.executable, {str(program)!r}]))"])
    assert code == 0 and "Loading the program" in shown and len(turns(shown)) >= 4
    assert not turns(shown[shown.index("first line"):]) and "second line" in shown


def test_the_screen_moves_while_another_run_tests_the_cpu(tmp_path):
    lock = tmp_path / "lock"
    holder = subprocess.Popen(["flock", str(lock), "sleep", "2"])
    time.sleep(0.3)
    code, shown = on_terminal([sys.executable, "-c", "from energy_anomaly_detection.utils import cpu_guard; "
                               f"cpu_guard._wait_for_lock(open({str(lock)!r}, 'w'))"])
    holder.wait()
    assert code == 0 and "waiting for it" in shown and len(turns(shown)) >= 4


SHELL = "set -euo pipefail; source scripts/ui.sh; "


@pytest.mark.parametrize("command, code", [("sleep 2", 0), ("bash -c 'sleep 2; exit 7'", 7)])
def test_scripts_move_and_keep_the_exit_code(command, code):
    ended, shown = on_terminal(["bash", "-c", f"{SHELL} ui_busy 'Updating' {command}"], LC_ALL="C")
    assert ended == code and "Updating" in shown and len(turns(shown)) >= 4
    assert shown.endswith("\r\x1b[K")


def test_quick_and_logged_commands_show_nothing_extra():
    assert on_terminal(["bash", "-c", f"{SHELL} ui_busy 'Updating' echo done"])[1].strip("\r\n\x1b[K") == "done"
    logged = subprocess.run(["bash", "-c", f"{SHELL} ui_busy 'Updating' sh -c 'sleep 1.3; echo done'"], cwd=ROOT,
                            capture_output=True, text=True)
    assert (logged.stdout, logged.stderr) == ("done\n", "")


def test_ctrl_c_ends_a_script_and_its_line():
    begin = time.monotonic()
    code, _ = on_terminal(["bash", "-c", f"{SHELL} ui_busy 'Updating' sleep 27.31; echo not-reached"], stop_after=1.6)
    assert code != 0 and time.monotonic() - begin < 6
    time.sleep(0.3)
    assert subprocess.run(["pgrep", "-f", "sleep 27.31"], capture_output=True).returncode == 1

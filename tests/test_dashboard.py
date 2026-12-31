"""Checks for the live run view, the dashboard and the tmux session."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import fcntl
import io
import json
import os
import pty
import shutil
import subprocess
import threading
import time

import pytest
from rich.console import Console

from energy_anomaly_detection import cli, dashboard, menu
from energy_anomaly_detection.utils import computer_usage, run_screen, tmux
from energy_anomaly_detection.utils.run_screen import RunScreen, read_state, run_panel
from test_menu import project, save_run  # noqa: F401

STATE = {"model": "gemma4:12b", "window_size": 48, "thinking": "off", "total": 406, "done": 120, "building": 121,
         "window_index": 45, "windows": 183, "latest": {"building": 120, "f1": 0.3412, "range_f1": 0.523, "precision": 0.41, "recall": 0.29},
         "mean_f1": 0.447, "mean_range_f1": 0.561, "answers": 3120, "failed": 3, "time_left": "3 h 10 min left, ends Fri 25 Dec 18:30"}


CARD = computer_usage.Usage(0, "RTX 5090", 97, 21, 32, 66, 410, 575)
CPU = computer_usage.CpuUsage("Core i9-14900K", 12, (5.0, None, 99.0), 30, 188, 71, (3.0, 80.0))


def render(renderable, width=80, height=24):
    console = Console(file=io.StringIO(), width=width, height=height)
    console.print(renderable)
    return console.file.getvalue()


@pytest.fixture
def results(project, monkeypatch):  # noqa: F811
    root, _ = project
    monkeypatch.setattr(computer_usage, "read_usage", lambda: [CARD])
    monkeypatch.setattr(computer_usage.CpuReader, "read", lambda self: CPU)
    monkeypatch.setattr(menu, "DATA_PATH", root / "missing.csv")
    save_run(root, "a_partial", model="half:1")
    save_run(root, "b_finished", done=2, summary=True, model="done:1")
    running = save_run(root, "c_running", model="gemma4:12b")
    (running / ".live.json").write_text(json.dumps(STATE))
    with open(running / ".run.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield root


@pytest.mark.parametrize("width", [40, 80, 200])
def test_run_view_shows_only_the_latest_building_at_any_width(width):
    shown = render(run_panel(STATE), width)
    assert "building 120" in shown and "F1 0.341" in shown and "3 failed" in shown
    assert "0.561" in shown and "0.523" in shown
    assert shown.count("Latest") == 1
    assert max(map(len, shown.splitlines())) <= width


def test_run_view_works_before_the_first_building():
    assert "estimating" in render(run_panel({"model": "a:1", "window_size": 24}))
    older = {**STATE, "mean_range_f1": None, "latest": {"building": 1, "f1": 0.5, "precision": 0.5, "recall": 0.5}}
    assert "Range" not in render(run_panel(older))
    assert "no anomalies" in render(run_panel({**STATE, "latest": {"building": 7, "f1": None}}))


def test_run_view_shows_activity_and_speed(monkeypatch):
    monkeypatch.setattr(run_screen.time, "time", lambda: 10_000.0)
    state = {**STATE, "started": 6_220.0, "last_answer": 9_988.0, "seconds_per_answer": 5.0}
    shown = render(run_panel(state))
    assert "on answer 3,121 for 12 s" in shown and "5.0 s per window, 12 per minute" in shown and "1 h 3 min" in shown
    fast = render(run_panel({**state, "tokens_per_second": 1446.4, "parallel": 14}), 62)
    assert "1,446 tokens/s, 5.0 s per window" in fast and "Parallel   14 windows at once" in fast
    assert "446 tokens/s" in render(run_panel({**state, "seconds_per_answer": None, "tokens_per_second": 446, "parallel": 1}))
    assert "1 window at a time" in render(run_panel({**state, "parallel": 1}))
    assert "stuck" in render(run_panel({**state, "last_answer": 9_000.0}))
    assert "stuck" not in render(run_panel({**state, "last_answer": 9_000.0, "seconds_per_answer": 200.0}))
    assert "Working" not in render(run_panel({**state, "last_answer": None}))
    result = {"building": 577, "failed": False, "hours": 48, "flagged": 20, "correct": 18, "true": 19}
    assert "Found      18 of 19 anomalies, 20 of 48 hours flagged, building 577" in render(run_panel({**state, "last_result": result}))
    assert "last answer not usable, building 577" in render(run_panel({**state, "last_result": {**result, "failed": True}}))
    monkeypatch.setattr(run_screen.time, "time", lambda: 10_000.1)
    assert render(run_panel(state)) != shown  # It moves


def test_speed_ignores_loading_and_the_last_state_is_saved(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(run_screen.time, "time", lambda: clock[0])
    with RunScreen(Console(file=io.StringIO()), tmp_path, answers=10) as screen:
        for moment in (60, 62, 64):  # The model loads for a minute
            clock[0] = moment
            screen.answered()
        assert screen.state["seconds_per_answer"] == 2 and screen.state["answers"] == 13
        screen.update(window_index=7)
        assert "window_index" not in read_state(tmp_path)  # Saved less than a second ago
        screen._saved = -10
        screen._draw()
        assert read_state(tmp_path)["window_index"] == 7


@pytest.mark.skipif(not shutil.which("tmux"), reason="tmux is not installed")
def test_windows_are_found_by_what_they_show(tmp_path, monkeypatch):
    command = ["tmux", "-S", str(tmp_path / "socket"), "-f", "/dev/null"]
    try:
        subprocess.run([*command, "new-session", "-d", "sleep 30"], check=True, timeout=10)
        pane = subprocess.check_output([*command, "display", "-p", "#{pane_id}"], text=True).strip()
        monkeypatch.setenv("TMUX", f"{tmp_path / 'socket'},1,0")
        monkeypatch.setenv("TMUX_PANE", pane)
        assert not tmux.show_window("running")
        with tmux.window_role("menu"), tmux.window_role("running"):
            assert tmux.show_window("running") and not tmux.find_window("menu")
        assert not tmux.find_window("running")
    finally:
        subprocess.run([*command, "kill-server"], capture_output=True)


def test_run_reports_its_state_until_it_ends(tmp_path):
    output = io.StringIO()
    with RunScreen(Console(file=output), tmp_path, model="a:1", total=2, done=0) as screen:
        screen.update(done=1, latest={"building": 1, "f1": 0.5, "precision": 0.5, "recall": 0.5})
        assert read_state(tmp_path)["done"] == 1
    assert read_state(tmp_path) == {} and output.getvalue() == ""  # Nothing is drawn in a log file


@pytest.mark.parametrize("width, height", [(40, 12), (60, 20), (80, 24), (100, 30), (130, 40), (220, 60)])
def test_dashboard_fits_every_terminal(results, width, height):
    snapshot = dashboard.Reader().read()
    console = Console(file=io.StringIO(), width=width, height=height)
    lines = render(dashboard.draw(snapshot, console), width, height).splitlines()
    assert len(lines) == height and max(map(len, lines)) <= width
    assert any("gemma4:12b" in line for line in lines) and "r new run" in lines[-1]
    if height >= 40:
        shown = "\n".join(lines)
        assert "done:1" in shown and "half:1" in shown and "RTX 5090" in shown and "i9-14900K" in shown and "missing" in shown


@pytest.mark.parametrize("detailed", [False, True])
@pytest.mark.parametrize("width", [48, 100])
def test_usage_panel_shows_gpus_and_cpu(monkeypatch, width, detailed):
    hot = computer_usage.Usage(1, "RTX 5090", None, None, None, 91, None, None)  # Reports little
    monkeypatch.setattr(computer_usage, "read_usage", lambda: [CARD, hot])
    monkeypatch.setattr(computer_usage.CpuReader, "read", lambda self: CPU)
    monitor = computer_usage.ComputerMonitor()
    assert monitor.panel() is None
    monitor.read()
    shown = render(monitor.panel(detailed), width)
    assert ("Small" in shown) is detailed and "Small" in render(monitor.panel(cores=True), width)
    for text in ("97%", "21/32 GB", "66°C", "410/575 W", "91°C", "GPU 1", "12%", "30/188 GB", "71°C", "1 off"):
        assert text in shown
    assert max(map(len, shown.splitlines())) <= width


def test_usage_panel_works_without_a_gpu_or_cpu_details(monkeypatch):
    monkeypatch.setattr(computer_usage, "read_usage", lambda: [])
    monkeypatch.setattr(computer_usage.CpuReader, "read", lambda self: computer_usage.CpuUsage("CPU", 0, (0.0,), None, None, None))
    monitor = computer_usage.ComputerMonitor()
    monitor.read()
    assert "1 cores" not in render(monitor.panel(True), 48) and "GPU" not in render(monitor.panel())
    monkeypatch.setattr(computer_usage.CpuReader, "read", lambda self: None)
    monitor.read()
    assert monitor.panel() is None


def test_cpu_usage_is_measured_for_each_core(monkeypatch):
    # user nice system idle iowait irq softirq steal: CPU 1 works, CPUs 2 and 3 are one faulty core
    first = "cpu 0 0 0 0 0 0 0 0\n" + "".join(f"cpu{n} 0 0 0 0 0 0 0 0\n" for n in range(4)) + "intr 5\n"
    second = "cpu 100 0 0 250 50 0 0 0\ncpu0 0 0 0 100 0 0 0 0\ncpu1 80 0 10 10 0 0 0 0\ncpu2 9 0 0 0 0 0 0 0\ncpu3 0 0 0 9 0 0 0 0\n"
    files = {"/proc/stat": first, "/proc/meminfo": "MemTotal: 2097152 kB\nMemAvailable: 1048576 kB\n",
             "/proc/cpuinfo": "model name\t: 13th Gen Intel(R) Core(TM) i9-13900K\n"}
    monkeypatch.setattr(computer_usage, "_read_text", lambda path: files.get(str(path), ""))
    monkeypatch.setattr(computer_usage.cpu_guard, "same_core", lambda cpu: frozenset({cpu // 2 * 2, cpu // 2 * 2 + 1}))
    monkeypatch.setattr(computer_usage.cpu_guard, "bad_cpus", lambda: {2, 3})
    reader = computer_usage.CpuReader()
    assert reader.read().busy == 0
    files["/proc/stat"] = second
    cpu = reader.read()
    assert (cpu.name, round(cpu.busy), cpu.memory, cpu.total, cpu.heat) == ("Core i9-13900K", 25, 1, 2, None)
    assert round(cpu.cores[0]) == 90 and cpu.cores[1] is None and cpu.small == ()
    files["/sys/devices/cpu_atom/cpus"] = "2-3\n"
    cpu = computer_usage.CpuReader().read()
    assert len(cpu.cores) == 1 and cpu.small == (None,)


@pytest.mark.parametrize("height, cores", [(19, False), (20, True)])
def test_the_run_view_shows_cores_only_when_they_fit(tmp_path, monkeypatch, height, cores):
    monkeypatch.setattr(computer_usage, "read_usage", lambda: [CARD])
    monkeypatch.setattr(computer_usage.CpuReader, "read", lambda self: CPU)
    screen = RunScreen(Console(file=io.StringIO(), width=100, height=height), tmp_path, **STATE)
    screen._usage.read()
    shown = render(screen._draw(), 100, height)
    assert "i9-14900K" in shown and ("Small" in shown) is cores and len(shown.splitlines()) <= height


def test_dashboard_ranks_finished_runs_first(results):
    snapshot = dashboard.Reader().read()
    assert [run.config["model"] for run, _ in snapshot.scores][0] == "done:1"
    assert [run.config["model"] for run in snapshot.stopped] == ["half:1"]
    assert snapshot.running[0]["window_index"] == 45


def test_help_covers_every_command_and_typos_get_a_suggestion(capsys):
    cli.main(["--help"])
    shown = capsys.readouterr().out
    for name in ("setup", *cli.MENU_SECTIONS, *cli.DESCRIPTIONS):
        assert name in shown
    assert cli.main(["progres"]) == 2
    assert "./start.sh progress" in capsys.readouterr().err


def test_menu_opens_without_tmux_when_it_cannot_be_used(monkeypatch):
    for name in ("TMUX", "STY", "ENERGY_NO_TMUX"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tmux.shutil, "which", lambda name: None)
    assert tmux.open_session("menu") is None
    monkeypatch.setattr(tmux.shutil, "which", lambda name: "/usr/bin/tmux")
    monkeypatch.setenv("TMUX", "/tmp/x,1,0")  # Never one tmux inside another
    assert tmux.open_session("menu") is None


@pytest.mark.skipif(not shutil.which("tmux"), reason="tmux is not installed")
@pytest.mark.parametrize("key", [b"d", b"D", b"\x04"])
def test_ctrl_b_then_d_leaves_the_session_running(tmp_path, monkeypatch, key):
    """Pressed on a real terminal, also with Shift, Caps Lock or Ctrl held."""
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    command = ["tmux", "-S", str(tmp_path / "socket"), "-f", str(tmux.PROJECT_ROOT / "scripts" / "tmux.conf")]
    ours, theirs = pty.openpty()
    try:
        client = subprocess.Popen([*command, "new-session", "sleep 30"], stdin=theirs, stdout=theirs, stderr=theirs, start_new_session=True)
        drain = threading.Thread(target=lambda: [None for _ in iter(lambda: _read(ours), b"")], daemon=True)
        drain.start()
        time.sleep(1)
        os.write(ours, b"\x02")
        time.sleep(0.1)
        os.write(ours, key)
        assert client.wait(5) == 0
        assert subprocess.run([*command, "has-session"], capture_output=True).returncode == 0
    finally:
        subprocess.run([*command, "kill-server"], capture_output=True)
        os.close(theirs)


def _read(descriptor):
    try:
        return os.read(descriptor, 4096)
    except OSError:
        return b""


@pytest.mark.parametrize("key", [b"\x02", b"\x02d", b"q", b"\x1b", b"\x04"])
def test_dashboard_outside_tmux_closes(results, monkeypatch, key):
    ours, theirs = pty.openpty()
    with os.fdopen(theirs, "r+b", buffering=0) as terminal:
        monkeypatch.setattr(dashboard.sys, "stdin", terminal)
        monkeypatch.setattr(dashboard, "Console", lambda: Console(file=io.StringIO(), width=100, height=30, force_terminal=True))
        threading.Timer(0.3, os.write, (ours, key)).start()
        assert dashboard.show(refresh=0.1) is None
    os.close(ours)


@pytest.mark.skipif(not shutil.which("tmux"), reason="tmux is not installed")
def test_tmux_settings_are_accepted(tmp_path):
    command = ["tmux", "-S", str(tmp_path / "socket"), "-f", str(tmux.PROJECT_ROOT / "scripts" / "tmux.conf")]
    try:
        subprocess.run([*command, "new-session", "-d", "sleep 30"], check=True, timeout=10)
        checked = subprocess.run([*command, "source-file", command[-1]], capture_output=True, text=True, timeout=10)
        assert (checked.returncode, checked.stdout + checked.stderr) == (0, "")
        assert subprocess.check_output([*command, "show", "-gv", "mouse"], text=True).strip() == "on"
    finally:
        subprocess.run([*command, "kill-server"], capture_output=True)


def test_menu_does_not_reopen_after_the_session_is_closed(monkeypatch):
    for name in ("TMUX", "STY", "ENERGY_NO_TMUX"):
        monkeypatch.delenv(name, raising=False)
    clock = iter([0, 60, 0, 0.1])
    monkeypatch.setattr(tmux.shutil, "which", lambda name: "/usr/bin/tmux")
    monkeypatch.setattr(tmux, "session_exists", lambda: False)
    monkeypatch.setattr(tmux.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(tmux.subprocess, "run", lambda *args, **options: type("Result", (), {"returncode": 1})())
    assert tmux.open_session("menu") == 0      # Closed after a minute
    assert tmux.open_session("menu") is None   # Could not start, so the menu opens without it

"""Checks for finding and avoiding faulty CPU cores."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from energy_anomaly_detection import cli, computer_check
from energy_anomaly_detection.utils import cpu_guard
from test_menu import DOWN, ENTER, keys, project  # noqa: F401

BEFORE_START = computer_check.before_start  # The fixtures replace both
BEFORE_RUN = cpu_guard.before_run
SEGFAULT = "Dec 25 19:19:23 host kernel: {}[50]: segfault at 8 ip 00 sp 00 error 4 in x[3,5+a] likely on CPU {} (core 1, socket 0)\n"


class Computer:
    """Eight cores with two CPU numbers each; 8 and 10 are the fastest."""

    def __init__(self):
        self.answers, self.log, self.tries, self.allowed = {}, "", Counter(), set(range(16))

    def try_cpu(self, cpu):
        self.tries[cpu] += 1
        answer = self.answers.get(cpu, "same")
        return answer(self.tries[cpu]) if callable(answer) else answer


@pytest.fixture
def computer(monkeypatch):
    fake = Computer()
    monkeypatch.setattr(cpu_guard, "all_cpus", lambda: set(range(16)))
    monkeypatch.setattr(cpu_guard, "same_core", lambda cpu: frozenset({cpu // 2 * 2, cpu // 2 * 2 + 1}))
    monkeypatch.setattr(cpu_guard, "_speed", lambda cpu: 6000 if cpu in (8, 10) else 5700)
    monkeypatch.setattr(cpu_guard, "_try_cpu", fake.try_cpu)
    monkeypatch.setattr(cpu_guard, "_read_log", lambda since: fake.log)
    monkeypatch.setattr(os, "sched_getaffinity", lambda process: set(fake.allowed))
    monkeypatch.setattr(os, "sched_setaffinity", lambda process, cpus: setattr(fake, "allowed", set(cpus)))
    return fake


def test_cpu_lists():
    assert cpu_guard.parse_cpus("0-3,8\n") == cpu_guard.parse_cpus("0-3 8") == {0, 1, 2, 3, 8}
    assert cpu_guard.format_cpus({2, 3, 4, 7, 12, 13}) == "2-4,7,12-13" and cpu_guard.format_cpus([]) == ""


def test_a_good_computer_uses_every_core(computer):
    assert cpu_guard.check() == (set(), True)
    assert computer.allowed == set(range(16)) and (cpu_guard.state_folder() / "good_cpus").read_text() == ""
    assert computer.tries[8] == computer.tries[9] > computer.tries[0] == computer.tries[1] > 0  # Every number is tried


@pytest.mark.parametrize("cpu, answer", [(8, "CPU 8 crashed"), (8, "CPU 8 hung"), (2, "wrong number"), (5, "wrong number"),
                                         (8, lambda number: "CPU 8 crashed" if number == 15 else "same")])
def test_a_faulty_core_is_avoided_with_both_its_numbers(computer, cpu, answer):
    computer.answers[cpu] = answer
    bad = {cpu // 2 * 2, cpu // 2 * 2 + 1}
    assert cpu_guard.check() == (bad, True)
    assert computer.allowed == set(range(16)) - bad
    assert cpu_guard.parse_cpus((cpu_guard.state_folder() / "good_cpus").read_text()) == computer.allowed


def test_a_known_faulty_core_stays_avoided_until_a_repair(computer):
    cpu_guard.save_state(bad=[8, 9])
    computer.allowed = set(range(4, 12))  # A limit set by the user is kept
    assert cpu_guard.apply_limit() == {8, 9} and computer.allowed == {4, 5, 6, 7, 10, 11}
    assert cpu_guard.check() == ({8, 9}, True) and computer.tries[8]
    cpu_guard.forget()
    assert cpu_guard.bad_cpus() == set() and computer.allowed == set(range(16))


def test_all_cores_can_be_forced(computer, monkeypatch):
    cpu_guard.save_state(bad=[8, 9])
    monkeypatch.setenv("ENERGY_ALL_CPUS", "1")
    assert cpu_guard.apply_limit() == set() and computer.allowed == set(range(16))


def test_the_difference_between_cpus_and_cores_is_explained(computer, monkeypatch):
    shown = []
    cpu_guard.check(shown.append)
    assert "Testing core 5 of 8 (CPU 8-9)" in shown and shown[-1] == "Testing all 16 CPUs together"
    assert cpu_guard.describe_cpus().startswith("16 CPUs on 8 cores")
    monkeypatch.setattr(cpu_guard, "same_core", lambda cpu: frozenset({cpu}))
    assert cpu_guard.describe_cpus() == "16 CPUs"


def test_every_core_is_tested_and_weak_ones_stay_off(computer):
    cpu_guard.save_state(bad=[0, 1, 8, 9])
    computer.answers[8] = "CPU 8 crashed"
    shown = []
    assert cpu_guard.check(shown.append) == ({0, 1, 8, 9}, True)
    assert sum("Testing core" in text for text in shown) == 8 and computer.tries[0] and computer.tries[8]
    assert cpu_guard.describe_bad({0, 1, 8, 9}) == (
        "2 of 8 cores are weak and not used: CPUs 0-1,8-9. CPUs 0-1 passed this time, but crashed before.")


def test_the_log_is_read_across_restarts(monkeypatch):
    asked = []
    monkeypatch.setattr(cpu_guard.subprocess, "run", lambda command, **options: asked.append(command) or subprocess.CompletedProcess([], 0, "x"))
    assert cpu_guard._read_log(5) == "x"
    assert "_TRANSPORT=kernel" in asked[0] and not {"-k", "-b", "--dmesg"} & set(asked[0])


def test_errors_everywhere_do_not_switch_off_cores(computer):
    computer.answers = {cpu: f"CPU {cpu} crashed" for cpu in range(16)}
    assert cpu_guard.check() == (set(), False) and computer.allowed == set(range(16))


def test_cpus_that_may_not_be_used_are_not_faulty(computer):
    computer.answers = {0: None, 1: None}
    assert cpu_guard.check() == (set(), True)


@pytest.mark.parametrize("crashes, bad", [
    ([8, 9, 8], {8, 9}),                 # One core again and again
    ([8, 8, 9, 10], {8, 9, 10, 11}),     # A second core on a computer with a faulty one
    ([8, 8], set()),                     # Too few to be sure
    ([0, 2, 4, 6, 8, 10, 12, 14] * 3, set()),  # A program error crashes anywhere
])
def test_the_log_shows_faults_that_tests_miss(computer, crashes, bad):
    computer.log = "".join(SEGFAULT.format("python3", cpu) for cpu in crashes) + SEGFAULT.format("firefox", 4) * 9
    assert cpu_guard.check() == (bad, True)


def test_state_that_cannot_be_read_is_ignored():
    path = cpu_guard.state_folder() / "cpu_check.json"
    path.parent.mkdir(parents=True)
    for text in ("{", "[]", '{"bad": ["x"]}', '{"bad": null}'):
        path.write_text(text)
        assert cpu_guard.bad_cpus() == set()


def _script(tmp_path, text):
    path = tmp_path / "script.py"
    path.write_text("from energy_anomaly_detection.utils import cpu_guard\n" + text)
    return [sys.executable, str(path)]


@pytest.mark.parametrize("text, code, tested", [
    ("cpu_guard.mark_started()", 0, 0),
    ("raise TypeError", 1, 1),                               # Crashed while loading
    ("cpu_guard.mark_started(); raise TypeError", 1, 0),     # An ordinary error later on
    ("cpu_guard.mark_started(); import os; os.abort()", -6, 1),
    ("raise SystemExit(2)", 2, 0),
    ("while True: pass", -9, 1),                             # Hangs while loading
    ("cpu_guard.mark_started(); import time; time.sleep(3)", 0, 0),  # Slow, but started
])
def test_a_program_is_watched_while_it_starts(tmp_path, monkeypatch, text, code, tested):
    calls = []
    monkeypatch.setattr(cpu_guard, "START_SECONDS", 2)
    monkeypatch.setattr(cpu_guard, "after_crash", lambda: calls.append(1))
    environment = {**os.environ, "PYTHONPATH": str(Path(cpu_guard.__file__).parents[2])}
    assert cpu_guard.run_watched(_script(tmp_path, text), env=environment, stderr=subprocess.DEVNULL) == code
    assert len(calls) == tested


def test_after_a_crash_the_next_attempt_avoids_the_core(computer, capfd):
    computer.answers[8] = "CPU 8 crashed"
    cpu_guard.after_crash()
    assert computer.allowed == set(range(16)) - {8, 9} and "CPUs 8-9 are not used" in capfd.readouterr().out
    computer.tries.clear()
    computer.log = SEGFAULT.format("python3", 2)
    cpu_guard.after_crash()  # Tested just now: only the log is read
    assert not computer.tries and cpu_guard.bad_cpus() == {2, 3, 8, 9}


def test_the_menu_tests_first_and_can_limit_ollama(computer, project, keys, monkeypatch):  # noqa: F811
    commands = []
    monkeypatch.setattr(computer_check, "_set_ollama", commands.append)
    monkeypatch.setattr(computer_check, "_ollama_cpus", lambda: set())
    computer.answers[8] = "CPU 8 crashed"
    keys(ENTER)
    assert BEFORE_START() and not commands and computer.tries[0]
    assert os.environ[cpu_guard.TESTED]
    computer.tries.clear()
    assert BEFORE_START() and computer.tries[0]  # Tested again, but not asked again
    computer.tries.clear()
    cpu_guard.save_state(ollama_declined=None)
    keys(DOWN + ENTER)
    assert BEFORE_START() and commands == ["0-7,10-15"] and computer.tries[0]


def test_every_start_gets_the_full_test(computer, monkeypatch, capfd):
    for _ in range(2):  # Also directly after another start
        computer.tries.clear()
        BEFORE_RUN()
        assert (computer.tries[8] + computer.tries[9], computer.tries[0] + computer.tries[1]) == (34, 10)
    computer.tries.clear()
    monkeypatch.setenv(cpu_guard.TESTED, "1")  # Another run of the same start
    BEFORE_RUN()
    assert not computer.tries
    monkeypatch.delenv(cpu_guard.TESTED)
    computer.answers[8] = lambda number: "CPU 8 crashed" if number == 14 else "same"
    BEFORE_RUN()
    assert computer.allowed == set(range(16)) - {8, 9} and "not used: CPUs 8-9." in capfd.readouterr().out


def test_the_test_comes_before_the_experiment(monkeypatch):
    order = []
    monkeypatch.setattr(cpu_guard, "before_run", lambda: order.append("test"))
    monkeypatch.setattr(cli, "_run", lambda command, **options: order.append("run") or 0)
    cli.main(["experiment", "run", "--", "--model", "a:1"])
    assert order == ["test", "run"]
    cli.main(["experiment", "run", "--", "--help"])
    assert order == ["test", "run", "run"]


def test_many_faulty_cores_are_reported_before_a_run(computer, project, keys, monkeypatch):  # noqa: F811
    monkeypatch.setattr(computer_check, "_ollama_cpus", lambda: None)
    computer.answers = {cpu: f"CPU {cpu} crashed" for cpu in range(16)}
    keys(ENTER)
    assert not BEFORE_START()


def test_start_script_uses_only_the_good_cores(tmp_path):
    """Checked with the real start.sh and a stand-in for uv."""
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 2 or cpu_guard.all_cpus() != set(cpus):
        pytest.skip("needs every CPU of this computer")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "uv").write_text('#!/bin/sh\nexec taskset -pc $$\n')
    (tmp_path / "bin" / "uv").chmod(0o755)
    cpu_guard.save_state(bad=[cpus[0]])
    environment = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    start = Path(cpu_guard.__file__).parents[2] / "start.sh"
    for extra, expected in (({}, set(cpus[1:])), ({"ENERGY_ALL_CPUS": "1"}, set(cpus))):
        shown = subprocess.run([str(start), "x"], env={**environment, **extra}, capture_output=True, text=True).stdout
        assert cpu_guard.parse_cpus(shown.splitlines()[-1].split(": ")[1]) == expected

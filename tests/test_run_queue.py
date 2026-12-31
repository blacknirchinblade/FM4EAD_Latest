"""Checks for models that are left out of a run, and for continuing with other settings."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import fcntl
import time

import pytest

from energy_anomaly_detection import dashboard, gpus, menu, run_queue
from energy_anomaly_detection.utils import mail_page
from test_dashboard import render
from test_gpus import CARDS, queue  # noqa: F401
from test_menu import DOWN, ENTER, SPACE, keys, project  # noqa: F401
from test_plan import cells, study  # noqa: F401

ABC = menu.Settings(models=["a:1", "b:1", "c:1"], windows=[24], thinking="off", output_root="results/study")


def ran(calls):
    return [command[1] for command, _ in calls]


def test_a_model_left_out_during_the_run_does_not_start(project, monkeypatch):  # noqa: F811
    _, calls = project

    def run(command, env=None):
        calls.append((command, env))
        run_queue.leave_out({"a:1": ["b:1"], "c:1": []}[command[1]] if command[1] != "b:1" else [])  # b comes back while c runs
        return 0

    monkeypatch.setattr(menu, "_run", run)
    assert menu.start_runs(ABC) == 0
    assert ran(calls) == ["a:1", "c:1", "b:1"]


def test_a_trial_and_a_second_run_leave_nothing_out(project):  # noqa: F811
    _, calls = project
    run_queue.leave_out(["a:1"])
    menu.start_runs(ABC, remember=False)
    assert ran(calls) == ["a:1", "b:1", "c:1"]
    calls.clear()
    menu.save_last_run(ABC, finished=False)
    with open(menu.LAST_RUN) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        menu.start_runs(ABC)
    assert ran(calls) == ["a:1", "b:1", "c:1"]


def test_gpus_skip_and_take_back_models(queue, monkeypatch):  # noqa: F811
    work = queue(["slow:1", "slow:2", "c:1", "d:1"])
    monkeypatch.setattr(gpus.GpuServer, "start", lambda self: None)
    with run_queue.owned():
        run_queue.leave_out(["c:1", "d:1"])
        work.step()
        assert run_queue.started() == {"slow:1", "slow:2"}
        assert "Left out here" in render(work.draw(), 100, 40)
        run_queue.leave_out(["d:1"])
        end = time.monotonic() + 20
        while work.step() and time.monotonic() < end:
            time.sleep(0.05)
    assert sorted(model for _, model, *_ in queue.starts()) == ["c:1", "slow:1", "slow:2"]
    assert [job.model for job in work.waiting] == ["d:1"]


def test_a_model_that_comes_back_late_still_uses_the_chosen_gpus(project, monkeypatch):  # noqa: F811
    used = []

    def on_gpus(settings, cards):
        away = [model for model in settings.models if model in run_queue.skipped()]
        used.append([model for model in settings.models if model not in away])
        return 0, [], ["huge:1"] if "huge:1" in settings.models else [], away

    def run(command, env=None):
        run_queue.leave_out([])
        return 0

    monkeypatch.setattr(gpus, "chosen_gpus", lambda settings: CARDS)
    monkeypatch.setattr(gpus, "run_on_gpus", on_gpus)
    monkeypatch.setattr(menu, "_run", run)
    run_queue.leave_out(["b:1"])
    assert menu.start_runs(menu.Settings(models=["a:1", "b:1", "huge:1"], windows=[24], gpus=[0, 1])) == 0
    assert used == [["a:1", "huge:1"], ["b:1"]]


@pytest.fixture
def running(project):  # noqa: F811
    """A run that works on a:1 now."""
    menu.save_last_run(ABC, finished=False)
    with open(menu.LAST_RUN) as lock, run_queue.owned():
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_queue.mark_started("a:1")
        yield


def test_only_waiting_models_can_be_left_out(running, keys):  # noqa: F811
    keys(SPACE + ENTER)  # b:1 is the first in the list
    assert run_queue.edit() == 0
    assert run_queue.left_out() == {"b:1"}
    keys(SPACE + DOWN + SPACE + ENTER)
    run_queue.edit()
    assert run_queue.left_out() == {"c:1"}


def test_a_model_that_starts_while_the_question_is_open_goes_on(running, monkeypatch):
    told = []

    def answer(*_, **__):
        run_queue.mark_started("b:1")
        return []

    monkeypatch.setattr(menu, "_checkbox", answer)
    monkeypatch.setattr(run_queue, "_tell", lambda message: told.append(message) or 0)
    run_queue.edit()
    assert run_queue.left_out() == {"c:1"} and "b:1 has just started" in told[0]


def test_a_run_of_an_older_version_is_not_changed(project, monkeypatch):  # noqa: F811
    told = []
    monkeypatch.setattr(run_queue, "_tell", lambda message: told.append(message) or 0)
    assert run_queue.edit() == 0 and "no run" in told.pop()
    menu.save_last_run(ABC, finished=False)
    with open(menu.LAST_RUN) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_queue.edit()
    assert "older version" in told[0]


def test_a_model_that_comes_back_after_the_run_can_be_continued(project, keys):  # noqa: F811
    menu.save_last_run(ABC, finished=True)
    run_queue.leave_out(["b:1"])
    keys(DOWN + SPACE + ENTER + ENTER)
    run_queue.edit()
    assert menu.stopped_run() and not run_queue.left_out()


def test_left_out_models_do_not_count_as_missing(study):  # noqa: F811
    study("a:1", 24, [1, 18])
    study("a:1", 48, [1, 18])
    study("b:1", 24, [1])
    run_queue.leave_out(["b:1"])
    snapshot = dashboard.Reader().read()
    shown = snapshot.plan
    assert {cell.state for key, cell in cells(shown).items() if key[0] == "b:1"} == {"left out"}
    assert (shown.finished, shown.total, shown.time_left) == (2, 2, "finished")
    text = render(dashboard.draw(snapshot, menu.console), 100, 40)
    assert "left out" in text and "2 of 2 runs finished" in text and "edit queue" in text
    report = mail_page.Report()
    report.cells = [cell for cell in shown.cells if cell.state != "left out"]
    assert "2 finished" in mail_page._counts(report.cells)
    study("b:1", 48, [1, 18])  # Results from another computer
    assert cells(dashboard.Reader().read().plan)["b:1", "off", 48].state == "finished"


def test_continuing_with_other_gpus_and_models(project, keys, monkeypatch):  # noqa: F811
    seen = []
    monkeypatch.setattr(gpus, "list_gpus", lambda: CARDS)
    monkeypatch.setattr(menu, "choose_models", lambda current: ["c:1", "new:1"])
    monkeypatch.setattr(gpus, "choose_gpus", lambda current: [1])
    monkeypatch.setattr(menu, "start_runs", lambda settings: seen.append(settings) or 0)
    menu.save_last_run(menu.Settings(models=["a:1", "c:1"], windows=[24], gpus=[0, 1], seed=7), finished=False)
    keys("2" + ENTER)  # Change GPUs or models first
    keys(DOWN + ENTER + DOWN * 2 + ENTER + "1" + ENTER)  # Models, GPUs, Start
    menu.offer_to_continue()
    [settings] = seen
    assert settings.models == ["a:1", "c:1", "new:1"] and settings.gpus == [1] and settings.seed == 7
    assert run_queue.left_out() == {"a:1"}

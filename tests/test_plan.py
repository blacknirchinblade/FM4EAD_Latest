"""Checks for the whole plan and the problems on the dashboard."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import fcntl
import io
import json
import time
from datetime import datetime

import pytest
from rich.console import Console

from energy_anomaly_detection import dashboard, menu, plan
from energy_anomaly_detection.utils import computer_usage
from test_dashboard import CARD, CPU, render
from test_menu import project  # noqa: F401


@pytest.fixture
def study(project, monkeypatch):  # noqa: F811
    """A plan of two models and two window sizes, of which some are done. Buildings 1 and 18 exist."""
    root, _ = project
    monkeypatch.setattr(computer_usage, "read_usage", lambda: [CARD])
    monkeypatch.setattr(computer_usage.CpuReader, "read", lambda self: CPU)
    monkeypatch.setattr(plan, "can_think", lambda model: True)
    monkeypatch.setattr(menu, "free_gb", lambda folder: 500)
    settings = menu.Settings(models=["a:1", "b:1"], windows=[24, 48], thinking="off", output_root="results/study")
    menu.save_last_run(settings, finished=False)

    def run(model, window, buildings, mode="off", failed=0, seconds=10, finished=None, total=2, stamp="1", **config):
        folder = root / "results" / "study" / f"ws{window}" / f"{model[0]}_{mode}_{stamp}"
        for building in buildings:
            (folder / f"building_{building}").mkdir(parents=True)
            (folder / f"building_{building}" / "building_summary.json").write_text(json.dumps(
                {"overall_f1": 0.5, "overall_range_f_score": 0.625, "total_llm_calls": 10, "total_errors": failed, "total_processing_time": 10 * seconds}))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "experiment_config.json").write_text(json.dumps(
            {"model": model, "window_size": window, "thinking_mode": mode, "buildings_selected": total, "timestamp": stamp, **config}))
        if len(buildings) == total if finished is None else finished:
            (folder / "experiment_summary.json").write_text("{}")
        return folder

    run.settings, run.root = settings, root
    return run


def cells(shown):
    return {(cell.model, cell.mode, cell.window): cell for cell in shown.cells}


def test_plan_shows_what_is_finished_running_and_waiting(study):
    study("a:1", 24, [1, 18])
    study("a:1", 48, [1])
    folder = study("b:1", 24, [18])
    with open(folder / ".run.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        shown = dashboard.Reader().read().plan
    found = cells(shown)
    assert [found[key].state for key in (("a:1", "off", 24), ("a:1", "off", 48), ("b:1", "off", 24), ("b:1", "off", 48))] == [
        "finished", "stopped", "running", "waiting"]
    assert shown.finished == 1 and not shown.active and found["b:1", "off", 24].share == 0.5
    # Building 1 has 3 windows with anomalies and building 18 has 5; the finished ones are not counted
    assert found["b:1", "off", 24].calls_left == 3 and found["a:1", "off", 24].calls_left == 0


def test_runs_with_other_buildings_or_folders_are_not_part_of_the_plan(study):
    study("a:1", 24, [1], total=1)
    study("b:1", 24, [1, 18], prompt_profile="meter_indices_v1")
    assert {cell.state for cell in dashboard.Reader().read().plan.cells} == {"waiting"}


def test_time_left_uses_measured_speeds_and_all_gpus(monkeypatch):
    def cell(model, seconds, left):
        return plan.Cell(model, "off", 24, "running" if left else "finished", score=plan.Score(seconds=seconds), calls_left=left)

    asked = []
    monkeypatch.setattr(plan, "format_time_left", lambda seconds, now: asked.append(seconds) or "x left")
    assert plan._time_left([cell("a", 10, 0), cell("a", None, 100)], 1, True) == "about x left"
    assert plan._time_left([cell("a", 10, 0), cell("b", None, 100)], 2, True) == "roughly x left"  # Guessed from another model
    assert asked == [1000, 500]
    assert "after the first building" in plan._time_left([cell("a", None, 5)], 1, True)
    assert "after the first building" in plan._time_left([cell("a", 10, 5)], 1, False)  # Without the dataset
    assert plan._time_left([cell("a", 10, 0)], 1, True) == "finished"


@pytest.mark.parametrize("requested, seen, thinks, expected", [
    ("both", [], True, ["off", "on"]), ("both", [], False, ["off"]), ("both", ["off"], True, ["off", "on"]),
    ("both", ["on"], True, ["on"]), ("both", ["off", "on"], False, ["off", "on"]),
    ("off", [], True, ["off"]), ("off", ["on"], True, ["on"]), ("on", ["off", "on"], True, ["on"]),
])
def test_a_model_with_one_thinking_mode_is_counted_once(monkeypatch, tmp_path, requested, seen, thinks, expected):
    monkeypatch.setattr(plan, "can_think", lambda model: thinks)
    runs = [menu.SavedRun(tmp_path, {"model": "a:1", "thinking_mode": mode}, 0, 1, False, False) for mode in seen]
    assert plan.modes_of("a:1", requested, runs) == expected


def test_looking_at_a_model_never_loads_it(monkeypatch):
    asked = []

    def post(url, json, timeout):
        asked.append(url)
        raise plan.requests.ConnectionError

    monkeypatch.setattr(plan.requests, "post", post)
    assert plan.can_think("unknown:1") and asked[0].endswith("/api/show")


def test_problems_are_found(study, monkeypatch):
    assert dashboard.Reader().read().problems == []
    monkeypatch.setattr(menu, "free_gb", lambda folder: 5)
    monkeypatch.setattr(computer_usage, "read_usage", lambda: [computer_usage.Usage(1, "x", 1, 1, 2, 92, 1, 2)])
    study("a:1", 24, [1, 18], failed=2)
    folder = study("a:1", 48, [1])
    (folder / ".live.json").write_text(json.dumps({"model": "a:1", "window_size": 48, "answers": 40, "failed": 10,
                                                   "last_answer": time.time() - 4000, "seconds_per_answer": 2}))
    study("b:1", 24, [1])
    (study.root / "results" / "study" / "restarts.log").write_text(
        "2020-01-01 10:00:00  a:1  24h  attempt 1 ended with code 1\nbroken\n"
        f"{datetime.now():%F %T}  a:1  attempt 1 ended with code 245\n{datetime.now():%F %T}  b:1  24h  attempt 1 ended with code 1\n")
    with open(folder / ".run.lock", "w") as lock, open(menu.LAST_RUN) as whole:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fcntl.flock(whole, fcntl.LOCK_EX)
        text = "\n".join(problem for problem, _ in dashboard.Reader().read().problems)
    for expected in ("a:1, 48h: no answer", "a:1, 48h: 25% of answers", "GPU 1 is 92", "Only 5 GB", "2 restarts", "(b:1, 24h)",
                     "a:1, 24h: 20% of answers", "b:1, 24h: stopped"):
        assert expected in text


@pytest.mark.parametrize("saved", ["{", "[]", "{}", '{"settings": 5}', '{"settings": {"models": 3}}'])
def test_damaged_settings_only_hide_the_plan(study, saved):
    menu.LAST_RUN.write_text(saved)
    assert dashboard.Reader().read().plan is None


@pytest.mark.parametrize("width, height", [(40, 12), (60, 20), (80, 24), (80, 45), (130, 24), (130, 45), (220, 60)])
def test_plan_and_problems_fit_every_terminal(study, width, height):
    study("a:1", 24, [1, 18], failed=2)
    snapshot = dashboard.Reader().read()
    lines = render(dashboard.draw(snapshot, Console(file=io.StringIO(), width=width, height=height)), width, height).splitlines()
    assert len(lines) == height and max(map(len, lines)) <= width
    shown = "\n".join(lines)
    if height >= 24:
        assert "1 of 4 runs finished" in shown and "20% of answers" in shown and "waiting" in shown and "0.500" in shown
        assert ("0.500 / 0.625" in shown) is ("F1 / Range F1" in shown)
        assert "Range F1" in shown or width < 130
        assert "Best scores" not in shown  # The table already shows every score


def test_other_results_stay_visible(study):
    study("a:1", 24, [1, 18])
    study("c:1", 24, [1, 18])
    snapshot = dashboard.Reader().read()
    assert "c:1" in render(dashboard.draw(snapshot, Console(file=io.StringIO(), width=130, height=45)), 130, 45)


def test_range_f1_is_shown_when_there_is_room(study):
    study("a:1", 24, [1, 18])
    shown = dashboard.Reader().read().plan
    assert "0.500 / 0.625" in render(dashboard._plan_panel(shown, 60, 9), 60)
    narrow = render(dashboard._plan_panel(shown, 45, 9), 45)
    assert "0.500" in narrow and "0.625" not in narrow and "Range" not in narrow

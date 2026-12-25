"""Checks for finding wrong saved results."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import re

import pandas as pd
import pytest

from energy_anomaly_detection import cleanup, menu, result_check
from test_menu import project  # noqa: F401
from test_resume_all_buildings import FakeModel, workspace  # noqa: F401

LABELS = {building: [int(hour % 24 == 3) for hour in range(48)] for building in (1, 2, 3)}


@pytest.fixture
def saved(workspace):  # noqa: F811
    _, run, root = workspace
    run(FakeModel())
    return lambda: menu.find_runs(root / "out")[0]


def change(path, old, new):
    text, count = re.subn(old, new, path.read_text(), count=1)
    assert count == 1
    path.write_text(text)


def test_correct_results_pass_and_are_not_read_twice(saved, monkeypatch):
    assert result_check.check_run(saved(), LABELS) == []
    monkeypatch.setattr(result_check, "check_building", lambda *args: ["read again"])
    assert result_check.check_run(saved(), LABELS) == []


@pytest.mark.parametrize("file, old, new, message", [
    ("building_2/building_summary.json", r'"overall_f1": 1.0', '"overall_f1": 0.98', "overall_f1"),
    ("building_2/building_summary.json", r'"true_positives": 2', '"true_positives": 3', "true_positives"),
    ("building_2/llm_interactions.jsonl", r"\[3\]", "[4]", "differs from the model's answer"),
    ("building_2/building_summary.json", r"\{", "", "could not be read"),
    ("all_buildings_metrics.csv", r"\n2,(.*?),1\.0,", r"\n2,\1,0.5,", "all_buildings_metrics.csv"),
])
def test_every_kind_of_wrong_number_is_found(saved, file, old, new, message):
    change(saved().folder / file, old, new)
    problems = result_check.check_run(saved(), LABELS)
    assert {building for building, _ in problems} == {"2"} and message in problems[0][1]


def test_changed_labels_are_found(saved):
    path = saved().folder / "building_3" / "predictions_detailed.csv"
    hours = pd.read_csv(path)
    hours.loc[10, "true_label"] = 1
    hours.to_csv(path, index=False)
    assert "labels" in result_check.check_run(saved(), LABELS)[0][1]


def test_wrong_buildings_are_kept_and_run_again(saved, monkeypatch, workspace):  # noqa: F811
    run = saved()
    change(run.folder / "building_2" / "building_summary.json", r'"overall_f1": 1.0', '"overall_f1": 0.98')
    wrong = [(run, result_check.check_run(run, LABELS))]
    monkeypatch.setattr(cleanup, "ask_yes_no", lambda *args, **options: False)
    assert not result_check.ask_to_repeat(wrong) and saved().finished
    monkeypatch.setattr(cleanup, "ask_yes_no", lambda *args, **options: True)
    assert result_check.ask_to_repeat(wrong) and not saved().finished
    assert len(list((run.folder / "interrupted").iterdir())) == 1
    model = FakeModel()
    workspace[1](model, "--resume")
    assert model.calls == 2 and saved().finished  # Only the wrong building
    assert result_check.check_run(saved(), LABELS) == []

"""Checks that saved experiments get the scores of today without asking a model."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import csv
import json

import pytest

from energy_anomaly_detection.evaluation import recalculate
from energy_anomaly_detection.evaluation.advanced_metrics import EXTRA_SCORES, METRICS_VERSION
from test_resume_all_buildings import FakeModel, metrics, only_folder, workspace  # noqa: F401


def make_old(folder):
    """Turn a new experiment into one that was saved before metrics version 3."""
    for path in (*folder.glob("building_*/building_summary.json"), folder / "experiment_config.json"):
        saved = json.loads(path.read_text())
        saved = {key: value for key, value in saved.items() if not key.endswith(EXTRA_SCORES)}
        if "overall_vus_pr" in saved:
            saved["overall_vus_pr"] = 0.99
        if "metrics_version" in saved:
            saved["metrics_version"] = 2
        path.write_text(json.dumps(saved))
    table = folder / "all_buildings_metrics.csv"
    rows = [{key: value for key, value in row.items() if not key.endswith(EXTRA_SCORES)} for row in csv.DictReader(open(table))]
    with open(table, "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summaries(folder):
    return {path.parent.name: json.loads(path.read_text()) for path in folder.glob("building_*/building_summary.json")}


def test_an_update_gives_the_scores_of_a_new_run(workspace):  # noqa: F811
    _, run, tmp_path = workspace
    run(FakeModel())
    folder = only_folder(tmp_path / "out")
    new, table, summary = summaries(folder), metrics(folder), json.loads((folder / "experiment_summary.json").read_text())
    make_old(folder)
    assert summaries(folder) != new
    assert recalculate.update_experiment(folder, workers=1) == len(new)
    for name, building in summaries(folder).items():
        assert building == new[name]
    assert [{**row} for row in metrics(folder)] == [{**row} for row in table]
    updated = json.loads((folder / "experiment_summary.json").read_text())
    for name in ("vus_pr", *EXTRA_SCORES):
        assert updated[f"{name}_statistics"] == pytest.approx(summary[f"{name}_statistics"])
    assert json.loads((folder / "experiment_config.json").read_text())["metrics_version"] == METRICS_VERSION


def test_a_run_from_before_is_continued_and_updated(workspace):  # noqa: F811
    _, run, tmp_path = workspace
    run(FakeModel(), "--max-buildings", "1")
    folder = only_folder(tmp_path / "out")
    make_old(folder)
    run(FakeModel(), "--resume")
    assert only_folder(tmp_path / "out") == folder  # Not started anew
    assert all(building["overall_vus_pr"] != 0.99 and "overall_mcc" in building for building in summaries(folder).values())
    assert json.loads((folder / "experiment_config.json").read_text())["metrics_version"] == METRICS_VERSION


def test_answers_that_do_not_belong_to_the_scores_change_nothing(workspace):  # noqa: F811
    _, run, tmp_path = workspace
    run(FakeModel())
    folder = only_folder(tmp_path / "out")
    make_old(folder)
    building = next(folder.glob("building_*/building_summary.json"))
    building.write_text(json.dumps({**json.loads(building.read_text()), "overall_f1": 0.123}))
    before = building.read_text()
    with pytest.raises(ValueError):
        recalculate.update_experiment(folder, workers=1)
    assert building.read_text() == before
    assert json.loads((folder / "experiment_config.json").read_text())["metrics_version"] == 2

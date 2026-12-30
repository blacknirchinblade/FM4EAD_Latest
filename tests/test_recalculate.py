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


def make_generous(folder):
    """Turn a new experiment into one of version 3, where touching an anomaly gave range precision half the points."""
    def change(value):
        if isinstance(value, dict):
            return {key: 0.77 if key.endswith(("range_precision", "range_f_score", "range_f")) and item else change(item) for key, item in value.items()}
        return [change(item) for item in value] if isinstance(value, list) else value

    for path in (*folder.glob("building_*/building_summary.json"), folder / "experiment_summary.json"):
        saved = change(json.loads(path.read_text()))
        if "range_f_score_statistics" in saved:
            saved["range_f_score_statistics"]["mean"] = 0.77
        path.write_text(json.dumps(saved))
    for path in folder.glob("building_*/window_predictions.jsonl"):
        path.write_text("".join(json.dumps(change(json.loads(line))) + "\n" for line in path.read_text().splitlines()))
    for path in (*folder.glob("building_*/windows.csv"), folder / "all_buildings_metrics.csv"):
        rows = [{key: "0.77" if key.endswith(("range_precision", "range_f_score")) and value else value for key, value in row.items()}
                for row in csv.DictReader(open(path))]
        with open(path, "w", newline="") as file:
            writer = csv.DictWriter(file, rows[0])
            writer.writeheader()
            writer.writerows(rows)
    config = folder / "experiment_config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "metrics_version": 3}))


class WideModel(FakeModel):
    """Flag the anomalous hour and the hour after it."""

    def generate_response(self, *args, **kwargs):
        answer = super().generate_response(*args, **kwargs)
        return {**answer, "content": '{"anomaly_indices": [3, 4]}'}


def everything(folder):
    """Every saved file that holds scores."""
    def rows(path):
        return [dict(row) for row in csv.DictReader(open(path))]

    windows = [[json.loads(line) for line in path.read_text().splitlines()] for path in sorted(folder.glob("building_*/window_predictions.jsonl"))]
    summary = json.loads((folder / "experiment_summary.json").read_text())
    best = summary["top_5_buildings_by_f1"] + summary["bottom_5_buildings_by_f1"]
    return summaries(folder), windows, [rows(path) for path in sorted(folder.glob("building_*/windows.csv"))], metrics(folder), \
        best, summary["range_f_score_statistics"]["mean"]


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


def test_the_range_scores_are_updated_in_every_file(workspace):  # noqa: F811
    _, run, tmp_path = workspace
    run(WideModel())
    folder = only_folder(tmp_path / "out")
    new = everything(folder)
    assert new[2][0][0]["range_precision"] == "0.5" and new[2][0][0]["range_recall"] == "1.0"
    make_generous(folder)
    assert all(old != updated for old, updated in zip(everything(folder), new))
    recalculate.update_experiment(folder, workers=1)
    assert everything(folder) == new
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

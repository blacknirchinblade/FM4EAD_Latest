"""Checks for retry accounting and failed windows."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import importlib.util
import logging
import sys
from pathlib import Path

import pandas as pd
import pytest

from energy_anomaly_detection.models.llm_interface import LLMInterface
from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder


RUNNER_PATH = Path(__file__).resolve().parents[1] / "experiments" / "zero_shot_llm" / "run_all_buildings.py"


@pytest.fixture(scope="module")
def runner():
    sys.path.insert(0, str(RUNNER_PATH.parent))
    spec = importlib.util.spec_from_file_location("run_all_buildings_failures", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Scripted(LLMInterface):
    """Return the given answers in order."""

    def __init__(self, *answers):
        super().__init__("fake")
        self.answers = list(answers)

    def generate_response(self, prompt, max_tokens=-1, temperature=0.0, **kwargs):
        return {"success": True, "content": self.answers.pop(0),
                "prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}


def run(runner, tmp_path, model, **options):
    building = pd.DataFrame({
        "building_id": 1,
        "timestamp": pd.date_range("2016-01-01", periods=24, freq="h"),
        "meter_reading": [10.0] * 24,
        "anomaly": [int(hour == 3) for hour in range(24)],
    })
    return runner.process_building(
        building_id=1, building_data=building, model=model, prompt_builder=PromptBuilder(),
        window_size=24, feature_categories=[], prompt_technique="base", base_experiment_dir=tmp_path,
        logger=logging.getLogger("test"), prompt_profile="meter_indices_v1", **options,
    )


def test_retry_is_counted_with_its_tokens(runner, tmp_path):
    # The first answer looks like labels but has the wrong length, so the runner asks again.
    log = run(runner, tmp_path, Scripted("[0, 0, 1, 0, 0, 0, 0]", '{"anomaly_indices": [3]}'))
    assert log.overall_f1 == 1.0
    assert log.total_retries == 1
    assert log.total_tokens == 220


def test_parallel_worker_crash_is_scored_as_a_miss(runner, tmp_path, monkeypatch):
    def crash(arguments):
        raise RuntimeError("worker died")

    monkeypatch.setattr(runner, "process_window_parallel", crash)
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)
    log = run(runner, tmp_path, Scripted(), parallel_windows=2)
    assert log.total_errors == 1
    assert log.false_negatives == 1
    assert log.overall_recall == 0.0


def test_leftover_hours_form_one_shorter_window(runner, tmp_path):
    building = pd.DataFrame({
        "building_id": 1, "timestamp": pd.date_range("2016-01-01", periods=240, freq="h"),
        "meter_reading": [10.0] * 240, "anomaly": [int(hour in (5, 200, 239)) for hour in range(240)],
    })
    windows = runner.get_building_windows(building, 96)
    assert [len(window) for window in windows] == [96, 96, 48]
    assert [len(window) for window in runner.get_building_windows(building, 96, stride=48)] == [96] * 4
    assert [len(window) for window in runner.get_building_windows(building, 24)] == [24] * 10
    calls = runner.plan_calls(building, [1], 96, 96, None, "off")[1]
    assert calls.tolist() == [1, 1, 2]

    model = Scripted('{"anomaly_indices": [5]}', '{"anomaly_indices": [8, 47]}')
    log = runner.process_building(
        building_id=1, building_data=building, model=model, prompt_builder=PromptBuilder(), window_size=96,
        feature_categories=[], prompt_technique="base", base_experiment_dir=tmp_path,
        logger=logging.getLogger("test"), prompt_profile="meter_indices_v1",
    )
    assert (log.true_positives, log.false_positives, log.false_negatives) == (3, 0, 0)
    assert log.true_negatives == 237


def test_every_window_and_hour_is_saved_with_its_status(runner, tmp_path, caplog):
    building = pd.DataFrame({
        "building_id": 1, "timestamp": pd.date_range("2016-01-01", periods=96, freq="h"),
        "meter_reading": [float(hour) for hour in range(96)], "anomaly": [int(hour in (3, 30, 50)) for hour in range(96)],
    })
    code = "```python\nimport numpy as np\n```"
    model = Scripted('{"anomaly_indices": [3], "explanations": [{"index": 3, "reason": "Peak"}]}',
                     code, '{"anomaly_indices": [6]}', code, "I cannot help", '{"anomaly_indices": [24]}')
    caplog.set_level(logging.INFO, logger="test")
    log = runner.process_building(
        building_id=1, building_data=building, model=model, prompt_builder=PromptBuilder(), window_size=24,
        feature_categories=[], prompt_technique="base", base_experiment_dir=tmp_path,
        logger=logging.getLogger("test"), prompt_profile="meter_indices_v1",
    )
    assert log.total_errors == 1
    folder = tmp_path / "building_1"
    assert {path.name for path in folder.iterdir()} == {
        "building_config.json", "building_summary.json", "failed_windows.txt", "llm_interactions.jsonl",
        "predictions_detailed.csv", "window_predictions.jsonl", "windows.csv"}

    hours = pd.read_csv(folder / "predictions_detailed.csv", keep_default_na=False)
    assert hours["meter_reading"].tolist() == building["meter_reading"].tolist()
    assert hours["true_label"].tolist() == building["anomaly"].tolist()
    assert pd.to_datetime(hours["timestamp"]).tolist() == building["timestamp"].tolist()
    assert hours[hours["predicted_label"] == 1].index.tolist() == [3, 30]
    assert hours["status"][::24].tolist() == ["answered", "answered", "failed", "skipped"]
    assert hours["explanation"][3] == "Peak"

    windows = pd.read_csv(folder / "windows.csv")
    assert windows["status"].tolist() == ["answered", "answered", "failed", "skipped"]
    assert windows["rejected_attempts"].tolist() == [0, 1, 3, 0]
    assert windows["f1_score"].isna().tolist() == [False, False, True, True]
    text = (folder / "failed_windows.txt").read_text()
    for expected in ("Window 2,", "wrote program code", "no answer in the requested format", "index outside 0 to 23", "I cannot help"):
        assert expected in text
    lines = [record.getMessage() for record in caplog.records if "window" in record.getMessage()]
    assert "Building 1, window 1: answered, 1 of 24 hours flagged" in lines[1] and "attempt 1 wrote program code" in lines[1]


def test_vus_of_a_window_that_is_anomalous_all_the_time():
    from energy_anomaly_detection.evaluation.advanced_metrics import compute_vus_pr

    assert compute_vus_pr([1] * 6, [1] * 6) == pytest.approx(1)
    assert 0 < compute_vus_pr([1] * 6, [0, 0, 0, 1, 0, 0]) <= 1

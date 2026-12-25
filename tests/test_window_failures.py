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

"""Checks for sampling normal windows to measure false alarms."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import argparse
import importlib.util
import json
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
    spec = importlib.util.spec_from_file_location("run_all_buildings_normal", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class AlwaysFlags(LLMInterface):
    """Flag hours 3 and 5 in every window."""

    def __init__(self):
        super().__init__("fake")
        self.calls = 0

    def generate_response(self, prompt, max_tokens=-1, temperature=0.0, **kwargs):
        self.calls += 1
        return {"success": True, "content": '{"anomaly_indices": [3, 5]}'}


def make_building(days=11, anomalous_days=1):
    labels = [int(hour % 24 == 3 and hour // 24 < anomalous_days) for hour in range(24 * days)]
    return pd.DataFrame({
        "building_id": 1,
        "timestamp": pd.date_range("2016-01-01", periods=len(labels), freq="h"),
        "meter_reading": [90.0 if label else 10.0 for label in labels],
        "anomaly": labels,
    })


def run_building(runner, tmp_path, setting, parallel=1):
    model = AlwaysFlags()
    log = runner.process_building(
        building_id=1, building_data=make_building(), model=model, prompt_builder=PromptBuilder(),
        window_size=24, feature_categories=[], prompt_technique="base",
        base_experiment_dir=tmp_path / f"{setting}_{parallel}", logger=logging.getLogger("test"),
        prompt_profile="meter_indices_v1", parallel_windows=parallel, normal_windows=setting,
    )
    return log, model


@pytest.mark.parametrize("value, expected", [
    ("off", "off"), ("0", "off"), ("0%", "off"), ("10%", "10%"), ("2.5%", "2.5%"),
    ("20", "20"), ("ALL", "all"), ("100%", "all"),
])
def test_accepted_amounts(runner, value, expected):
    assert runner.parse_normal_windows(value) == expected


@pytest.mark.parametrize("value", ["-1", "110%", "-5%", "ten", "1.5", "nan%", ""])
def test_rejected_amounts(runner, value):
    with pytest.raises(argparse.ArgumentTypeError):
        runner.parse_normal_windows(value)


def test_selection_is_repeatable_nested_and_only_normal(runner):
    windows = runner.get_building_windows(make_building(days=101), 24)
    ten, twenty = (runner.select_normal_windows(windows, value, 1) for value in ("10%", "20%"))
    assert len(ten) == 10 and len(twenty) == 20
    assert ten < twenty
    assert ten == runner.select_normal_windows(windows, "10", 1)
    assert ten != runner.select_normal_windows(windows, "10", 2)
    assert 0 not in runner.select_normal_windows(windows, "all", 1)
    assert len(runner.select_normal_windows(windows, "500", 1)) == 100
    assert runner.select_normal_windows(windows, "off", 1) == set()


@pytest.mark.parametrize("parallel", [1, 2])
def test_main_scores_do_not_depend_on_the_sample(runner, tmp_path, parallel):
    off, off_model = run_building(runner, tmp_path, "off", parallel)
    some, some_model = run_building(runner, tmp_path, "5", parallel)
    every, _ = run_building(runner, tmp_path, "all", parallel)

    assert (off_model.calls, some_model.calls) == (1, 6)
    assert off.false_alarm_rate is None and off.estimated_f1 is None
    ignored = {"normal_", "false_alarm", "estimated_", "windows_", "skip_", "total_", "avg_time", "completed_at"}
    for name, value in off.to_dict().items():
        if not any(name.startswith(prefix) for prefix in ignored):
            assert getattr(some, name) == value, name

    # One true hit, one false alarm in the anomalous window, two in each of 10 normal windows.
    for log, tested in ((some, 5), (every, 10)):
        assert (log.normal_windows_total, log.normal_windows_tested, log.normal_windows_flagged) == (10, tested, tested)
        assert log.normal_false_positives == 2 * tested
        assert log.false_alarm_rate == 1.0
        assert log.estimated_precision == pytest.approx(1 / 22)
        assert log.estimated_f1 == pytest.approx(2 / 23)


def test_older_experiments_resume_as_off(runner, tmp_path):
    config = {key: "x" for key in runner.RESUME_KEYS}
    config.update(normal_windows="off", temporal_filter={"last_months": None, "last_percent": None})
    saved = {key: value for key, value in config.items() if key != "normal_windows"}
    folder = tmp_path / "old"
    folder.mkdir()
    (folder / "experiment_config.json").write_text(json.dumps(saved))
    assert runner.find_resumable_experiment(tmp_path, config) == folder
    assert runner.find_resumable_experiment(tmp_path, {**config, "normal_windows": "10%"}) is None

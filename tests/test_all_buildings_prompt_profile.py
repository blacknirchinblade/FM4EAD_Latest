"""Checks for the meter-index prompt profile in the all-buildings runner."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import csv
import importlib.util
import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from energy_anomaly_detection.models.llm_interface import LLMInterface
from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = PROJECT_ROOT / "experiments" / "zero_shot_llm" / "run_all_buildings.py"
SPARSE_ANSWER = json.dumps(
    {"anomaly_indices": [3], "explanations": [{"index": 3, "reason": "Isolated spike"}]}
)


@pytest.fixture(scope="module")
def runner():
    sys.path.insert(0, str(RUNNER_PATH.parent))
    spec = importlib.util.spec_from_file_location("run_all_buildings", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ScriptedModel(LLMInterface):
    """Real parser and retry code with canned model responses."""

    def __init__(self, *responses):
        super().__init__("scripted-model")
        self.responses = list(responses)
        self.prompts = []

    def generate_response(self, prompt, max_tokens=-1, temperature=0.0, **kwargs):
        self.prompts.append(prompt)
        content = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return {"success": True, "content": content}


@pytest.fixture
def building_data():
    labels = [0] * 48
    labels[3] = 1  # First window reaches the model; the second is skipped.
    return pd.DataFrame(
        {
            "building_id": 1,
            "timestamp": pd.date_range("2016-01-01", periods=48, freq="h"),
            "meter_reading": [90.0 if label else 10.0 for label in labels],
            "anomaly": labels,
        }
    )


@pytest.mark.parametrize("parallel_windows", [1, 2])
@pytest.mark.parametrize("explanation_needed", [True, False])
def test_profile_reaches_prompt_and_saved_outputs(
    runner, building_data, tmp_path, parallel_windows, explanation_needed
):
    model = ScriptedModel(SPARSE_ANSWER)
    log = runner.process_building(
        building_id=1,
        building_data=building_data,
        model=model,
        prompt_builder=PromptBuilder(),
        window_size=24,
        feature_categories=[],
        prompt_technique="base",
        base_experiment_dir=tmp_path,
        logger=logging.getLogger("test"),
        explanation_needed=explanation_needed,
        prompt_profile="meter_indices_v1",
        parallel_windows=parallel_windows,
    )

    assert len(model.prompts) == 1
    assert '"anomaly_indices"' in model.prompts[0]
    assert ('"explanations"' in model.prompts[0]) is explanation_needed
    assert log.prompt_profile == "meter_indices_v1"
    assert log.overall_f1 == 1.0

    config = json.loads(next(tmp_path.rglob("building_config.json")).read_text())
    assert config["prompt_profile"] == "meter_indices_v1"
    windows = [
        json.loads(line)
        for line in next(tmp_path.rglob("window_predictions.jsonl")).read_text().splitlines()
    ]
    assert len(windows) == 2
    for window in windows:
        assert window["prompt_profile"] == "meter_indices_v1"
        assert window["explanation_needed"] is explanation_needed

    with open(next(tmp_path.rglob("predictions_detailed.csv")), newline="") as handle:
        assert {row["prompt_profile"] for row in csv.DictReader(handle)} == {"meter_indices_v1"}
    metrics_path = runner.export_building_metrics_csv([log], tmp_path)
    with open(metrics_path, newline="") as handle:
        assert next(csv.DictReader(handle))["prompt_profile"] == "meter_indices_v1"


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--prompt-technique", "reasoning"], "requires --prompt-technique base"),
        (["--features", "all"], "set --features none"),
        (["--num-few-shot", "2"], "set --num-few-shot 0"),
    ],
)
def test_incompatible_options_are_rejected(extra, message, tmp_path):
    result = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--prompt-profile", "meter_indices_v1",
         "--output-dir", str(tmp_path / "out"), *extra],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 2
    assert message in result.stderr
    assert not (tmp_path / "out").exists()

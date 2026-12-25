"""Checks that prompts do not depend on the true labels."""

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
    spec = importlib.util.spec_from_file_location("run_all_buildings_leakage", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class RecordsPrompt(LLMInterface):
    def __init__(self):
        super().__init__("fake")
        self.prompts = []

    def generate_response(self, prompt, max_tokens=-1, temperature=0.0, **kwargs):
        self.prompts.append(prompt)
        return {"success": True, "content": str([0] * 24)}


@pytest.mark.parametrize("technique, variant, profile", [
    ("base", "universal", "standard"),
    ("base", "universal", "meter_indices_v1"),
    ("chain_of_thought", "universal", "standard"),
    ("reasoning", "universal", "standard"),
    ("reasoning", "compact", "standard"),
    ("reasoning", "structured", "standard"),
    ("multimodal", "universal", "standard"),
])
def test_prompt_is_the_same_for_different_labels(runner, tmp_path, technique, variant, profile):
    model = RecordsPrompt()
    for anomalies in (1, 9):
        building = pd.DataFrame({
            "building_id": 1,
            "timestamp": pd.date_range("2016-01-01", periods=24, freq="h"),
            "meter_reading": [10.0 + hour for hour in range(24)],
            "anomaly": [int(hour < anomalies) for hour in range(24)],
        })
        runner.process_building(
            building_id=1, building_data=building, model=model, prompt_builder=PromptBuilder(),
            window_size=24, feature_categories=[], prompt_technique=technique,
            base_experiment_dir=tmp_path / str(anomalies), logger=logging.getLogger("test"),
            reasoning_variant=variant, prompt_profile=profile, explanation_needed=False,
        )
    assert len(model.prompts) == 2
    assert model.prompts[0] == model.prompts[1]

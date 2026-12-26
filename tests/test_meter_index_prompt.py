"""Tests for the versioned sparse-index meter prompt."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import logging
from types import SimpleNamespace

import pytest

from energy_anomaly_detection.models.llm_interface import LLMInterface
from energy_anomaly_detection.prompts.prompt_builder import METER_PROFILES, PromptBuilder


def test_meter_prompt_uses_indexed_readings_and_optional_explanations():
    builder = PromptBuilder()
    with_explanations = builder.build_prompt(
        building_id=1,
        meter_readings=[10, 11.5, 8],
        selected_categories=[],
        window_size=3,
        prompt_technique="base",
        include_explanation=True,
        prompt_profile="meter_indices_v1",
    )
    without_explanations = builder.build_prompt(
        building_id=1,
        meter_readings=[10, 11.5, 8],
        selected_categories=[],
        window_size=3,
        prompt_technique="base",
        include_explanation=False,
        prompt_profile="meter_indices_v1",
    )

    assert "0:10, 1:11.5, 2:8" in with_explanations
    assert '"anomaly_indices"' in with_explanations
    assert '"explanations"' in with_explanations
    assert "Do not include explanations." in without_explanations
    assert '"explanations"' not in without_explanations


@pytest.mark.parametrize(
    ("indices", "expected"),
    [([1, 3], [0, 1, 0, 1]), ([], [0, 0, 0, 0]), ([2, 2], [0, 0, 1, 0])],
)
def test_sparse_indices_expand_to_binary_labels(indices, expected):
    parser = SimpleNamespace(logger=logging.getLogger(__name__))

    result = LLMInterface._extract_predictions_from_json(
        parser, {"anomaly_indices": indices}, building_id=1, expected_length=4
    )

    assert result == expected


def test_sparse_indices_outside_window_are_rejected():
    parser = SimpleNamespace(logger=logging.getLogger(__name__))

    result = LLMInterface._extract_predictions_from_json(
        parser, {"anomaly_indices": [4]}, building_id=1, expected_length=4
    )

    assert result is None


def test_retry_instructions_keep_sparse_output_format():
    parser = SimpleNamespace()
    prompt = '{"anomaly_indices": [3]}'

    retry_prompt = LLMInterface._apply_retry_strategy(parser, prompt, attempt=1)

    assert '"anomaly_indices"' in retry_prompt
    assert "full binary array" in retry_prompt
    assert "building_<ID>_status" not in retry_prompt


def test_retry_validation_accepts_sparse_output_with_explanations():
    parser = SimpleNamespace(
        logger=logging.getLogger(__name__),
        _remove_markdown_code_blocks=lambda text: text,
        _extract_and_clean_json=lambda text: json.loads(text),
    )
    response = (
        '{"anomaly_indices": [2], "explanations": '
        '[{"index": 2, "reason": "Unusual drop"}]}'
    )

    result = LLMInterface._extract_json_object(parser, response, expected_length=4)

    assert result == [0, 0, 1, 0]


@pytest.mark.parametrize(
    ("response", "expected_length", "valid"),
    [
        ('{"anomaly_indices": []}', 24, True),
        ('{"anomaly_indices": [23]}', 24, True),
        ('{"anomaly_indices": [24]}', 24, False),
        ('{"anomaly_indices": [1.5]}', 24, False),
    ],
)
def test_retry_validation_checks_sparse_index_bounds(response, expected_length, valid):
    parser = LLMInterface("fake")

    result = LLMInterface._contains_valid_predictions(parser, response, expected_length)

    assert result is valid


class RecordingModel(LLMInterface):
    """Record prompts so retry instructions can be inspected."""

    def __init__(self, model_name):
        super().__init__(model_name)
        self.prompts = []

    def generate_response(self, prompt, max_tokens=-1, temperature=0.0, **kwargs):
        self.prompts.append(prompt)
        return {"success": True, "content": '{"anomaly_indices": []}'}


def test_sparse_retry_feedback_does_not_request_a_binary_array():
    model = RecordingModel("scripted-model")
    prompt = PromptBuilder().build_prompt(
        building_id=1,
        meter_readings=[10.0] * 24,
        selected_categories=[],
        window_size=24,
        prompt_profile="meter_indices_v1",
    )
    failed = model.parse_response_robust('{"anomaly_indices": [24]}', 1, 24)
    assert not failed.success

    model.generate_response_with_error_feedback(
        prompt, expected_length=24, error_feedback=failed.error_feedback
    )

    correction = model.prompts[0].split("ERROR CORRECTION INSTRUCTIONS", 1)[1]
    assert "anomaly_indices" in correction
    assert "0 to 23" in correction
    assert "_status" not in correction
    assert "prediction values" not in correction


def test_standard_retry_feedback_is_unchanged():
    model = RecordingModel("scripted-model")
    model.generate_response_with_error_feedback(
        "Return building_1_status", expected_length=24, error_feedback="Need 24 values"
    )
    assert "Need 24 values" in model.prompts[0]


@pytest.mark.parametrize("hours", [6, 24])
@pytest.mark.parametrize("profile", [name for name in METER_PROFILES if name != "meter_indices_v1"])
def test_zero_shot_prompts_have_no_sample_answer(profile, hours):
    prompt = PromptBuilder().build_prompt(
        building_id=1, meter_readings=[10] * hours, selected_categories=[], window_size=hours,
        prompt_technique="base", include_explanation=True, prompt_profile=profile)
    assert "[" not in prompt and "Brief reason" not in prompt and "{" not in prompt
    assert f"{hours - 1}:10\n" in prompt and f"from 0 to {hours - 1}" in prompt
    assert '"anomaly_indices"' in prompt and '"explanations"' in prompt and "Do not write code" in prompt
    assert ("spike" in prompt) == profile.endswith("_types")

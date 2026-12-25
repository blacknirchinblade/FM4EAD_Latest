"""Checks for reading model answers that contain explanations."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json

import pytest

from energy_anomaly_detection.models.llm_interface import LLMInterface


@pytest.mark.parametrize("reason", [
    "It's below the building's usual level",
    "Sudden drop at hour 3: near zero",
    'Reading is marked "low", then recovers',
    "Falls from 90 to 1, 0, 1 [kWh]",
])
def test_explanation_punctuation_does_not_break_valid_json(reason):
    answer = json.dumps({"anomaly_indices": [3, 17], "explanations": [{"index": 3, "reason": reason}]}, indent=2)
    result = LLMInterface("fake").parse_response_robust(answer, building_id=1, expected_length=24)
    assert result.success
    assert [i for i, value in enumerate(result.predictions) if value] == [3, 17]
    assert result.explanations[0]["reason"] == reason


def test_loosely_formatted_json_is_still_repaired():
    result = LLMInterface("fake").parse_response_robust("{'anomaly_indices': [1, 2,],}", 1, 4)
    assert result.predictions == [0, 1, 1, 0]


@pytest.mark.parametrize("answer", [
    '{"anomaly_indices": [0, 1, 0, 1, 0, 1, 0, 1',
    '{"anomaly_indices": [0, 1, 0, 1, 0, 1, 0, 1], "explanations": [{"index": 0, "reason": "cut o',
])
def test_cut_off_index_list_is_not_read_as_labels(answer):
    result = LLMInterface("fake").parse_response_robust(answer, building_id=1, expected_length=8)
    assert not result.success

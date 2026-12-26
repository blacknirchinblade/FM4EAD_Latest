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


READINGS = "93.127, 94.228, 94.528, 94.427, 96.328, 94.928"


@pytest.mark.parametrize("answer, expected", [
    # granite4.2: the index list is complete, but an explanation misses its opening bracket
    ('{"anomaly_indices": [1, 4], "explanations": [{"index": 1, "reason": "Sharp drop"}, "index": 4, "reason": "Peak"}]}', [1, 4]),
    # llama3.1: the readings come first, then the answer
    (f'```python\nreadings = [{READINGS}]\n```\nThe result is:\n```json\n{{"anomaly_indices": [3]}}\n```', [3]),
    (f'```json\n{{"readings": [{READINGS}]}}\n```\nResult:\n```json\n{{"anomaly_indices": []}}\n```', []),
])
def test_an_answer_is_found_behind_other_text(answer, expected):
    model = LLMInterface("fake")
    assert model._contains_valid_predictions(answer, 6)
    result = model.parse_response_robust(answer, 1, 6)
    assert [i for i, value in enumerate(result.predictions) if value] == expected


@pytest.mark.parametrize("answer, problem", [
    (f'```json\n{{"readings": [{READINGS}]}}\n```', "requested format"),  # Readings are not labels
    (f'```python\nreadings = [{READINGS}]\nresult = {{"anomaly_indices": [], "explanations": []}}\n```', "program code"),
    ('{"anomaly_indices": [1, 2, 3], "explanations": [{"index": 1, "reason": "cut o', "broken JSON"),
    ('{"anomaly_indices": [3, 17]}', "index outside 0 to 5"),
    ("", "empty"),
])
def test_unusable_answers_are_rejected_with_a_reason(answer, problem):
    model = LLMInterface("fake")
    assert not model._contains_valid_predictions(answer, 6)
    assert not model.parse_response_robust(answer, 1, 6).success
    assert problem in model.describe_problem({"content": answer}, 6)

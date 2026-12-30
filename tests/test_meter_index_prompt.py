"""Tests for the versioned sparse-index meter prompt."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import logging
from types import SimpleNamespace

import pytest

from energy_anomaly_detection.models.llm_interface import LLMInterface
from energy_anomaly_detection.prompts.prompt_builder import METER_PROFILES, PromptBuilder, format_readings, short_number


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


V2_PROFILES = [name for name in METER_PROFILES if name != "meter_indices_v1"]


@pytest.mark.parametrize("hours", [6, 24])
@pytest.mark.parametrize("profile", V2_PROFILES)
def test_zero_shot_prompts_have_no_sample_answer(profile, hours):
    builder = PromptBuilder()
    rules = builder.build_system_prompt(profile, include_explanation=True)
    data = builder.build_prompt(
        building_id=1, meter_readings=[10] * hours, selected_categories=[], window_size=hours,
        prompt_technique="base", include_explanation=True, prompt_profile=profile)
    assert not set("[]{}") & set(rules + data) and "Brief reason" not in rules
    assert [line for line in rules.splitlines() if line.startswith("#")] == ["# Role", "# Task", "# Output"]
    assert '"anomaly_indices"' in rules and '"explanations"' in rules and "Do not write code" in rules
    assert ("spike" in rules) == ("_types" in profile)
    assert data.startswith("# Readings\n") and f"hour 0 to hour {hours - 1}." in data
    assert '"explanations"' not in builder.build_system_prompt(profile, include_explanation=False)


def test_first_prompt_version_has_no_system_prompt():
    assert PromptBuilder().build_system_prompt("meter_indices_v1", include_explanation=True) == ""


@pytest.mark.parametrize("style, expected", [
    ("line", "0:38.411, 1:1234.56, 2:0"),
    ("short", "0:38.41, 1:1235, 2:0"),
    ("scaled", "0:31, 1:1000, 2:0"),
    ("rows", "hour 0: 38.411\nhour 1: 1234.56\nhour 2: 0"),
    ("time", "hour | day | time | reading\n0 | 1 | 23:00 | 38.411\n1 | 2 | 00:00 | 1234.56\n2 | 2 | 01:00 | 0"),
    ("change", "hour | reading | change\n0 | 38.411 | -\n1 | 1234.56 | +1196.149\n2 | 0 | -1234.56"),
])
def test_formats_of_the_readings(style, expected):
    assert format_readings([38.411, 1234.56, 0.0], style, start_hour=23) == expected


@pytest.mark.parametrize("value, text", [(79769.0, "79769"), (100, "100"), (0.012345, "0.01235"), (0, "0"), (9.99996, "10")])
def test_short_numbers_keep_four_digits(value, text):
    assert short_number(value) == text


def test_scaled_readings_of_a_window_without_any_use():
    assert format_readings([0, 0], "scaled") == "0:0, 1:0"


def test_rules_in_the_system_prompt_are_kept_when_asked_again(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    sent = []

    class Model(LLMInterface):
        def generate_response(self, prompt, max_tokens=-1, temperature=0.0, **options):
            sent.append((prompt, options["system"]))
            return {"success": True, "content": "no"}

    model, rules = Model("fake"), 'Answer with "anomaly_indices"'
    model.generate_response_with_retry("data", 6, max_retries=2, system=rules)
    model.generate_response_with_error_feedback("data", 6, error_feedback="wrong", system=rules)
    assert [system for _, system in sent] == [rules] * 3
    assert "anomaly_indices" in sent[1][0] and "building_" not in sent[1][0]
    assert "0 to 5" in sent[2][0]


@pytest.mark.parametrize("written, expected", [
    ('{"3": "Spike", "5": "Drop"}', [{"index": 3, "reason": "Spike"}, {"index": 5, "reason": "Drop"}]),
    ('{3: "Spike"}', [{"index": 3, "reason": "Spike"}]),
    ('{"index": 3, "reason": "Spike"}', [{"index": 3, "reason": "Spike"}]),
    ('"Spike at hour 3"', ["Spike at hour 3"]),
    ('null', None),
    ('7', None),
])
def test_explanations_in_another_shape_do_not_lose_the_answer(written, expected):
    class Model(LLMInterface):
        def generate_response(self, prompt, **options):
            raise NotImplementedError

    model, answer = Model("fake"), f'```json\n{{"anomaly_indices": [3, 5], "explanations": {written}}}\n```'
    assert model._contains_valid_predictions(answer, 6)
    result = model.parse_response_robust(answer, 1, 6)
    assert result.success and result.predictions == [0, 0, 0, 1, 0, 1] and result.explanations == expected


class Reader(LLMInterface):
    """Gives prepared answers, one for each question."""

    def __init__(self, *replies):
        super().__init__("fake")
        self.replies, self.asked = list(replies), []

    def generate_response(self, prompt, max_tokens=-1, temperature=0.0, **options):
        self.asked.append((prompt, temperature))
        return dict(self.replies.pop(0))


CUT_OFF = '{"anomaly_indices": [1, 4], "explanations": [{"index": 1, "reason": "Spike"}, {"index": 4, "reason": "then 56 at 15:00, then 58'


@pytest.mark.parametrize("answer, hours, reasons", [
    ('[{"index": 1, "reason": "Spike"}, {"index": 4, "reason": "Drop"}]', [0, 1, 0, 0, 1, 0], ["Spike", "Drop"]),
    ('```json\n[{"index": 4, "reason": "Drop"}]\n```', [0, 0, 0, 0, 1, 0], ["Drop"]),
    (CUT_OFF, [0, 1, 0, 0, 1, 0], ["Spike"]),
])
def test_an_answer_with_all_hours_is_read(answer, hours, reasons):
    model = Reader()
    assert model._contains_valid_predictions(answer, 6)
    result = model.parse_response_robust(answer, 1, 6)
    assert result.predictions == hours and [item["reason"] for item in result.explanations] == reasons


@pytest.mark.parametrize("answer", [
    '[{"index": 9, "reason": "Outside of the window"}]',
    '[{"index": 1, "reason": "Spike"}, {"hour": 4}]',
    '[{"index": 1, "reading": 5.0}, {"index": 2, "reading": 6.0}]',  # The readings, not an answer
    '{"anomaly_indices": [1, 4',
    'I start with {"anomaly_indices": [1], "explanations": [{"index": 1, "reason": "but wait',
])
def test_an_unclear_answer_is_still_refused(answer):
    assert not Reader()._contains_valid_predictions(answer, 6)


def test_endless_explanations_after_all_hours_do_not_lose_the_window(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    rules = 'Answer with "anomaly_indices"'
    model = Reader({"success": False, "endless": True, "content": CUT_OFF})
    response = model.generate_response_with_retry("data", 6, max_retries=3, system=rules)
    assert response["success"] and len(model.asked) == 1
    assert model.parse_response_robust(response["content"], 1, 6).predictions == [0, 1, 0, 0, 1, 0]
    model = Reader(*[{"success": False, "endless": True, "content": ""}] * 3)
    assert not model.generate_response_with_retry("data", 6, max_retries=3, system=rules)["success"]


@pytest.mark.parametrize("thinking, temperatures, same_prompt", [("on", [0.2, 0.6, 0.7], True), ("off", [0.2, 0.17, 0.14], False)])
def test_endless_thinking_is_asked_again_with_a_higher_temperature(monkeypatch, thinking, temperatures, same_prompt):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    endless = {"success": False, "endless": True, "content": ""}
    model = Reader(endless, endless, {"success": True, "content": '{"anomaly_indices": [2]}'})
    model.thinking = thinking
    response = model.generate_response_with_retry("data", 6, max_retries=3, system='Answer with "anomaly_indices"')
    assert response["success"] and [round(temperature, 2) for _, temperature in model.asked] == temperatures
    assert ({prompt for prompt, _ in model.asked} == {"data"}) == same_prompt
    assert response["temperature"] == pytest.approx(temperatures[-1])


def test_a_thinking_answer_in_a_wrong_format_still_gets_the_reminder(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    model = Reader({"success": True, "content": "no"}, {"success": True, "content": '{"anomaly_indices": []}'})
    model.thinking = "on"
    assert model.generate_response_with_retry("data", 6, max_retries=3, system='Answer with "anomaly_indices"')["success"]
    assert "FORMAT REMINDER" in model.asked[1][0] and model.asked[1][1] == pytest.approx(0.17)


def test_the_wording_for_one_or_several_changes_only_the_words_for_the_hours():
    builder, readings = PromptBuilder(), [10.0, 90.0, 11.0]

    def whole(name):
        return builder.build_system_prompt(name, True) + builder._build_meter_indices_v2_prompt(readings, name, 0)

    default, either = whole("meter_indices_v2_types_time"), whole("meter_indices_v2_types_time_one_or_several")
    assert "find the anomaly or anomalies" in either and "anomaly or anomalies" not in default
    assert either.replace("find the anomaly or anomalies: ", "").replace("hour or hours", "hours") == default

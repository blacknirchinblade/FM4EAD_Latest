"""Checks for the Ollama thinking on/off comparison."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import importlib.util
import subprocess
import sys
from json import dumps
from pathlib import Path
from types import SimpleNamespace

import pytest

from energy_anomaly_detection.models import ollama_models
from energy_anomaly_detection.schemas.response_schemas import anomaly_indices_schema


RUNNER_PATH = Path(__file__).resolve().parents[1] / "experiments" / "zero_shot_llm" / "run_all_buildings.py"


@pytest.fixture
def fake_ollama(monkeypatch):
    """Serve canned Ollama replies and record request bodies."""
    state = SimpleNamespace(capabilities=[], reply={}, requests=[], context=8192, fits=8192, loaded=0)

    def post(url, json, timeout, stream=False):
        if "prompt" not in json and not url.endswith("/show"):
            state.loaded = json["options"]["num_ctx"]
            return SimpleNamespace(ok=True)
        if not url.endswith("/show") or state.capabilities:
            state.requests.append((url, json))
        body = ({"capabilities": state.capabilities, "model_info": {"llama.context_length": state.context}}
                if url.endswith("/show") else state.reply)
        lines = state.reply if isinstance(state.reply, list) else [{**state.reply, "done": True}]
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body, close=lambda: None,
                               iter_lines=lambda: (dumps(line) for line in lines))

    def get(url, timeout):
        model = {"name": "gemma4:e2b", "context_length": state.loaded, "size": 10, "size_vram": 10 if state.loaded <= state.fits else 7}
        return SimpleNamespace(json=lambda: {"models": [model]})

    monkeypatch.setattr(ollama_models.requests, "post", post)
    monkeypatch.setattr(ollama_models.requests, "get", get)
    return state


@pytest.mark.parametrize(
    "capabilities, reply, expected",
    [
        (["completion"], {}, ["off"]),
        (["completion", "thinking"], {"response": "OK"}, ["off", "on"]),
        (["completion", "thinking"], {"response": "OK", "thinking": "The user says"}, ["on"]),
        (["completion", "thinking"], {"response": "<think>\nOkay"}, ["on"]),
    ],
)
def test_supported_modes_are_verified(fake_ollama, capabilities, reply, expected):
    fake_ollama.capabilities = capabilities
    fake_ollama.reply = reply
    assert ollama_models.get_thinking_modes("any-model") == expected


@pytest.mark.parametrize("mode, sent", [("default", None), ("on", True), ("off", False)])
def test_request_carries_thinking_mode(fake_ollama, mode, sent):
    fake_ollama.reply = {"response": "{}", "thinking": "Reading 3 is high"}
    model = ollama_models.OllamaModel("gemma4:e2b", thinking=mode)
    result = model.generate_response("prompt")
    assert fake_ollama.requests[0][1].get("think") is sent
    assert result["thinking"] == "Reading 3 is high"


def test_request_carries_the_seed(fake_ollama):
    fake_ollama.reply = {"response": "{}"}
    for seed in (42, None):
        ollama_models.OllamaModel("gemma4:e2b", seed=seed).generate_response("prompt")
    assert [body["options"].get("seed") for _, body in fake_ollama.requests] == [42, None]


def test_thinking_on_gets_the_reasoning_token_budget(fake_ollama):
    fake_ollama.context = fake_ollama.fits = 131072
    on = ollama_models.OllamaModel("gemma4:e2b", thinking="on")
    off = ollama_models.OllamaModel("gemma4:e2b", thinking="off")
    assert on.calculate_dynamic_max_tokens(24) > off.calculate_dynamic_max_tokens(24)


def test_an_endless_answer_is_cut_off_and_asked_again(fake_ollama, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    monkeypatch.setattr(ollama_models, "capabilities", lambda model, url: [])
    answer = '{"anomaly_indices": [3]}'
    replies = [{"response": answer + " and again" * 50, "done_reason": "length"}, {"response": answer, "done_reason": "stop"}]
    monkeypatch.setattr(ollama_models.requests, "post", lambda url, json, timeout: fake_ollama.requests.append((url, json)) or SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: replies.pop(0)))
    result = ollama_models.OllamaModel("llama3.1:8b", thinking="off").generate_response_with_retry("p", 6, max_retries=3)
    assert result["success"] and result["retry_count"] == 1 and result["content"] == answer
    limits = [body["options"]["num_predict"] for _, body in fake_ollama.requests]
    assert limits == [4096 + 40 * 6] * 2


def test_a_model_that_never_ends_becomes_a_failed_answer(fake_ollama, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    fake_ollama.reply = {"response": '{"anomaly_indices": [3]}', "done_reason": "length"}
    result = ollama_models.OllamaModel("llama3.1:8b", thinking="off").generate_response_with_retry("p", 6, max_retries=3)
    assert not result["success"] and len(fake_ollama.requests) == 3


@pytest.mark.parametrize("largest, fits, chosen", [
    (262144, 262144, 262144), (262144, 70000, 65536), (262144, 0, 32768), (40960, 0, 32768), (8192, 0, 8192)])
def test_thinking_uses_the_longest_context_that_fits_the_gpu(fake_ollama, largest, fits, chosen):
    fake_ollama.context, fake_ollama.fits, fake_ollama.reply = largest, fits, {"response": "{}"}
    model = ollama_models.OllamaModel("gemma4:e2b", thinking="on")
    model.generate_response("prompt", max_tokens=model.calculate_dynamic_max_tokens(24))
    options = fake_ollama.requests[-1][1]["options"]
    assert options["num_ctx"] == chosen and chosen // 2 <= options["num_predict"] < chosen


def test_reasoning_models_keep_a_normal_context_with_thinking_off(fake_ollama):
    fake_ollama.context, fake_ollama.reply = 262144, {"response": "{}"}
    model = ollama_models.OllamaModel("qwen3:8b", thinking="off")
    model.generate_response("prompt", max_tokens=model.calculate_dynamic_max_tokens(24))
    body = fake_ollama.requests[-1][1]
    assert "num_ctx" not in body["options"] and body["options"]["num_predict"] == 32768 and body["stream"]


def test_a_long_normal_answer_that_repeats_itself_is_stopped(fake_ollama):
    fake_ollama.capabilities = ["thinking"]
    fake_ollama.reply = [{"response": "Hour 3 is high. "}] * 5000 + [{"response": "", "done": True, "done_reason": "stop"}]
    model = ollama_models.OllamaModel("new-model:9b", thinking="off")
    result = model.generate_response("prompt", max_tokens=model.calculate_dynamic_max_tokens(24))
    assert result["endless"] and not result["success"] and result["completion_tokens"] < 5000


def test_thinking_that_repeats_itself_is_stopped(fake_ollama):
    model = ollama_models.OllamaModel("gemma4:e2b", thinking="on")
    useful = [{"thinking": f"Hour {number} looks normal. "} for number in range(5000)]
    end = {"response": "{}", "done": True, "done_reason": "stop", "eval_count": 5001}
    fake_ollama.reply = [*useful, end]
    assert model.generate_response("prompt")["success"]
    fake_ollama.reply = [*useful, *[{"thinking": "But wait, let me check hour 3 again. "}] * 5000, end]
    stopped = model.generate_response("prompt")
    assert stopped["endless"] and not stopped["success"] and stopped["completion_tokens"] < 7000
    fake_ollama.reply = useful  # The connection ended before the answer did
    assert "too early" in model.generate_response("prompt")["error_message"]


def test_answer_schema_reaches_ollama_also_when_asked_again(fake_ollama, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    schema = anomaly_indices_schema(6, explanations=True)
    fake_ollama.reply = {"response": "no"}
    model = ollama_models.OllamaModel("llama3.1:8b", thinking="off")
    model.generate_response_with_retry("p", 6, max_retries=2, answer_schema=schema)
    model.generate_response_with_error_feedback("p", 6, answer_schema=schema)
    model.generate_response("p")
    assert [body.get("format") for _, body in fake_ollama.requests] == [schema] * 3 + [None]
    assert schema["properties"]["anomaly_indices"]["items"]["maximum"] == 5
    assert "explanations" not in anomaly_indices_schema(6, explanations=False)["properties"]


def test_answers_with_thinking_are_not_forced_into_a_format(fake_ollama):
    fake_ollama.capabilities = ["thinking"]
    fake_ollama.reply = [{"thinking": "Hour 3 is high."}, {"response": "{}", "done": True, "done_reason": "stop"}]
    model = ollama_models.OllamaModel("qwen3.8", thinking="on")
    model.generate_response("p", answer_schema=anomaly_indices_schema(6, explanations=True))
    assert fake_ollama.requests[-1][1]["think"] is True and "format" not in fake_ollama.requests[-1][1]


@pytest.mark.parametrize("thinking, hours, limit", [("off", 6, 4336), ("off", 168, 10816)])
def test_every_answer_has_a_limit(fake_ollama, thinking, hours, limit):
    assert ollama_models.OllamaModel("gemma4:e2b", thinking=thinking).calculate_dynamic_max_tokens(hours) == limit


@pytest.fixture(scope="module")
def runner():
    sys.path.insert(0, str(RUNNER_PATH.parent))
    spec = importlib.util.spec_from_file_location("run_all_buildings_thinking", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_both_runs_every_mode_and_reports_failure(runner, monkeypatch):
    commands = []

    def run(command):
        commands.append(command)
        return 1 if command[-1] == "off" else 0

    monkeypatch.setattr(runner, "ensure_ollama_ready", lambda model: True)
    monkeypatch.setattr(runner, "get_thinking_modes", lambda model: ["off", "on"])
    monkeypatch.setattr(runner.cpu_guard, "run_watched", run)

    assert runner.run_thinking_modes("m", ["--thinking", "both", "--window-size", "48"]) == 1
    assert [command[-2:] for command in commands] == [["--thinking", "off"], ["--thinking", "on"]]
    assert all("48" in command for command in commands)


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--thinking", "both", "--clean"], "cannot be combined with --clean"),
        (["--thinking", "on", "--provider", "deepseek"], "only with --provider ollama"),
    ],
)
def test_unsafe_combinations_are_rejected(arguments, message, tmp_path):
    result = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--output-dir", str(tmp_path / "out"), *arguments],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 2
    assert message in result.stderr


@pytest.mark.parametrize("requested, supported, used", [
    ("default", [], "default"),
    ("on", ["off", "on"], "on"),
    ("on", ["off"], "off"),
    ("off", ["on"], "on"),
])
def test_missing_mode_falls_back_to_the_supported_one(runner, monkeypatch, requested, supported, used):
    monkeypatch.setattr(runner, "get_thinking_modes", lambda model: supported)
    assert runner.resolve_thinking_mode("m", requested) == used

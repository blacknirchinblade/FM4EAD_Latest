"""Checks for the Ollama thinking on/off comparison."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from energy_anomaly_detection.models import ollama_models


RUNNER_PATH = Path(__file__).resolve().parents[1] / "experiments" / "zero_shot_llm" / "run_all_buildings.py"


@pytest.fixture
def fake_ollama(monkeypatch):
    """Serve canned Ollama replies and record request bodies."""
    state = SimpleNamespace(capabilities=[], reply={}, requests=[])

    def post(url, json, timeout):
        state.requests.append((url, json))
        body = {"capabilities": state.capabilities} if url.endswith("/show") else state.reply
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    monkeypatch.setattr(ollama_models.requests, "post", post)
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


def test_thinking_on_gets_the_reasoning_token_budget():
    on = ollama_models.OllamaModel("gemma4:e2b", thinking="on")
    off = ollama_models.OllamaModel("gemma4:e2b", thinking="off")
    assert on.calculate_dynamic_max_tokens(24) > off.calculate_dynamic_max_tokens(24)


def test_an_endless_answer_is_cut_off_and_asked_again(fake_ollama, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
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


@pytest.mark.parametrize("thinking, hours, limit", [("off", 6, 4336), ("off", 168, 10816), ("on", 6, 32768), ("default", 6, 32768)])
def test_every_answer_has_a_limit(thinking, hours, limit):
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

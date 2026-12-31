"""Checks for looking up and correcting model names."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

from types import SimpleNamespace

import pytest

from energy_anomaly_detection import menu
from energy_anomaly_detection.models import model_names
from test_menu import CTRL_C, CTRL_U, DOWN, ENTER, SPACE, keys, project  # noqa: F401

VERSIONS = {"llama3.1": ["latest", "8b", "70b", "8b-instruct-q4_0"], "llama3.2": ["latest", "1b", "3b"], "gemma4": ["latest", "e2b", "12b"],
            "qwen3.8": ["latest", "32b"]}
EXISTS = model_names.exists  # The project fixture replaces it


@pytest.fixture
def website(monkeypatch):
    """Ollama's library with four models."""
    def get(address, timeout):
        if address.startswith(model_names.REGISTRY):
            base, _, version = address.removeprefix(f"{model_names.REGISTRY}/library/").partition("/manifests/")
            return SimpleNamespace(status_code=200 if version in VERSIONS.get(base, []) else 404)
        if address == model_names.LIBRARY:
            text = " ".join(f'<a href="/library/{base}">' for base in VERSIONS)
        else:
            base = address.split("/")[-2]
            text = " ".join(f'<a href="/library/{base}:{version}">' for version in VERSIONS[base])
        return SimpleNamespace(status_code=200, text=text, raise_for_status=lambda: None)

    for function in (model_names._manifest, model_names._page):
        function.cache_clear()
    monkeypatch.setattr(model_names.requests, "get", get)
    yield monkeypatch
    for function in (model_names._manifest, model_names._page):
        function.cache_clear()


@pytest.mark.parametrize("typed, first", [
    ("lama3.1:8b", "llama3.1:8b"), ("llama3.1:9b", "llama3.1:8b"), ("llama3.1-8b:latest", "llama3.1:8b"), ("Gemma4:12B", "gemma4:12b"),
    ("gema4:12b", "gemma4:12b"), ("qwen3.8:30b", "qwen3.8:32b"),
])
def test_a_typing_mistake_gets_the_right_suggestion(website, typed, first):
    assert EXISTS(typed) is False
    names = model_names.suggest(typed)
    assert names[0] == first and len(names) <= 5 and all(EXISTS(name) for name in names)


def test_right_and_unknown_names(website):
    assert EXISTS("llama3.1:8b") and EXISTS("llama3.1:latest")
    assert EXISTS("hf.co/someone/model:latest") is None
    assert model_names.suggest("zzzzzz:1b") == []


def test_without_internet_nothing_is_blocked(website, monkeypatch):
    def offline(address, timeout):
        raise model_names.requests.ConnectionError

    monkeypatch.setattr(model_names.requests, "get", offline)
    assert EXISTS("lama3.1:8b") is None
    assert model_names.suggest("gemma4:e2", ["gemma4:e2b"]) == ["gemma4:e2b"]


@pytest.fixture
def lookup(website, project, monkeypatch):  # noqa: F811
    monkeypatch.setattr(model_names, "exists", EXISTS)


def test_only_the_wrong_model_is_asked_again(lookup, keys):  # noqa: F811
    keys(ENTER)  # The first suggestion
    assert menu.correct_names(["gemma4:e2b", "lama3.1:8b", "qwen3.8:latest"]) == ["gemma4:e2b", "llama3.1:8b", "qwen3.8:latest"]


def test_a_wrong_model_can_be_typed_again_left_out_or_cancelled(lookup, keys):  # noqa: F811
    keys(ENTER + CTRL_U + "zzz:1b" + ENTER + ENTER + CTRL_U + "llama3.2:3b" + ENTER)  # Wrong twice
    assert menu.correct_names(["zzzzzz:1b"]) == ["llama3.2:3b"]
    keys(DOWN + ENTER)
    assert menu.correct_names(["zzzzzz:1b", "gemma4:12b"]) == ["gemma4:12b"]
    keys(CTRL_C)
    assert menu.correct_names(["zzzzzz:1b"]) is None


def test_typed_and_saved_names_are_looked_up(lookup, keys):  # noqa: F811
    keys(SPACE + ENTER + "lama3.1:8b" + ENTER + ENTER)
    assert menu.choose_models(["gemma4:e2b"]) == ["gemma4:e2b", "llama3.1:8b"]
    menu.save_settings(menu.Settings(models=["gemma4:13b"]))
    keys(ENTER + CTRL_C + CTRL_C)  # Start asks about the wrong name first
    assert menu.run_experiment() == 0

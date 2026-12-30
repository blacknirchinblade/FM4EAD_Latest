"""Checks for updating Ollama when a model needs a newer version."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
from types import SimpleNamespace

import pytest

from energy_anomaly_detection.models import ollama_version

API = "http://localhost:1/api"


@pytest.fixture
def ollama(monkeypatch):
    """A stand-in server: its version, what the model needs, and what a download answers."""
    state = SimpleNamespace(version="0.32.15", needs=None, installed=True, pull=[], updates=[], after="0.40.26", code=0)

    class Reply(SimpleNamespace):
        def json(self):
            return self.body

        def iter_lines(self):
            return iter(json.dumps(line).encode() for line in state.pull)

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

    def post(url, **options):
        if url.endswith("/show"):
            return Reply(ok=state.installed, body={"requires": state.needs} if state.needs else {})
        return Reply(ok=True)

    def update(command):
        state.updates.append(command[-1])
        if not state.code:
            state.version = state.after
        return SimpleNamespace(returncode=state.code)

    monkeypatch.setattr(ollama_version.requests, "post", post)
    monkeypatch.setattr(ollama_version.requests, "get", lambda url, timeout: Reply(body={"version": state.version}))
    monkeypatch.setattr(ollama_version.subprocess, "run", update)
    monkeypatch.setattr(ollama_version.time, "sleep", lambda seconds: None)
    return state


@pytest.mark.parametrize("needs", [None, "0.32.12", "0.32.15", "0.9.0"])
def test_a_supported_model_changes_nothing(ollama, needs):
    ollama.needs = needs
    assert ollama_version.update_if_too_old("m", API) and not ollama.updates


@pytest.mark.parametrize("needs", ["0.32.16", "0.40.0", "1.0.0"])
def test_an_unsupported_model_updates_ollama(ollama, needs):
    ollama.needs, ollama.after = needs, "1.0.0"
    assert ollama_version.update_if_too_old("m", API)
    assert ollama.updates == ["--update-ollama"]


def test_a_refused_download_updates_ollama(ollama, monkeypatch):
    ollama.installed = False
    ollama.pull = [{"status": "pulling manifest"},
                   {"error": "pull model manifest: 412: The model you are attempting to pull requires a newer version of Ollama."}]
    assert ollama_version.is_too_old("m", API)


@pytest.mark.parametrize("pull", [
    [{"status": "pulling manifest"}, {"error": "pull model manifest: file does not exist"}],
    [{"status": "pulling manifest"}, {"status": "pulling abc", "digest": "abc"}, {"error": "requires a newer version of Ollama"}],
])
def test_other_downloads_do_not_update_ollama(ollama, pull):
    ollama.installed, ollama.pull = False, pull
    assert ollama_version.update_if_too_old("m", API) and not ollama.updates


def test_a_failed_update_is_reported(ollama):
    ollama.needs, ollama.code = "0.40.0", 1
    assert not ollama_version.update_if_too_old("m", API)


def test_an_old_server_that_keeps_running_is_reported(ollama, capsys):
    ollama.needs, ollama.after = "0.40.0", "0.32.15"
    assert not ollama_version.update_if_too_old("m", API)
    assert "still the old one" in capsys.readouterr().out


def test_nothing_happens_when_ollama_does_not_answer(ollama, monkeypatch):
    def refuse(*arguments, **options):
        raise ollama_version.requests.ConnectionError

    monkeypatch.setattr(ollama_version.requests, "post", refuse)
    assert ollama_version.update_if_too_old("m", API) and not ollama.updates


@pytest.mark.parametrize("installed, latest, expected", [
    ("ollama version is 0.32.15", "v0.41.0", ("0.32.15", "0.41.0")), ("ollama version is 0.41.0", "v0.41.0", None),
    ("ollama version is 0.9.6", "v0.10.0", ("0.9.6", "0.10.0")), ("nothing", "v0.41.0", None), ("ollama version is 0.32.15", None, None)])
def test_a_newer_version_is_found(monkeypatch, installed, latest, expected):
    monkeypatch.setattr(ollama_version.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=installed))
    monkeypatch.setattr(ollama_version.requests, "get", lambda *a, **k: SimpleNamespace(json=lambda: {"tag_name": latest} if latest else {}))
    assert ollama_version.newer_version() == expected

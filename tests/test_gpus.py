"""Checks for running models on several GPUs at the same time."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from energy_anomaly_detection import computer_check, gpus, menu
from energy_anomaly_detection.gpus import Gpu, Queue
from test_menu import DOWN, ENTER, SPACE, keys, project  # noqa: F401

CARDS = [Gpu(number, f"GPU-{number}", "RTX 5090", 31.8, 31.0) for number in range(2)]


def names(jobs):
    return [(job.model, job.windows) for job in jobs]


def test_each_model_is_one_job_and_large_models_wait():
    settings = menu.Settings(models=["a:1", "b:1", "huge:1"], windows=[24, 48])
    jobs, large = gpus.plan_jobs(settings, CARDS, {"a:1": 8.0, "huge:1": 40.0})
    assert names(jobs) == [("a:1", [24, 48]), ("b:1", [24, 48])]
    assert names(large) == [("huge:1", [24, 48])]


def test_one_model_shares_its_window_sizes():
    jobs, _ = gpus.plan_jobs(menu.Settings(models=["a:1"], windows=[24, 48, 72]), CARDS, {})
    assert names(jobs) == [("a:1", [24]), ("a:1", [48]), ("a:1", [72])]


def test_a_server_sees_only_its_own_gpu(tmp_path):
    first, second = (gpus.GpuServer(card, tmp_path) for card in CARDS)
    assert first.environment["CUDA_VISIBLE_DEVICES"] == "GPU-0" and second.environment["CUDA_VISIBLE_DEVICES"] == "GPU-1"
    assert first.environment["GGML_VK_VISIBLE_DEVICES"] == "-1"
    assert first.environment["OLLAMA_NOPRUNE"] == "1" and first.port != second.port
    assert first.environment["OLLAMA_HOST"].startswith("127.0.0.1:")


@pytest.fixture
def queue(project, monkeypatch):  # noqa: F811
    """Run small shell commands instead of experiments; every start is recorded."""
    root, _ = project

    def build(settings):
        model, sizes = settings.models[0], "-".join(map(str, settings.windows))
        script = f'echo "$RUN_GPU {model} {sizes} $CUDA_VISIBLE_DEVICES" >> starts; case {model} in slow*) sleep 1.5;; bad*) exit 1;; stop*) exit 130;; esac'
        return [({}, ["bash", "-c", script])]

    monkeypatch.setattr(menu, "build_runs", build)
    running = SimpleNamespace(poll=lambda: None)

    def make(models, windows=(24,)):
        settings = menu.Settings(models=models, windows=list(windows), output_root="results/x")
        servers = [gpus.GpuServer(card, root) for card in CARDS]
        for server in servers:
            server.process = running
            server.stop = lambda number=server.gpu.index: make.released.append(number)
        return Queue(settings, servers, gpus.plan_jobs(settings, CARDS, {})[0])

    make.released = []
    make.starts = lambda: [line.split() for line in (root / "starts").read_text().splitlines()]
    return make


def test_the_gpu_that_finishes_takes_the_next_model(queue):
    work = queue(["slow:1", "b:1", "c:1", "d:1"])
    assert work.run() == 0
    starts = queue.starts()
    assert sorted(model for _, model, *_ in starts) == ["b:1", "c:1", "d:1", "slow:1"]  # Each exactly once
    slow = next(gpu for gpu, model, *_ in starts if model == "slow:1")
    assert [model for gpu, model, *_ in starts if gpu != slow] == ["b:1", "c:1", "d:1"]
    assert all(card == f"GPU-{gpu}" for gpu, _, _, card in starts)
    assert set(queue.released) == {0, 1}  # An idle GPU is free for other programs


def test_a_failed_model_does_not_stop_the_others(queue):
    work = queue(["bad:1", "b:1", "c:1"])
    assert work.run() == 1
    assert [job.model for job in work.failed] == ["bad:1"] and len(work.finished) == 2


def test_stopping_one_run_stops_all(queue):
    work = queue(["stop:1", "slow:1", "never:1"])
    started = time.monotonic()
    assert work.run() == 130 and time.monotonic() - started < 25
    assert "never:1" not in [model for _, model, *_ in queue.starts()]


def test_the_screen_shows_every_gpu(queue):
    from test_dashboard import render

    work = queue(["slow:1", "slow:2", "c:1"])
    work.step()
    folder = work.root / "ws24" / "run"
    folder.mkdir(parents=True)
    (folder / ".live.json").write_text(json.dumps({"gpu": "1", "started": time.time() + 1, "model": "slow:2", "window_size": 24,
                                                   "total": 5, "done": 3}))
    work.step()
    shown = render(work.draw(), 100, 40)
    assert "GPU 0: slow:1" in shown and "GPU 1: slow:2" in shown and "3/5 done" in shown and "c:1, 24h" in shown
    while work.step():
        time.sleep(0.1)


@pytest.mark.parametrize("pressed, expected", [
    (ENTER, [0, 1]), (DOWN + ENTER + DOWN + SPACE + ENTER, [1]), (DOWN * 2 + ENTER, []),
])
def test_the_user_chooses_the_gpus(keys, monkeypatch, pressed, expected):  # noqa: F811
    monkeypatch.setattr(gpus, "list_gpus", lambda: CARDS)
    keys(pressed)
    assert gpus.choose_gpus(None) == expected


def test_the_question_comes_once_before_the_first_start(project, keys, monkeypatch):  # noqa: F811
    _, calls = project
    used = []
    monkeypatch.setattr(gpus, "list_gpus", lambda: CARDS)
    monkeypatch.setattr(gpus, "run_on_gpus", lambda settings, cards: used.append(len(cards)) or (0, [], ["huge:1"], []))
    keys(ENTER + ENTER + ENTER)  # Start, every GPU, confirm
    assert menu.run_experiment() == 0
    assert used == [2] and [command[1] for command, _ in calls] == ["huge:1"]  # Left for all GPUs together
    keys(ENTER + ENTER)
    assert menu.run_experiment() == 0 and used == [2, 2]


def test_the_folder_that_has_the_models_is_used(tmp_path, monkeypatch):
    monkeypatch.setattr(gpus.Path, "home", lambda: tmp_path / "home")
    (tmp_path / "home/.ollama/models").mkdir(parents=True)
    (tmp_path / "other/manifests/registry.ollama.ai/library/mine").mkdir(parents=True)
    (tmp_path / "other/manifests/registry.ollama.ai/library/mine/7b").touch()
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "other"))
    assert gpus._model_folder(["mine:7b"]) == Path(tmp_path / "other")


@pytest.fixture
def service(tmp_path, monkeypatch):
    """The folders of the Ollama service with the model mine:7b, on a computer where the user has no models."""
    models = tmp_path / "ollama/.ollama/models"
    manifest = models / "manifests/registry.ollama.ai/library/mine/7b"
    manifest.parent.mkdir(parents=True)
    manifest.touch()
    (models / "blobs").mkdir()
    monkeypatch.setattr(gpus, "SERVICE_MODELS", models)
    monkeypatch.setattr(gpus.Path, "home", lambda: tmp_path / "home")
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)
    yield models
    for folder in (tmp_path / "ollama", models.parent, models):
        folder.chmod(0o755)


@pytest.mark.parametrize("locked", ["../..", "."])
def test_a_locked_model_folder_is_found(service, tmp_path, locked):
    assert gpus._model_folder(["mine:7b"]) == service and gpus.locked_folder(["mine:7b"]) is None
    (service / locked).resolve().chmod(0)
    if os.access(service, os.R_OK):
        pytest.skip("The administrator can read everything")
    assert gpus.locked_folder(["mine:7b"]) == service == gpus.locked_folder([])
    own = tmp_path / "home/.ollama/models"
    assert gpus._model_folder(["mine:7b"]) == own  # No crash
    (own / "manifests/registry.ollama.ai/library/mine").mkdir(parents=True)
    (own / "manifests/registry.ollama.ai/library/mine/7b").touch()
    assert gpus.locked_folder(["mine:7b"]) is None and gpus.locked_folder(["mine:7b", "other:1"]) == service


def test_the_commands_open_the_folder_for_others(service):
    for folder in (service.parent.parent, service.parent, service, service / "blobs"):
        folder.chmod(0o750)
    for command in gpus.unlock_commands():
        subprocess.run(command.split()[1:], check=True)  # Without sudo, because these folders are ours
    modes = [folder.stat().st_mode & 0o007 for folder in (service.parent.parent, service.parent, service, service / "blobs")]
    assert modes == [1, 1, 5, 5]


@pytest.mark.parametrize("works, pressed, starts", [(True, "", True), (False, ENTER, False), (False, DOWN + ENTER, True)])
def test_the_menu_opens_the_folder_by_itself(project, keys, service, monkeypatch, works, pressed, starts):  # noqa: F811
    locked, ran = [True], []

    def run(command, check):
        ran.append(command)
        if not works:
            raise subprocess.CalledProcessError(1, command)
        locked[0] = len(ran) < 2

    monkeypatch.setattr(gpus, "locked_folder", lambda models: service if locked[0] else None)
    monkeypatch.setattr(computer_check.subprocess, "run", run)
    keys(pressed)
    assert computer_check.models_are_readable() == starts
    assert len(ran) == (2 if works else 1) and all(command[:2] == ["sudo", "chmod"] for command in ran)
    assert not works or computer_check.models_are_readable() and len(ran) == 2  # Only once

"""Checks that a model never runs on the CPU, not even a part of it."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

from types import SimpleNamespace

import pytest

from energy_anomaly_detection import parallel
from test_parallel import Local, local, only_folder, saved_config, servers  # noqa: F401
from test_resume_all_buildings import metrics, workspace  # noqa: F401


@pytest.mark.parametrize("thinking", ["on", "off"])
@pytest.mark.parametrize("windows", ["auto", "1"])
def test_a_model_too_large_for_the_gpu_is_skipped(local, servers, capsys, thinking, windows):  # noqa: F811
    servers.fits = 0
    model = Local(thinking)
    with pytest.raises(SystemExit) as end:
        local[1](model, "--thinking", thinking, "--parallel-windows", windows)
    assert end.value.code == parallel.NOT_ON_GPU
    assert not model.calls and not servers.running
    assert "does not fit completely on the GPU" in " ".join(capsys.readouterr().out.split())


def test_a_shorter_context_is_tried_before_a_thinking_model_is_skipped(local, servers):  # noqa: F811
    servers.fits, servers.room = 1, 70000
    model = Local("on")
    local[1](model, "--thinking", "on", "--parallel-windows", "1")
    assert servers.contexts == [262144, 131072, 65536] and model.context_length == 65536
    assert saved_config(only_folder(local[2] / "out"))["answer_context"] == 65536


def test_the_run_stops_when_the_model_leaves_the_gpu_and_continues_later(local, servers):  # noqa: F811
    _, run, tmp_path = local
    servers.stays = False
    first = Local()
    with pytest.raises(SystemExit) as end:
        run(first, "--thinking", "off", "--parallel-windows", "auto")
    assert end.value.code == 1 and 0 < first.calls < 6
    servers.stays = True
    second = Local()
    run(second, "--thinking", "off", "--parallel-windows", "auto", "--resume")
    assert first.calls + second.calls == 6  # The finished building is kept
    assert metrics(only_folder(tmp_path / "out"))


@pytest.mark.parametrize("codes, expected", [([4, 4], 4), ([4, 0], 4), ([4, 1], 1), ([0, 0], 0)])
def test_both_thinking_modes_tell_that_the_model_is_too_large(workspace, monkeypatch, codes, expected):  # noqa: F811
    runner, left = workspace[0], list(codes)
    monkeypatch.setattr(runner, "ensure_ollama_ready", lambda model: True)
    monkeypatch.setattr(runner, "get_thinking_modes", lambda model: ["off", "on"])
    monkeypatch.setattr(runner.cpu_guard, "run_watched", lambda command: left.pop(0))
    assert runner.run_thinking_modes("m", []) == expected


@pytest.mark.parametrize("vram, later, stays", [
    (100, "", True), (90, "", False), (100, "offloaded 20/49 layers to GPU\n", False), (100, "offloaded 49/49 layers to GPU\n", True)])
def test_a_model_loaded_again_with_less_room_is_noticed(monkeypatch, vram, later, stays):
    monkeypatch.setattr(parallel.requests, "get", lambda *a, **k: SimpleNamespace(json=lambda: {"models": [{"size": 100, "size_vram": vram}]}))
    server = parallel.RunServer("m", 2, 8192)
    server.output.write(b"offloaded 49/49 layers to GPU\n" + b"x" * 2000)
    server.output.flush()
    server.still_on_gpu()
    server.output.write(b"\n" + later.encode())
    server.output.flush()
    assert server.still_on_gpu() is stays

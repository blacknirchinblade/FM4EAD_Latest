"""Checks for answering several windows at the same time."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import argparse
import json
import logging
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from energy_anomaly_detection import parallel
from energy_anomaly_detection.models import ollama_models
from test_resume_all_buildings import FakeModel, metrics, only_folder, workspace  # noqa: F401


@pytest.mark.parametrize("value, expected", [("auto", "auto"), ("AUTO", "auto"), ("1", 1), ("6", 6)])
def test_values_of_the_option(value, expected):
    assert parallel.parse_parallel(value) == expected


@pytest.mark.parametrize("value", ["0", "-2", "many", "1.5"])
def test_wrong_values_are_refused(value):
    with pytest.raises(argparse.ArgumentTypeError):
        parallel.parse_parallel(value)


@pytest.mark.parametrize("hours, tokens, context", [(6, 4336, 8192), (24, 5056, 8192), (72, 6976, 16384), (168, 10816, 16384), (24, 32768, 40960)])
def test_context_has_room_for_the_prompt_and_the_longest_answer(hours, tokens, context):
    assert parallel.answer_context(hours, tokens) == context


@pytest.fixture
def servers(monkeypatch):
    """Servers that only record how they were started; ``fits`` answers at once fit on the GPU."""
    state = SimpleNamespace(fits=5, room=10**9, contexts=[], stays=True, started=[], running=set(), broken=False)

    class Server:
        def __init__(self, model, answers, context, choose_on_gpu=False):
            state.on_gpu = self.choose_on_gpu = choose_on_gpu
            self.answers, self.environment = answers, {"OLLAMA_HOST": f"127.0.0.1:{9000 + answers}"}

        def start(self):
            state.started.append(self.answers)
            state.running.add(self.answers)

        def wait(self):
            return True

        def holds(self, model, context):
            if state.broken:
                raise KeyboardInterrupt
            state.contexts.append(context)
            return self.answers <= state.fits and context <= state.room

        def still_on_gpu(self):
            return state.stays

        def stop(self):
            state.running.discard(self.answers)

    monkeypatch.setattr(parallel, "RunServer", Server)
    monkeypatch.setattr(parallel, "unload", lambda model: None)
    return state


def test_the_most_answers_that_fit_are_used_and_other_servers_end(servers):
    fitted = parallel.fit("m", 8192)
    assert (fitted.answers, fitted.context) == (5, 8192)
    assert servers.started == [16, 8, 4, 6, 5] and servers.running == {5}


@pytest.mark.parametrize("memory, answers, context", [(10 * 65536, 10, 65536), (2 * 65536, 4, 32768), (65536, 2, 32768), (20000, None, None)])
def test_large_models_think_with_less_room_but_more_answers(servers, monkeypatch, memory, answers, context):
    monkeypatch.setattr(parallel.RunServer, "holds", lambda server, model, size: server.answers * size <= memory)
    fitted = parallel.fit_thinking("m", 65536)
    assert (fitted and (fitted.answers, fitted.context)) == (answers and (answers, context))
    assert servers.running == ({answers} if answers else set())


def test_the_longer_context_stays_when_a_shorter_one_does_not_help(servers):
    servers.fits = 3
    fitted = parallel.fit_thinking("m", 65536)
    assert (fitted.answers, fitted.context) == (3, 65536) and servers.running == {3}
    assert parallel.fit_thinking("m", 65536, 2).answers == 2  # As many as wanted


def test_a_number_is_the_most_to_use(servers):
    assert parallel.fit("m", 8192, 3).answers == 3 and servers.started == [3]


def test_a_large_model_gets_no_server(servers):
    servers.fits = 1
    assert parallel.fit("m", 8192) is None and not servers.running


def test_ctrl_c_leaves_no_server_behind(servers):
    servers.broken = True
    with pytest.raises(KeyboardInterrupt):
        parallel.fit("m", 8192)
    assert not servers.running


@pytest.mark.parametrize("vram, held", [(100, True), (93, False)])
def test_a_model_partly_on_the_cpu_does_not_fit(monkeypatch, vram, held):
    monkeypatch.setattr(parallel.requests, "post", lambda *a, **k: SimpleNamespace(ok=True))
    monkeypatch.setattr(parallel.requests, "get", lambda *a, **k: SimpleNamespace(json=lambda: {"models": [{"size": 100, "size_vram": vram}]}))
    assert parallel.RunServer("m", 2, 8192).holds("m", 8192) is held


@pytest.mark.parametrize("log, held", [
    ("offloaded 49/49 layers to GPU\noffloaded 5/5 layers to GPU", True),
    ("offloaded 1/49 layers to GPU\noffloaded 5/5 layers to GPU", False),
    ("cannot meet free memory target of 1024 MiB, need to reduce device memory by 1972 MiB\noffloaded 25/25 layers to GPU", False),
    ("cannot meet free memory targets on all devices, need to use 900 MiB less in total\noffloaded 25/25 layers to GPU", False),
    ("", True)])
def test_the_log_shows_a_model_that_ollama_wrongly_reports_on_the_gpu(monkeypatch, log, held):
    monkeypatch.setattr(parallel.requests, "post", lambda *a, **k: SimpleNamespace(ok=True))
    monkeypatch.setattr(parallel.requests, "get", lambda *a, **k: SimpleNamespace(json=lambda: {"models": [{"size": 100, "size_vram": 100}]}))
    server = parallel.RunServer("m", 2, 8192)
    server.output.write(log.encode())
    server.output.flush()
    assert server.holds("m", 8192) is held


def test_the_server_uses_the_gpu_of_the_run(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-7")
    environment = parallel.RunServer("m", 6, 16384).environment
    assert (environment["CUDA_VISIBLE_DEVICES"], environment["OLLAMA_NUM_PARALLEL"], environment["OLLAMA_CONTEXT_LENGTH"]) == ("GPU-7", "6", "16384")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert "CUDA_VISIBLE_DEVICES" not in parallel.RunServer("m", 6, 16384).environment


def test_tokens_are_chosen_on_the_gpu_only_when_asked(servers, monkeypatch):
    assert parallel.fit("m", 8192, choose_on_gpu=True) and servers.on_gpu
    assert parallel.fit_alone("m", 8192, 4096, choose_on_gpu=True) and servers.on_gpu
    assert parallel.fit("m", 8192) and not servers.on_gpu
    monkeypatch.undo()  # The real server: its environment decides, also over a value set by the user
    monkeypatch.setenv("LLAMA_ARG_BACKEND_SAMPLING", "1")
    assert parallel.RunServer("m", 6, 8192).environment["LLAMA_ARG_BACKEND_SAMPLING"] == "0"
    assert parallel.RunServer("m", 6, 8192, True).environment["LLAMA_ARG_BACKEND_SAMPLING"] == "1"
    assert parallel.RunServer("m", 6, 8192).environment["LLAMA_ARG_CACHE_RAM"] == "0"  # No useless copies


class Local(ollama_models.OllamaModel):
    """An Ollama model whose answers are given here; it may need more room for its thinking."""

    def __init__(self, thinking="off", long=False):
        super().__init__("fake", base_url="http://127.0.0.1:1/api/generate", thinking=thinking)
        self.calls, self.long = 0, long

    def generate_response(self, prompt, **options):
        self.calls += 1
        if self.long and self.more_room_later:
            self.ran_out_of_room += 1
            return {"success": False, "content": "", "endless": True, "wait_for_room": True}
        return {"success": True, "content": '{"anomaly_indices": [3]}', "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}


@pytest.fixture
def local(workspace, servers, monkeypatch):  # noqa: F811
    runner, run, tmp_path = workspace
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
    monkeypatch.setattr(runner, "model_context", lambda model, url: 262144)
    monkeypatch.setattr(runner, "resolve_thinking_mode", lambda model, mode: mode)
    monkeypatch.setattr(runner.ollama_version, "server_version", lambda api: "0.40.26")
    monkeypatch.setattr(ollama_models, "largest_context", lambda model, url: 262144)
    return runner, run, tmp_path


def saved_config(folder):
    return json.loads((folder / "experiment_config.json").read_text())


def test_scores_are_the_same_with_one_or_several_windows(local, servers):
    _, run, tmp_path = local
    run(Local(), "--thinking", "off", output="one")
    model = Local()
    run(model, "--thinking", "off", "--parallel-windows", "auto", output="several")
    one, several = (only_folder(tmp_path / name) for name in ("one", "several"))
    assert model.calls == 6 and metrics(one) == metrics(several)
    assert model.base_url == "http://127.0.0.1:9005/api/generate"
    assert saved_config(several)["parallel_windows_used"] == 5 and saved_config(several)["answer_context"] == 8192
    assert saved_config(one)["parallel_windows_used"] == 1
    assert not saved_config(several)["tokens_chosen_on_gpu"]  # Thinking is off
    assert saved_config(several)["ollama_version"] == "0.40.26"


def test_an_experiment_continues_with_another_number_of_windows(local, servers):
    _, run, tmp_path = local
    run(Local(), "--thinking", "off", "--max-buildings", "3", "--parallel-windows", "auto")
    model = Local()
    run(model, "--thinking", "off", "--max-buildings", "3", "--resume")
    assert model.calls == 0


def test_long_thinking_is_tried_once_and_asked_again_with_more_room(local, servers, monkeypatch):
    runner, run, tmp_path = local
    results = []
    monkeypatch.setattr(runner, "main", lambda main=runner.main: results.append(main()))
    model = Local("on", long=True)
    run(model, "--thinking", "on", "--parallel-windows", "auto")
    folder = only_folder(tmp_path / "out")
    assert results == [True] and model.calls == 6  # No second try with the same context
    assert model.context_length == parallel.THINKING_CONTEXT
    assert "needs a larger context" in "".join(path.read_text() for path in folder.rglob("failed_windows.txt"))

    model = Local("on", long=True)
    run(model, "--thinking", "on", "--parallel-windows", "auto", "--parallel-windows", "1", "--redo-failed")
    assert results[-1] is False and model.calls == 6
    assert sum(int(row["total_errors"]) for row in metrics(folder) if "total_errors" in row) == 0
    config = saved_config(folder)
    assert config["parallel_windows_used"] == 5 and config["redone"][0]["answer_context"] == 262144
    assert config["tokens_chosen_on_gpu"] and config["redone"][0]["tokens_chosen_on_gpu"]


def test_a_thinking_model_gets_little_room_when_thinking_is_off(local, servers, monkeypatch):
    runner, run, tmp_path = local
    results = []
    monkeypatch.setattr(runner, "main", lambda main=runner.main: results.append(main()))
    model = Local("off", long=True)
    model.is_reasoning_model = True
    run(model, "--thinking", "off", "--parallel-windows", "auto")
    folder = only_folder(tmp_path / "out")
    assert results == [True] and saved_config(folder)["answer_context"] == 8192  # Asked again alone afterwards

    model = Local("off", long=True)
    model.is_reasoning_model = True
    run(model, "--thinking", "off", "--parallel-windows", "auto", "--parallel-windows", "1", "--redo-failed")
    assert results[-1] is False and saved_config(folder)["redone"][0]["answer_context"] == 40960


@pytest.mark.parametrize("name, abilities, thinks", [("new-model:9b", ["completion", "thinking"], True), ("new-model:9b", ["completion"], False), ("qwen3.8:latest", [], True)])
def test_ollama_tells_whether_a_new_model_can_think(monkeypatch, name, abilities, thinks):
    monkeypatch.setattr(ollama_models, "capabilities", lambda model, url: abilities)
    model = ollama_models.OllamaModel(name, base_url="http://127.0.0.1:1/api/generate", thinking="off")
    alone = model.calculate_dynamic_max_tokens(24)
    model.use_server("http://127.0.0.1:2/api/generate", 8192, more_room_later=thinks)
    together = model.calculate_dynamic_max_tokens(24)
    assert alone == (32768 if thinks else 5056) and together == 5056  # Never more than its place holds


def test_an_endless_normal_answer_is_not_asked_again_alone(local, servers):
    _, run, _ = local
    model = Local("off")
    run(model, "--thinking", "off", "--parallel-windows", "auto")
    assert not model.more_room_later  # Its context is already the largest one


def test_the_second_pass_keeps_the_options(local, monkeypatch):
    runner, _, _ = local
    commands = []
    monkeypatch.setattr(runner.cpu_guard, "run_watched", lambda command: commands.append(command) or 0)
    monkeypatch.setattr(sys, "argv", ["run", "--model", "m", "--clean", "--parallel-windows", "auto"])
    assert runner.redo_with_more_room() == 0
    assert commands[0][2:] == ["--model", "m", "--parallel-windows", "auto", "--parallel-windows", "1", "--redo-failed"]


def test_auto_needs_ollama(local, tmp_path):
    runner, _, _ = local
    result = subprocess.run([sys.executable, runner.__file__, "--provider", "deepseek", "--api-key", "x", "--parallel-windows", "auto",
                             "--output-dir", str(tmp_path / "none")], capture_output=True, text=True, timeout=60)
    assert result.returncode == 2 and "only with --provider ollama" in result.stderr


@pytest.mark.parametrize("windows", ["1", "auto"])
def test_the_last_answer_is_shown_with_one_or_several_windows(local, windows, monkeypatch):
    runner, run, _ = local
    seen = []
    monkeypatch.setattr(runner.RunScreen, "answered", lambda screen, result=None: seen.append(result))
    run(Local(), "--thinking", "off", "--parallel-windows", windows)
    assert len(seen) == 6  # Hour 3 is the anomaly and the answer
    assert all((r["flagged"], r["correct"], r["true"], r["hours"], r["failed"]) == (1, 1, 1, 24, False) for r in seen)
    assert {r["building"] for r in seen} == {1, 2, 3}


def test_ctrl_c_does_not_wait_for_the_other_windows(workspace, monkeypatch):  # noqa: F811
    runner, pause = workspace[0], threading.Event().wait  # time.sleep does nothing in this workspace
    started = []

    def slow(args):
        started.append(args[1])
        pause(0 if args[1] == 0 else 1.5)
        return args[1], SimpleNamespace(success=True, was_skipped=False), False

    def stop(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "process_window_parallel", slow)
    window = pd.DataFrame({"anomaly": [1], "timestamp": [pd.Timestamp("2016-01-01")]})
    begin = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        runner.process_windows_parallel(
            [window] * 12, 1, None, None, [], "base", 1, None, logging.getLogger("test"), max_parallel=2, answered=stop)
    assert time.monotonic() - begin < 1
    pause(1.8)
    assert len(started) <= 4  # The waiting windows are never asked

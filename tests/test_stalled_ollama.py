"""Checks that an Ollama server that stops answering is restarted and no window is lost."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from energy_anomaly_detection import parallel
from energy_anomaly_detection.models import ollama_models
from test_parallel import Local, local, servers  # noqa: F401
from test_resume_all_buildings import only_folder, workspace  # noqa: F401

ANSWER = '{"anomaly_indices": [3]}'


@pytest.fixture
def ollama(monkeypatch):
    """A server that sends nothing, or stops in the middle, until it is restarted."""
    state = SimpleNamespace(stuck=True, first_piece=False, asked=0, restarts=0, free=threading.Event(), works=True)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            state.asked += 1
            stuck, free = state.stuck, state.free
            if not stuck or state.first_piece:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"thinking": "so"}).encode() + b"\n")
                self.wfile.flush()
            if stuck:
                free.wait(10)  # Then the connection ends without an answer, as when a server is stopped
                return
            self.wfile.write(json.dumps({"response": ANSWER, "done": True, "eval_count": 9}).encode() + b"\n")

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http.daemon_threads = True
    threading.Thread(target=http.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{http.server_port}/api/generate"

    def stop(self):
        state.free.set()

    def start(self):
        state.restarts += 1
        state.stuck, state.free = not state.works, threading.Event()

    monkeypatch.setattr(parallel.RunServer, "stop", stop)
    monkeypatch.setattr(parallel.RunServer, "start", start)
    monkeypatch.setattr(parallel.RunServer, "wait", lambda self: True)
    monkeypatch.setattr(parallel.RunServer, "holds", lambda self, model, context: True)
    monkeypatch.setattr(ollama_models, "SILENCE", 0.5)
    yield state
    state.free.set()
    http.shutdown()


def thinking_model(state, answers=1):
    model = ollama_models.OllamaModel("m", base_url=state.url, thinking="on", seed=42)
    model.use_server(state.url, 8192, more_room_later=False, server=parallel.RunServer("m", answers, 8192))
    return model


@pytest.mark.parametrize("first_piece", [False, True])
def test_a_silent_server_is_restarted_and_asked_again(ollama, first_piece):
    ollama.first_piece = first_piece
    reply = thinking_model(ollama).generate_response("p")
    assert reply["success"] and reply["content"] == ANSWER
    assert reply["thinking"] == "so"  # Nothing of the interrupted answer is left
    assert (ollama.restarts, ollama.asked) == (1, 2)


def test_one_restart_serves_all_windows(ollama):
    model, replies = thinking_model(ollama, 4), []
    threads = [threading.Thread(target=lambda: replies.append(model.generate_response("p"))) for _ in range(4)]
    [thread.start() for thread in threads]
    [thread.join(20) for thread in threads]
    assert [reply["content"] for reply in replies] == [ANSWER] * 4 and ollama.restarts == 1


def test_a_server_that_stays_silent_does_not_hold_the_run_forever(ollama):
    ollama.works = False
    reply = thinking_model(ollama).generate_response("p")
    assert not reply["success"] and ollama.restarts == ollama_models.RESTARTS


def test_other_errors_do_not_restart_the_server(ollama, monkeypatch):
    def refuse(*args, **options):
        raise RuntimeError("wrong request")

    monkeypatch.setattr(ollama_models.requests, "post", refuse)
    assert not thinking_model(ollama).generate_response("p")["success"] and ollama.restarts == 0


@pytest.mark.parametrize("thinking, started", [("on", [1]), ("off", [])])
def test_thinking_one_window_at_a_time_has_its_own_server(local, servers, thinking, started):  # noqa: F811
    _, run, tmp_path = local
    model = Local(thinking)
    run(model, "--thinking", thinking, "--parallel-windows", "1")
    config = json.loads((only_folder(tmp_path / "out") / "experiment_config.json").read_text())
    assert servers.started == started and config["parallel_windows_used"] == 1
    if started:
        assert model.base_url == "http://127.0.0.1:9001/api/generate" and config["answer_context"] == 262144


def test_a_model_too_large_for_the_gpu_keeps_the_normal_server(local, servers):  # noqa: F811
    servers.fits = 0
    model = Local("on")
    local[1](model, "--thinking", "on", "--parallel-windows", "auto")
    assert model.base_url == "http://127.0.0.1:1/api/generate" and model.calls and not servers.running

"""Checks that the windows of all buildings share the places on the GPU, and that a stopped run saves nothing wrong."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import random
import signal
import threading
import time

import pytest

from energy_anomaly_detection import parallel
from test_parallel import Local, local, servers  # noqa: F401
from test_resume_all_buildings import metrics, only_folder, workspace  # noqa: F401

pause = threading.Event().wait  # time.sleep does nothing in the workspace
AUTO = ("--thinking", "off", "--parallel-windows", "auto")


@pytest.mark.parametrize("fits", range(1, 17))
def test_the_most_that_fits_is_found_with_few_starts(servers, fits):  # noqa: F811
    servers.fits = fits
    fitted = parallel.fit("m", 8192)
    assert (fitted.answers if fitted else 1) == fits
    assert servers.started[0] == 16 and len(servers.started) <= 6
    assert servers.running == ({fits} if fitted else set())


def test_less_room_during_the_search_still_ends_with_a_server_that_fits(servers, monkeypatch):  # noqa: F811
    servers.fits = 12
    stop = parallel.RunServer.stop

    def shrink(self):
        stop(self)
        if servers.started[-1] == 13:  # Another program takes memory after 12 was seen to fit
            servers.fits = 9
    monkeypatch.setattr(parallel.RunServer, "stop", shrink)
    assert parallel.fit("m", 8192).answers <= 9 and len(servers.running) == 1


def run_queue(places, sizes, seconds):
    """Run buildings with these numbers of windows. Returns the order of the ends and the average of busy places."""
    queue, busy, lock = parallel.WindowQueue(places), [0, 0.0, time.monotonic()], threading.Lock()

    def count(change):
        with lock:
            now = time.monotonic()
            busy[1] += busy[0] * (now - busy[2])
            busy[0], busy[2] = busy[0] + change, now

    def ask(window):
        count(1)
        time.sleep(seconds(window))
        count(-1)
        return window

    def process(building):
        windows = [(building, number) for number in range(sizes[building])]
        return [future.result() for future in queue.submit(building, ask, windows)] == windows
    begin = time.monotonic()
    with queue:
        ends = list(queue.finished(list(sizes), process))
    assert all(correct for _, correct in ends) and sorted(building for building, _ in ends) == sorted(sizes)
    return [building for building, _ in ends], busy[1] / (time.monotonic() - begin)


def test_the_places_stay_busy_between_buildings():
    lengths = random.Random(42)
    times = {(building, number): lengths.choice((0.02, 0.05, 0.4)) for building in range(12) for number in range(12)}
    _, busy = run_queue(8, {building: 12 for building in range(12)}, times.get)
    assert busy > 6.5  # About 4.5 when every building waits for its last answer


def test_one_long_answer_does_not_hold_the_others():
    ends, _ = run_queue(4, {building: 5 for building in range(6)}, lambda window: 1.0 if window == (0, 0) else 0.02)
    assert ends[-1] == 0


def test_buildings_without_windows_are_finished_too():
    assert len(run_queue(3, {1: 0, 2: 4, 3: 0, 4: 0, 5: 2}, lambda window: 0.01)[0]) == 5


class Ending(Local):
    """Some answers arrive only after the run was told to stop, and are failures then, like from an ended server."""

    def __init__(self, good, error=None):
        super().__init__("off")
        self.good, self.error, self.broken, self.lock = good, error, threading.Event(), threading.Lock()

    def generate_response(self, prompt, **options):
        with self.lock:
            self.calls += 1
            number = self.calls
        if number <= self.good:
            return {"success": True, "content": '{"anomaly_indices": [3]}', "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        self.broken.set()
        pause(0.2)
        return {"success": False, "content": "ERROR: connection refused"}


def saved_errors(folder):
    return [json.loads(path.read_text())["total_errors"] for path in folder.glob("building_*/building_summary.json")]


@pytest.mark.parametrize("good", range(6))
def test_a_dead_server_leaves_no_failed_building_behind(local, servers, monkeypatch, good):  # noqa: F811
    runner, run, tmp_path = local
    run(Local(), *AUTO, output="reference")
    model = Ending(good)
    monkeypatch.setattr(runner, "check_ollama_running", lambda *args: not model.broken.is_set())
    with pytest.raises(SystemExit):
        run(model, *AUTO)
    pause(0.5)  # Late answers must not be saved either
    assert not any(saved_errors(only_folder(tmp_path / "out")))
    monkeypatch.setattr(runner, "check_ollama_running", lambda *args: True)
    run(Local(), *AUTO, "--resume")
    assert metrics(only_folder(tmp_path / "out")) == metrics(only_folder(tmp_path / "reference"))


@pytest.mark.parametrize("good", (1, 3, 5))
def test_ctrl_c_saves_only_finished_buildings(local, servers, monkeypatch, good):  # noqa: F811
    runner, run, tmp_path = local
    run(Local(), *AUTO, output="reference")
    model, wait = Ending(good), parallel.wait

    def interrupted(*args, **options):
        if model.broken.is_set():
            raise KeyboardInterrupt
        return wait(*args, **options)
    monkeypatch.setattr(parallel, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(model, *AUTO)
    pause(0.5)
    assert not any(saved_errors(only_folder(tmp_path / "out")))
    monkeypatch.setattr(parallel, "wait", wait)
    run(Local(), *AUTO, "--resume")
    assert metrics(only_folder(tmp_path / "out")) == metrics(only_folder(tmp_path / "reference"))


@pytest.mark.parametrize("while_saving", (False, True))
def test_ctrl_c_does_not_wait_for_long_answers(while_saving):
    queue, saved, asked = parallel.WindowQueue(2), [], []

    def ask(window):
        asked.append(window)
        time.sleep(0.01 if window == (0, 0) else 1.5)

    def process(building):
        [future.result() for future in queue.submit(building, ask, [(building, number) for number in range(1 if building == 0 else 4)])]
        with queue.saving():
            saved.append(building)
    begin = time.monotonic()
    with pytest.raises(KeyboardInterrupt), queue:
        for _ in queue.finished(range(5), process):
            if not while_saving:
                threading.Timer(0.2, lambda: signal.raise_signal(signal.SIGINT)).start()
                continue
            raise KeyboardInterrupt
    assert time.monotonic() - begin < 1
    time.sleep(1.8)
    assert saved == [0] and len(asked) <= 4  # No other window was asked, no other building saved

"""Answer several windows at the same time, as many as fit on the GPU with the whole model.

Ollama reserves the same context for every answer when it loads a model, so the number of
answers and their context are chosen together, on a private Ollama server for the run.
"""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import argparse
import os
import re
import tempfile
import threading
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import requests

from energy_anomaly_detection.gpus import Gpu, GpuServer, _model_folder

MOST = 16  # On an RTX 5090, llama3.1:8b wrote 1.5 times as fast with 16 as with 8
# llama-server copies every finished answer to normal memory in case its text comes again, while the GPU waits. Here every
# window is different: without the copies, 203 windows of gemma4:12b took 813 instead of 909 seconds
NO_COPIES = {"LLAMA_ARG_CACHE_RAM": "0", "LLAMA_ARG_CTX_CHECKPOINTS": "0"}
THINKING_CONTEXT = 65536  # For each answer at first; an answer that needs more is asked again alone with the largest one
SHORTER_CONTEXT = 32768  # For large models: none of 402 thinking answers needed more
FEW = 8  # With fewer answers at once, a shorter context is tried
STEP = 8192
CHOOSE_ON_GPU = "LLAMA_ARG_BACKEND_SAMPLING"  # Read by the llama-server that Ollama starts; others ignore it
NOT_ON_GPU = 4  # Exit code of a run whose model does not fit; trying again would end the same way


def partly_on_cpu(log: str) -> bool:
    """Tell from the log of an Ollama server if a model did not fit the GPU.

    Ollama can report such a model as completely on the GPU, so its own numbers are not enough.
    """
    layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    too_large = "need to reduce device memory" in log or "cannot meet free memory targets on all devices" in log
    return too_large or any(loaded != total for loaded, total in layers)


def parse_parallel(value: str) -> int | str:
    """Validate a --parallel-windows value: auto, or a number."""
    if value.strip().lower() == "auto":
        return "auto"
    if value.isdecimal() and int(value) > 0:
        return int(value)
    raise argparse.ArgumentTypeError("use auto, or a number from 1")


def answer_context(hours: int, answer_tokens: int) -> int:
    """Return a context with room for the prompt of a window, its longest answer and some spare tokens."""
    needed = answer_tokens + 1024 + 24 * hours  # A reading takes up to about 20 tokens with its hour and time
    return -(-needed // STEP) * STEP


class RunServer(GpuServer):
    """An Ollama server for one run, on the GPU given by CUDA_VISIBLE_DEVICES or on every GPU."""

    def __init__(self, model: str, answers: int, context: int, choose_on_gpu: bool = False):
        """``choose_on_gpu`` moves the choice of every next token from one CPU thread to the GPU.

        That thread is what the GPU waits for: with 14 answers of gemma4:12b on an RTX 5090, 843 tokens per
        second became 1,190. A forced JSON format cannot be checked on the GPU and becomes slower, so this
        is only for answers without one.
        """
        chosen = os.environ.get("CUDA_VISIBLE_DEVICES")
        super().__init__(Gpu(0, chosen or "", "", 0, 0), _model_folder([model]))
        if chosen is None:
            del self.environment["CUDA_VISIBLE_DEVICES"]
        self.output = tempfile.TemporaryFile()  # Disappears by itself with the program
        self.model, self.context = model, context
        self.restarts, self.renewing = 0, threading.Lock()
        self.checked = 0  # How much of the log ``still_on_gpu`` has read
        self.environment.update(OLLAMA_NUM_PARALLEL=str(answers), OLLAMA_CONTEXT_LENGTH=str(context))
        self.choose_on_gpu = choose_on_gpu
        self.environment[CHOOSE_ON_GPU] = "1" if choose_on_gpu else "0"
        self.environment.update(NO_COPIES)

    def holds(self, model: str, context: int) -> bool:
        """Load the model and tell if all of it is in GPU memory."""
        api = f"http://127.0.0.1:{self.port}/api"
        try:
            if not requests.post(f"{api}/generate", json={"model": model, "options": {"num_ctx": context}}, timeout=900).ok:
                return False
            loaded = requests.get(f"{api}/ps", timeout=30).json()["models"]
            if not loaded or any(entry["size_vram"] < entry["size"] for entry in loaded):
                return False
            # pread leaves the position alone, because the server writes to the same open file
            log = os.pread(self.output.fileno(), os.fstat(self.output.fileno()).st_size, 0)
            return not partly_on_cpu(log.decode(errors="replace"))
        except (requests.RequestException, ValueError, KeyError):
            return False

    def still_on_gpu(self) -> bool:
        """Tell if the model stayed in GPU memory. Ollama loads it again after a crash, maybe with less room than before."""
        size = os.fstat(self.output.fileno()).st_size
        start = max(self.checked - 500, 0)  # The last line may have been incomplete
        if partly_on_cpu(os.pread(self.output.fileno(), size - start, start).decode(errors="replace")):
            return False
        self.checked = size
        try:
            loaded = requests.get(f"http://127.0.0.1:{self.port}/api/ps", timeout=30).json()["models"]
            return all(entry["size_vram"] >= entry["size"] for entry in loaded)
        except (requests.RequestException, ValueError, KeyError):
            return True  # A stopped server is noticed elsewhere

    def renewed(self, seen: int, silent: bool) -> bool:
        """Tell if the server was restarted since ``seen`` restarts. A silent one is restarted now, once for all windows."""
        with self.renewing:
            if self.restarts != seen:
                return True
            if not silent:
                return False
            self.stop()
            self.start()
            self.restarts += 1
            return self.wait() and self.holds(self.model, self.context)


@dataclass
class Fit:
    server: RunServer
    answers: int
    context: int


def unload(model: str) -> None:
    """Free the GPU memory that the normal Ollama server uses for the model."""
    from energy_anomaly_detection.models.ollama_models import get_ollama_base_url

    try:
        requests.post(get_ollama_base_url(), json={"model": model, "keep_alive": 0}, timeout=60)
    except requests.RequestException:
        pass


def fit(model: str, context: int, most: int = MOST, least: int = 2, choose_on_gpu: bool = False) -> Fit | None:
    """Start a server with the most answers at once that fit, or return None when not even ``least`` do.

    Starts with ``most`` and then halves the range that is left, because loading a large model takes long.
    """
    unload(model)
    fits, too_many, answers = least - 1, most + 1, most
    while True:
        server = RunServer(model, answers, context, choose_on_gpu)
        try:
            server.start()
            held = server.wait() and server.holds(model, context)
        except BaseException:
            server.stop()
            raise
        if held:
            fits = answers
            if too_many - fits == 1:
                return Fit(server, answers, context)
        else:
            too_many = answers
            fits = min(fits, answers - 1)  # It fitted before, but another program may have taken memory since
        server.stop()
        if too_many <= least:
            return None
        answers = max((fits + too_many) // 2, least)


def fit_thinking(model: str, context: int, most: int = MOST, choose_on_gpu: bool = True) -> Fit | None:
    """Like ``fit``, but with a shorter context when a large model leaves room for only a few answers."""
    fitted = fit(model, context, most, choose_on_gpu=choose_on_gpu)
    if context <= SHORTER_CONTEXT or fitted and fitted.answers >= min(FEW, most):
        return fitted
    if fitted:
        fitted.server.stop()
    shorter = fit(model, SHORTER_CONTEXT, most, choose_on_gpu=choose_on_gpu)
    if not fitted or shorter and shorter.answers > fitted.answers:
        return shorter
    if shorter:
        shorter.server.stop()
    return fit(model, context, fitted.answers, choose_on_gpu=choose_on_gpu)


def fit_alone(model: str, context: int, smallest: int, choose_on_gpu: bool = False) -> Fit | None:
    """Start a server for one answer at a time, with a shorter context if needed but never below ``smallest``."""
    while True:
        fitted = fit(model, context, most=1, least=1, choose_on_gpu=choose_on_gpu)
        if fitted or context <= smallest:
            return fitted
        context = max(context // 2, smallest)


class Stopped(BaseException):
    """The run ends now, so nothing that is unfinished may be saved. Not an Exception: it is no failed window."""


class WindowQueue:
    """Keep every place on the GPU busy until the last building.

    The windows of the next buildings wait behind those of the current one. Otherwise most places
    would be empty at the end of every building, until its longest answer is finished.
    """

    def __init__(self, places: int):
        self.places = places
        self._windows = ThreadPoolExecutor(places)
        self._buildings = ThreadPoolExecutor(places + 4)
        self._waiting = 0  # Windows without a place
        self._queued: set = set()  # Buildings whose windows are in the queue
        self._counting, self._saving = threading.Lock(), threading.Lock()
        self._stopped = False

    def submit(self, building: int, function: Callable, windows: Sequence) -> list[Future]:
        with self._counting:
            self._waiting += len(windows)
        futures = [self._windows.submit(self._ask, function, window) for window in windows]
        self._queued.add(building)
        return futures

    def _ask(self, function: Callable, window: Any) -> Any:
        with self._counting:
            self._waiting -= 1
        self.check()
        return function(window)

    def check(self) -> None:
        if self._stopped:
            raise Stopped

    @contextmanager
    def saving(self) -> Iterator[None]:
        """Mark a building as finished inside this block; never after ``stop``."""
        with self._saving:
            self.check()
            yield

    def stop(self) -> None:
        """From now on no window is asked and no building is saved. Answers on their way are ignored."""
        with self._saving:
            self._stopped = True

    def finished(self, buildings: Sequence[int], process: Callable[[int], Any]) -> Iterator[tuple[int, Any]]:
        """Run ``process`` for every building and return each one with its outcome as soon as it is finished."""
        todo, active = deque(buildings), {}
        while todo or active:
            preparing = any(building not in self._queued and not future.done() for future, building in active.items())
            if todo and not preparing and self._waiting < self.places:
                building = todo.popleft()
                active[self._buildings.submit(process, building)] = building
            for future in wait(active, timeout=0.02, return_when=FIRST_COMPLETED).done:
                yield active.pop(future), future.result()

    def __enter__(self) -> "WindowQueue":
        return self

    def __exit__(self, error: type[BaseException] | None, *details: Any) -> None:
        if error:
            self.stop()
        for pool in (self._buildings, self._windows):
            pool.shutdown(wait=not error)  # After Ctrl+C, do not wait for long answers

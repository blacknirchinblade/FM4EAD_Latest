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
from dataclasses import dataclass

import requests

from energy_anomaly_detection.gpus import Gpu, GpuServer, _model_folder

MOST = 8  # More answers at once bring little, because they share the speed of one GPU
THINKING_CONTEXT = 65536  # For each answer at first; an answer that needs more is asked again alone with the largest one
STEP = 8192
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

    def __init__(self, model: str, answers: int, context: int):
        chosen = os.environ.get("CUDA_VISIBLE_DEVICES")
        super().__init__(Gpu(0, chosen or "", "", 0, 0), _model_folder([model]))
        if chosen is None:
            del self.environment["CUDA_VISIBLE_DEVICES"]
        self.output = tempfile.TemporaryFile()  # Disappears by itself with the program
        self.model, self.context = model, context
        self.restarts, self.renewing = 0, threading.Lock()
        self.checked = 0  # How much of the log ``still_on_gpu`` has read
        self.environment.update(OLLAMA_NUM_PARALLEL=str(answers), OLLAMA_CONTEXT_LENGTH=str(context))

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


def fit(model: str, context: int, most: int = MOST, least: int = 2) -> Fit | None:
    """Start a server with the most answers at once that fit, or return None when not even ``least`` do."""
    unload(model)
    for answers in range(most, least - 1, -1):
        server = RunServer(model, answers, context)
        try:
            server.start()
            if server.wait() and server.holds(model, context):
                return Fit(server, answers, context)
        except BaseException:
            server.stop()
            raise
        server.stop()
    return None


def fit_alone(model: str, context: int, smallest: int) -> Fit | None:
    """Start a server for one answer at a time, with a shorter context if needed but never below ``smallest``."""
    while True:
        fitted = fit(model, context, most=1, least=1)
        if fitted or context <= smallest:
            return fitted
        context = max(context // 2, smallest)

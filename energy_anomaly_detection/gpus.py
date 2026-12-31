"""Run several models at the same time, one on each graphics card.

Every chosen GPU gets its own private Ollama server that sees only that GPU. The
models wait in one queue, and a GPU that finishes takes the next one.
"""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import ctypes
import os
import shutil
import signal
import socket
import subprocess
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import requests
from questionary import Choice
from rich.console import Group
from rich.live import Live
from rich.text import Text

from energy_anomaly_detection import menu, run_queue
from energy_anomaly_detection.menu import Settings, console
from energy_anomaly_detection.utils.busy import working
from energy_anomaly_detection.utils.computer_usage import ComputerMonitor
from energy_anomaly_detection.utils.run_screen import WindowKeys, read_state, run_panel

# What Ollama itself chooses for one GPU of 24 to 47 GB. Fixed, so that every GPU treats a model alike.
CONTEXT_LENGTH = os.environ.get("OLLAMA_CONTEXT_LENGTH") or "32768"
SPARE_GB = 4  # Memory a model needs beside its file; without it, Ollama moves part of the model to the slow CPU


@dataclass(frozen=True)
class Gpu:
    index: int
    uuid: str
    name: str
    total_gb: float
    free_gb: float


@dataclass
class Job:
    """One model, with all of its window sizes or one of them, waiting for a GPU."""

    model: str
    windows: list[int]
    number: int = 0

    @property
    def label(self) -> str:
        return f"{self.model}, {', '.join(map(str, self.windows))}h"


def list_gpus() -> list[Gpu]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=True).stdout
        rows = [[part.strip() for part in line.split(",")] for line in output.splitlines() if line.strip()]
        return [Gpu(int(index), uuid, name.removeprefix("NVIDIA GeForce "), float(total) / 1024, float(free) / 1024)
                for index, uuid, name, total, free in rows]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def chosen_gpus(settings: Settings) -> list[Gpu]:
    return [gpu for gpu in list_gpus() if gpu.index in (settings.gpus or [])]


def describe(settings: Settings) -> str:
    if settings.gpus is None:
        return "not chosen yet, asked at the start"
    if not settings.gpus:
        return "one model after another"
    numbers = ", ".join(map(str, settings.gpus))
    return f"{numbers}: one model on each" if len(settings.gpus) > 1 else f"only {numbers}"


def choose_gpus(current: list[int] | None) -> list[int] | None:
    """Ask how to use several GPUs. Returns their numbers, an empty list for one after another, or None to go back."""
    gpus = list_gpus()
    everything = [gpu.index for gpu in gpus]
    default = "one" if current == [] else "some" if current and current != everything else "all"
    answer = menu._select(f"This computer has {len(gpus)} GPUs. How should they be used?", [
        Choice(f"One model on each of the {len(gpus)} GPUs", "all",
               description="Fastest for several models. A GPU that finishes takes the next model by itself."),
        Choice("Choose the GPUs", "some", description="For example when someone else uses one of them."),
        Choice("One model after another", "one",
               description="Ollama places each model itself. Models too large for one GPU can use several."),
    ], default, page=True)
    if answer != "some":
        return {"all": everything, "one": [], None: None}[answer]
    return menu._checkbox("GPUs to use", [
        Choice(f"GPU {gpu.index}  {gpu.name}", gpu.index, checked=gpu.index in (current or []),
               description=f"{gpu.free_gb:.0f} of {gpu.total_gb:.0f} GB free") for gpu in gpus])


def plan_jobs(settings: Settings, gpus: list[Gpu], sizes: dict[str, float], left_out: set[str] = frozenset()) -> tuple[list[Job], list[Job]]:
    """Split the work into jobs for single GPUs, and models that are too large for one."""
    room = min(gpu.total_gb for gpu in gpus) * 1.074 - SPARE_GB  # Ollama counts in units of 1e9 bytes
    fitting = [model for model in settings.models if sizes.get(model, 0) <= room]
    large = [Job(model, settings.windows) for model in settings.models if model not in fitting]
    if len([model for model in fitting if model not in left_out]) >= len(gpus):
        jobs = [Job(model, settings.windows) for model in fitting]
    else:  # Fewer models than GPUs: share the window sizes, so that no GPU stays idle
        jobs = [Job(model, [size]) for model in fitting for size in settings.windows]
    for number, job in enumerate(jobs, 1):
        job.number = number
    return jobs, large


SERVICE_MODELS = Path("/usr/share/ollama/.ollama/models")  # Where the Ollama service of Linux saves models


def _held(folder: Path, models: list[str]) -> int:
    """Count the ``models`` that a folder has and this user can read."""
    count = 0
    for model in models:
        name, _, tag = model.partition(":")
        path = Path("registry.ollama.ai", *(name.split("/") if "/" in name else ("library", name)), tag or "latest")
        count += os.access(folder / "manifests" / path, os.R_OK)
    return count


def _model_folder(models: list[str]) -> Path:
    """Return the folder that already holds most of ``models``: of the Ollama service, or of this user."""
    own = Path.home() / ".ollama" / "models"
    folders = [Path(folder) for folder in (os.environ.get("OLLAMA_MODELS"), own, SERVICE_MODELS) if folder]
    return max((folder for folder in folders if os.access(folder, os.R_OK | os.X_OK)), key=lambda folder: _held(folder, models), default=own)


def locked_folder(models: list[str]) -> Path | None:
    """Return the model folder of the Ollama service when this user may not read it but needs it for ``models``."""
    try:
        if not SERVICE_MODELS.is_dir() or os.access(SERVICE_MODELS / "blobs", os.R_OK | os.X_OK) or not (SERVICE_MODELS / "blobs").exists():
            return None
    except PermissionError:
        pass
    return None if models and _held(_model_folder(models), models) == len(models) else SERVICE_MODELS


def unlock_commands() -> list[str]:
    """Return commands that let every user of this computer read the models, but not change them."""
    return [f"sudo chmod o+x {SERVICE_MODELS.parent.parent} {SERVICE_MODELS.parent}", f"sudo chmod -R o+rX {SERVICE_MODELS}"]


def _end_with_parent() -> None:
    """Let Linux stop the server when this program ends for any reason, so no GPU memory stays in use."""
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)


class GpuServer:
    """An Ollama server that uses one GPU and accepts connections only from this computer."""

    def __init__(self, gpu: Gpu, models: Path):
        self.gpu = gpu
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            self.port = free.getsockname()[1]
        self.environment = {
            "OLLAMA_HOST": f"127.0.0.1:{self.port}", "OLLAMA_MODELS": str(models),
            "CUDA_VISIBLE_DEVICES": gpu.uuid, "GGML_VK_VISIBLE_DEVICES": "-1",  # Vulkan would still see every GPU
            "OLLAMA_NOPRUNE": "1",  # Never clean up a model folder that another server owns
            "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_CONTEXT_LENGTH": CONTEXT_LENGTH,
            "OLLAMA_KEEP_ALIVE": "48h", "OLLAMA_NUM_PARALLEL": "1",
        }
        self.process: subprocess.Popen | None = None
        self.output = subprocess.DEVNULL  # Or an open file for the log of the server

    def start(self) -> None:
        self.process = subprocess.Popen(
            ["ollama", "serve"], env={**os.environ, **self.environment}, stdin=subprocess.DEVNULL,
            stdout=self.output, stderr=self.output, start_new_session=True, preexec_fn=_end_with_parent)

    def models(self) -> list[str] | None:
        try:
            return [model["name"] for model in requests.get(f"http://127.0.0.1:{self.port}/api/tags", timeout=3).json()["models"]]
        except (requests.RequestException, ValueError, KeyError):
            return None

    def wait(self, seconds: float = 30) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end and self.process.poll() is None:
            if self.models() is not None:
                return True
            time.sleep(0.3)
        return False

    def stop(self) -> None:
        process, self.process = self.process, None
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(15)
            except subprocess.TimeoutExpired:
                pass
        if process:
            try:
                os.killpg(process.pid, signal.SIGKILL)  # Also a model process that did not end
            except OSError:
                pass  # Normally everything has ended


class Queue:
    """Give each job to the first free GPU and show all running experiments on one screen."""

    def __init__(self, settings: Settings, servers: list[GpuServer], jobs: list[Job]):
        self.settings, self.servers = settings, servers
        self.root = menu.PROJECT_ROOT / settings.output_root
        self.total = len(jobs)
        self.waiting = deque(jobs)
        self.active: dict[int, tuple[Job, subprocess.Popen, float]] = {}
        self.finished: list[Job] = []
        self.failed: list[Job] = []
        self.states: dict[int, dict[str, Any]] = {}
        self.keys = WindowKeys()
        self.monitor = ComputerMonitor()

    def log(self, gpu: int) -> Path:
        return self.root / f"gpu_{gpu}.log"

    def _start(self, server: GpuServer, job: Job) -> None:
        gpu = server.gpu.index
        env, command = menu.build_runs(replace(self.settings, models=[job.model], windows=job.windows))[0]
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.log(gpu), "a") as log:
            process = subprocess.Popen(
                command, cwd=menu.PROJECT_ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, **env, **server.environment, "RUN_GPU": str(gpu), "RUN_POSITION": f"job {job.number} of {self.total}"})
        self.active[gpu] = job, process, time.time()

    def step(self) -> bool:
        """Collect finished jobs and fill free GPUs. Returns whether there is still work."""
        left_out = run_queue.skipped()  # Can change during the run
        for server in self.servers:
            gpu = server.gpu.index
            if gpu in self.active:
                job, process, _ = self.active[gpu]
                code = process.poll()
                if code is not None:
                    del self.active[gpu]
                    if code == 130:  # Stopped from another terminal
                        raise KeyboardInterrupt
                    (self.failed if code else self.finished).append(job)
            following = next((job for job in self.waiting if job.model not in left_out), None)
            if gpu not in self.active and not following:
                server.stop()  # Free the memory for other programs
                continue
            if server.process is None:  # Nothing was left for this GPU, until a model came back
                server.start()
                server.wait()
            elif server.process.poll() is not None:
                server.start()  # The experiment tries again by itself after a crash
            if gpu not in self.active and following:
                self.waiting.remove(following)
                run_queue.mark_started(following.model)
                self._start(server, following)
        found = [read_state(path.parent) for path in self.root.glob("ws*/*/.live.json")]
        self.states = {gpu: state for gpu, (_, _, started) in self.active.items() for state in found
                       if state.get("gpu") == str(gpu) and state.get("started", 0) >= started}
        return bool(self.active or any(job.model not in left_out for job in self.waiting))

    def draw(self) -> Group:
        parts: list[Any] = []
        for server in self.servers:
            gpu = server.gpu.index
            if gpu in self.active:
                job, _, started = self.active[gpu]
                model, sizes = job.model, ", ".join(map(str, job.windows))
                parts.append(run_panel(self.states.get(gpu) or {
                    "gpu": gpu, "model": model, "window_size": sizes, "thinking": self.settings.thinking, "started": started,
                    "time_left": "starting; loading the data and the model", "position": f"job {job.number} of {self.total}"}))
            else:
                parts.append(Text(f" GPU {gpu}: free, nothing is waiting", "dim"))
        lines = Text()
        left_out = run_queue.skipped()
        for name, jobs, style in (("Waiting", [job for job in self.waiting if job.model not in left_out], ""),
                                  ("Left out here", [job for job in self.waiting if job.model in left_out], "dim"),
                                  ("Finished", self.finished, "green"), ("Did not finish", self.failed, "red")):
            if jobs:
                lines.append(f" {name:<15}", "dim").append("; ".join(job.label for job in jobs) + "\n", style)
        usage = self.monitor.panel()
        return Group(*parts, *([usage] if usage else []), lines, self.keys.line())

    def run(self) -> int:
        self.monitor.start()
        try:
            with self.keys, Live(get_renderable=self.draw, console=console, screen=console.is_terminal, refresh_per_second=5):
                while self.step():
                    time.sleep(0.5)
        except KeyboardInterrupt:
            self._stop()
            return 130
        finally:
            self.monitor.stop()
        return 1 if self.failed else 0

    def _stop(self) -> None:
        """Ctrl+C reaches the runs too, so normally they only need a moment to save."""
        with working("Stopping; finished buildings are saved", console):
            for wait, number in ((20, signal.SIGTERM), (5, signal.SIGKILL)):
                end = time.monotonic() + wait
                while any(process.poll() is None for _, process, _ in self.active.values()) and time.monotonic() < end:
                    time.sleep(0.2)
                for _, process, _ in self.active.values():
                    if process.poll() is None:
                        process.send_signal(number)


def download(models: list[str], host: str) -> None:
    """Download every missing model before the first run, so that a problem is seen now and not hours later."""
    from energy_anomaly_detection.models.ollama_models import model_is_available
    from energy_anomaly_detection.models.ollama_version import update_if_too_old

    for model in models:
        update_if_too_old(model, f"http://{host}/api")
    try:
        installed = [model["name"] for model in requests.get(f"http://{host}/api/tags", timeout=5).json()["models"]]
    except (requests.RequestException, ValueError, KeyError):
        installed = []
    for model in models:
        if not model_is_available(model, installed):
            console.print(f"Downloading [bold]{model}[/bold]")
            if subprocess.run(["ollama", "pull", model], env={**os.environ, "OLLAMA_HOST": host}, check=False).returncode:
                console.print(f"[red]✗ {model} could not be downloaded.[/red] It is tried again when its turn comes.")


def service_address() -> str:
    return os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").removeprefix("http://")


def run_on_gpus(settings: Settings, gpus: list[Gpu]) -> tuple[int, list[str], list[str], list[str]]:
    """Run the models on ``gpus``. Returns an exit code, models that failed, models left for all GPUs together, and models left out."""
    from energy_anomaly_detection import cleanup
    from energy_anomaly_detection.models.ollama_models import model_is_available

    service = menu.installed_models()  # None when no Ollama server runs yet
    if service is not None:
        download(run_queue.staying(settings.models), service_address())
        cleanup.free_gpu(settings.models)
    servers = [GpuServer(gpu, _model_folder(settings.models)) for gpu in gpus]
    try:
        for server in servers:
            server.start()
        with working(f"Starting Ollama on {len(servers)} GPUs", console):
            ready = [server.wait() for server in servers]
        if not all(ready):
            console.print("[yellow]Ollama did not start on every GPU, so the models run one after another.[/yellow]")
            return 0, [], settings.models, []
        if service is None:
            download(run_queue.staying(settings.models), servers[0].environment["OLLAMA_HOST"])
        seen = servers[0].models() or []
        jobs, large = plan_jobs(settings, gpus, menu.model_sizes(), run_queue.skipped())
        hidden = {job.model for job in jobs if not model_is_available(job.model, seen)}
        jobs = [job for job in jobs if job.model not in hidden]
        away = hidden & run_queue.skipped()  # Not downloaded, because it does not run here
        later = [model for model in settings.models if model in (hidden | {job.model for job in large}) - away]
        if later:
            console.print(f"[yellow]Run afterwards, not on a single GPU: {', '.join(later)}[/yellow]")
        queue = Queue(settings, servers, jobs)
        code = queue.run()
        for job in queue.failed:
            console.print(f"[red]✗ {job.label} did not finish.[/red]")
        if queue.failed:
            logs = ", ".join(menu.short_path(queue.log(gpu.index)) for gpu in gpus)
            console.print(f"  Details: {logs}")
        return code, list(dict.fromkeys(job.model for job in queue.failed)), later, [
            model for model in settings.models if model in away | {job.model for job in queue.waiting}]
    except KeyboardInterrupt:
        return 130, [], [], []
    finally:
        with working("Closing the Ollama servers of this run", console):
            for server in servers:
                server.stop()

"""Live usage, memory, temperature and power of every NVIDIA GPU."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import shutil
import subprocess
import threading
from collections import defaultdict, deque
from dataclasses import dataclass

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

WARM, HOT = 80, 88  # Degrees Celsius; most cards slow down from about 85 to 90
HISTORY = 60
LEVELS = "▁▂▃▄▅▆▇█"


@dataclass(frozen=True)
class Usage:
    index: int
    name: str
    busy: float | None
    memory: float | None  # GB, like the total
    total: float | None
    heat: float | None
    power: float | None  # Watts, like the limit
    limit: float | None


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None  # Some cards do not report everything


def read_usage() -> list[Usage]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 8 and parts[0].isdecimal():
            busy, memory, total, heat, power, limit = map(_number, parts[2:])
            found.append(Usage(int(parts[0]), parts[1].removeprefix("NVIDIA ").removeprefix("GeForce "), busy,
                               memory and memory / 1024, total and total / 1024, heat, power, limit))
    return found


def _heat(gpu: Usage) -> Text:
    if gpu.heat is None:
        return Text("-", "dim")
    return Text(f"{gpu.heat:.0f}°C", "bold red" if gpu.heat >= HOT else "yellow" if gpu.heat >= WARM else "green")


def _power(gpu: Usage) -> str:
    return "-" if gpu.power is None else f"{gpu.power:.0f}/{gpu.limit:.0f} W" if gpu.limit else f"{gpu.power:.0f} W"


def _memory(gpu: Usage) -> str:
    return "-" if gpu.memory is None or not gpu.total else f"{gpu.memory:.0f}/{gpu.total:.0f} GB"


def _bar(value: float | None, total: float | None, style: str) -> ProgressBar:
    return ProgressBar(total=total or 1, completed=min(value or 0, total or 1), complete_style=style, finished_style=style)


class GpuMonitor:
    """Remember recent readings and draw them. ``start`` reads by itself in the background."""

    def __init__(self) -> None:
        self.gpus: list[Usage] = []
        self.history: dict[int, deque[float]] = defaultdict(lambda: deque(maxlen=HISTORY))
        self.ready = False
        self._closed = threading.Event()

    def read(self) -> None:
        self.gpus = read_usage()
        for gpu in self.gpus:
            self.history[gpu.index].append(gpu.busy or 0)
        self.ready = True

    def start(self, seconds: float = 2) -> None:
        def keep_reading() -> None:
            while not self._closed.is_set():
                self.read()
                self._closed.wait(seconds)

        threading.Thread(target=keep_reading, daemon=True).start()

    def stop(self) -> None:
        self._closed.set()

    def _trend(self, gpu: Usage, width: int) -> Text:
        values = list(self.history[gpu.index])[-width:]
        return Text("".join(LEVELS[min(7, int(value / 100 * 8))] for value in values), "cyan", no_wrap=True)

    def panel(self, detailed: bool = False) -> Panel | None:
        """Draw one line per GPU, or bars and the recent usage. Returns None when there is nothing to show."""
        if not self.gpus:
            return None
        if detailed:
            parts: list = []
            for gpu in self.gpus:
                title = Table.grid(expand=True)
                title.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
                title.add_column(justify="right", no_wrap=True)
                title.add_row(Text(f"GPU {gpu.index}  {gpu.name}", "bold"), Text.assemble(_heat(gpu), f"  {_power(gpu)}"))
                bars = Table.grid(padding=(0, 1), expand=True)
                bars.add_column(style="dim", no_wrap=True, min_width=6)
                bars.add_column(ratio=1)
                bars.add_column(justify="right", no_wrap=True, min_width=8)
                bars.add_row("Busy", _bar(gpu.busy, 100, "cyan"), "-" if gpu.busy is None else f"{gpu.busy:.0f}%")
                bars.add_row("Memory", _bar(gpu.memory, gpu.total, "magenta"), _memory(gpu))
                bars.add_row("Recent", self._trend(gpu, 28), "")
                parts += [title, bars]
            content = Group(*parts)
        else:
            content = Table.grid(padding=(0, 2), expand=True)
            content.add_column(no_wrap=True)
            content.add_column(no_wrap=True, overflow="ellipsis", ratio=2)
            content.add_column(ratio=2)
            for _ in range(4):
                content.add_column(justify="right", no_wrap=True)
            for gpu in self.gpus:
                content.add_row(f"GPU {gpu.index}", gpu.name, _bar(gpu.busy, 100, "cyan"),
                                "-" if gpu.busy is None else f"{gpu.busy:.0f}%", _memory(gpu), _heat(gpu), _power(gpu))
        return Panel(content, title=Text("GPUs" if len(self.gpus) > 1 else "GPU", "bold"), title_align="left",
                     border_style="magenta", box=box.ROUNDED, padding=(0, 1))

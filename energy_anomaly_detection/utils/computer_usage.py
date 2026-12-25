"""Live usage, memory and temperature of every NVIDIA GPU and of the CPU."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import shutil
import subprocess
import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from rich import box
from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from energy_anomaly_detection.utils import cpu_guard

WARM, HOT = 80, 88  # Degrees Celsius; most cards slow down from about 85 to 90
CPU_WARM, CPU_HOT = 85, 95
HISTORY = 150
LEVELS = "▁▂▃▄▅▆▇█"


@dataclass(frozen=True)
class CpuUsage:
    name: str
    busy: float
    cores: tuple[float | None, ...]  # Usage of each physical core; None for a faulty core that is not used
    memory: float | None
    total: float | None
    heat: float | None
    small: tuple[float | None, ...] = ()  # Efficiency cores, which some Intel CPUs have beside the fast ones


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


def _read_text(path: str | Path) -> str:
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def _cpu_name() -> str:
    names = [line.split(":", 1)[1] for line in _read_text("/proc/cpuinfo").splitlines() if line.startswith("model name")]
    name = names[0].replace("(R)", "").replace("(TM)", "").replace(" CPU", "").split("@")[0] if names else ""
    words = [word for word in name.split() if word not in ("Intel", "AMD", "Gen", "Processor") and not word.endswith(("th", "-Core"))]
    return " ".join(words) or "CPU"


def _cpu_heat() -> float | None:
    for folder in Path("/sys/class/hwmon").glob("hwmon*"):
        if _read_text(folder / "name").strip() in ("coretemp", "k10temp", "zenpower"):
            heat = _number(_read_text(folder / "temp1_input"))
            return heat and heat / 1000
    return None


class CpuReader:
    """Measure how busy each core was since the last reading."""

    def __init__(self) -> None:
        self._name = _cpu_name()
        self._before: dict[str, tuple[int, int]] = {}
        self._cores: dict[int, frozenset[int]] = {}
        try:
            self._small = cpu_guard.parse_cpus(_read_text("/sys/devices/cpu_atom/cpus"))
        except ValueError:
            self._small = set()

    def read(self) -> CpuUsage | None:
        busy: dict[str, float] = {}
        for line in _read_text("/proc/stat").splitlines():
            name, *numbers = line.split()
            if not name.startswith("cpu"):
                break
            ticks = [int(number) for number in numbers[:8]]
            total, idle = sum(ticks), ticks[3] + ticks[4]
            total_before, idle_before = self._before.get(name, (total, idle))
            self._before[name] = total, idle
            passed = total - total_before
            busy[name] = min(100, max(0, 100 * (1 - (idle - idle_before) / passed))) if passed > 0 else 0
        if "cpu" not in busy:
            return None
        bad = cpu_guard.bad_cpus()
        cores: dict[int, float | None] = {}
        for name, value in busy.items():
            if name != "cpu":
                number = int(name[3:])
                if number not in self._cores:
                    self._cores[number] = cpu_guard.same_core(number)
                first = min(self._cores[number])
                cores[first] = None if number in bad else max(value, cores.get(first) or 0)
        sizes = dict(line.split(":", 1) for line in _read_text("/proc/meminfo").splitlines() if ":" in line)
        try:
            total_gb, free_gb = (int(sizes[key].split()[0]) / 1024 ** 2 for key in ("MemTotal", "MemAvailable"))
            memory = total_gb - free_gb
        except (KeyError, ValueError, IndexError):
            memory = total_gb = None
        fast, small = (tuple(cores[first] for first in sorted(cores) if (first in self._small) is kind) for kind in (False, True))
        return CpuUsage(self._name, busy["cpu"], fast or small, memory, total_gb, _cpu_heat(), small if fast else ())


def _heat(heat: float | None, warm: float = WARM, hot: float = HOT) -> Text:
    if heat is None:
        return Text("-", "dim")
    return Text(f"{heat:.0f}°C", "bold red" if heat >= hot else "yellow" if heat >= warm else "green")


def _power(gpu: Usage) -> str:
    return "-" if gpu.power is None else f"{gpu.power:.0f}/{gpu.limit:.0f} W" if gpu.limit else f"{gpu.power:.0f} W"


def _memory(item: Usage | CpuUsage) -> str:
    return "-" if item.memory is None or not item.total else f"{item.memory:.0f}/{item.total:.0f} GB"


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}%"


def _bar(value: float | None, total: float | None, style: str) -> ProgressBar:
    return ProgressBar(total=total or 1, completed=min(value or 0, total or 1), complete_style=style, finished_style=style)


def _level(value: float) -> str:
    return LEVELS[min(7, int(value / 100 * 8))]


class Trend:
    """Draw recent usage over the full width, with the newest reading on the right."""

    def __init__(self, values: Iterable[float], style: str):
        self.values, self.style = list(values), style

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        width = options.max_width
        shown = "".join(map(_level, self.values[-width:]))
        yield Text.assemble(("·" * (width - len(shown)), "dim"), (shown, self.style), no_wrap=True, end="")


def _marks(cores: Iterable[float | None]) -> Text:
    """One mark per physical core; × is a faulty core that is not used."""
    text = Text(overflow="fold")
    for value in cores:
        text.append("×" if value is None else _level(value), "bold red" if value is None else "green")
    return text


def _switched_off(cores: tuple[float | None, ...]) -> Text:
    off = cores.count(None)
    return Text(f"{off} off", "red") if off else Text(f"{len(cores)} core{'s' * (len(cores) != 1)}", "dim")


def _core_rows(cpu: CpuUsage) -> list[tuple[str, Text, Text]]:
    kinds = (("Fast", cpu.cores), ("Small", cpu.small)) if cpu.small else (("Cores", cpu.cores),)
    return [(name, _marks(cores), _switched_off(cores)) for name, cores in kinds]


def count_lines(console: Console, width: int, *parts: RenderableType) -> int:
    options = console.options.update(width=width, height=None)
    return sum(len(console.render_lines(part, options)) for part in parts)


class ComputerMonitor:
    """Remember recent readings and draw them. ``start`` reads by itself in the background."""

    def __init__(self) -> None:
        self.gpus: list[Usage] = []
        self.cpu: CpuUsage | None = None
        self._cpu_reader = CpuReader()
        self.history: dict[int | str, deque[float]] = defaultdict(lambda: deque(maxlen=HISTORY))
        self.ready = False
        self._closed = threading.Event()

    def read(self) -> None:
        self.gpus = read_usage()
        for gpu in self.gpus:
            self.history[gpu.index].append(gpu.busy or 0)
        self.cpu = self._cpu_reader.read()
        if self.cpu:
            self.history["cpu"].append(self.cpu.busy)
        self.ready = True

    def start(self, seconds: float = 2) -> None:
        def keep_reading() -> None:
            while not self._closed.is_set():
                self.read()
                self._closed.wait(seconds)

        threading.Thread(target=keep_reading, daemon=True).start()

    def stop(self) -> None:
        self._closed.set()

    def panel(self, detailed: bool = False, cores: bool = False) -> Panel | None:
        """Draw one line per GPU and one for the CPU, with its cores if asked, or more about each.

        Returns None when there is nothing to show.
        """
        if not self.gpus and not self.cpu:
            return None
        if detailed:
            parts: list = []
            for gpu in self.gpus:
                parts += self._details(f"GPU {gpu.index}  {gpu.name}", Text.assemble(_heat(gpu.heat), f"  {_power(gpu)}"),
                                       gpu, self.history[gpu.index], "cyan")
            if self.cpu:
                parts += self._details(f"CPU  {self.cpu.name}", _heat(self.cpu.heat, CPU_WARM, CPU_HOT), self.cpu,
                                       self.history["cpu"], "green", *_core_rows(self.cpu))
            content = Group(*parts)
        else:
            content = Table.grid(padding=(0, 2), expand=True)
            content.add_column(no_wrap=True)
            content.add_column(no_wrap=True, overflow="ellipsis", ratio=2)
            content.add_column(ratio=2)
            for _ in range(4):
                content.add_column(justify="right", no_wrap=True)
            for gpu in self.gpus:
                content.add_row(f"GPU {gpu.index}", gpu.name, Trend(self.history[gpu.index], "cyan"),
                                _percent(gpu.busy), _memory(gpu), _heat(gpu.heat), _power(gpu))
            if self.cpu:
                content.add_row("CPU", self.cpu.name, Trend(self.history["cpu"], "green"), _percent(self.cpu.busy),
                                _memory(self.cpu), _heat(self.cpu.heat, CPU_WARM, CPU_HOT), _switched_off(self.cpu.cores + self.cpu.small))
                if cores:
                    rows = Table.grid(padding=(0, 2), expand=True)
                    rows.add_column(style="dim", no_wrap=True, min_width=5)
                    rows.add_column(ratio=1)
                    rows.add_column(justify="right", no_wrap=True)
                    for row in _core_rows(self.cpu):
                        rows.add_row(*row)
                    content = Group(content, rows)
        names = [*(["GPUs" if len(self.gpus) > 1 else "GPU"] if self.gpus else []), *(["CPU"] if self.cpu else [])]
        return Panel(content, title=Text(" and ".join(names), "bold"), title_align="left",
                     border_style="magenta", box=box.ROUNDED, padding=(0, 1))

    @staticmethod
    def _details(name: str, facts: Text, item: Usage | CpuUsage, history: Iterable[float], style: str, *more: tuple) -> list:
        title = Table.grid(expand=True)
        title.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
        title.add_column(justify="right", no_wrap=True)
        title.add_row(Text(name, "bold"), facts)
        rows = Table.grid(padding=(0, 1), expand=True)
        rows.add_column(style="dim", no_wrap=True, min_width=6)
        rows.add_column(ratio=1)
        rows.add_column(justify="right", no_wrap=True, min_width=9)
        rows.add_row("Usage", Trend(history, style), _percent(item.busy))
        rows.add_row("Memory", _bar(item.memory, item.total, "magenta"), _memory(item))
        for row in more:
            rows.add_row(*row)
        return [title, rows]

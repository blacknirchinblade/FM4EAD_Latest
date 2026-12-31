"""Find faulty CPU cores, keep this project off them, and end programs that hang while starting."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import IO, Callable, Iterable, Sequence

from energy_anomaly_detection.utils.busy import working

SYSTEM_CPUS = Path("/sys/devices/system/cpu")
# Tries for each core. Weak cores mostly fail alone at the highest speed, so the fastest are tried more often
TRIES, FAST_TRIES = 6, 30
TOGETHER = 4  # All CPUs at once take about as long as this many single tries
TRY_SECONDS = 20  # A try normally takes under a second; a faulty core can also hang
START_SECONDS = 180
NOT_ALLOWED = 77
STARTED_FILE = "ENERGY_STARTED_FILE"
TESTED = "ENERGY_CPU_TESTED"  # Set for everything that belongs to one start, so it is tested once
# Loads the same libraries as an experiment, then calculates; every correct core prints the same text
WORK = f"""
import os, sys, hashlib
try:
    os.sched_setaffinity(0, {{int(sys.argv[1])}})
except OSError:
    sys.exit({NOT_ALLOWED})
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy, sklearn.metrics
numbers = [(i * 7919) % 10007 for i in range(60000)]
words = sorted(str(n) for n in numbers)
total = 0
for i, n in enumerate(numbers):
    total = (total * 31 + n * i) % 1000000007
grid = numpy.arange(90000, dtype=numpy.int64).reshape(300, 300) % 97
print(hashlib.sha256(repr((total, words[::97], int((grid @ grid).sum()))).encode()).hexdigest())
"""


# CPU numbers

def parse_cpus(text: str) -> set[int]:
    """Read a list such as "0-3,8" or "0-3 8"."""
    cpus: set[int] = set()
    for part in re.split(r"[,\s]+", text.strip()):
        if part:
            first, _, last = part.partition("-")
            cpus |= set(range(int(first), int(last or first) + 1))
    return cpus


def format_cpus(cpus: Iterable[int]) -> str:
    ranges: list[list[int]] = []
    for cpu in sorted(cpus):
        if ranges and cpu == ranges[-1][1] + 1:
            ranges[-1][1] = cpu
        else:
            ranges.append([cpu, cpu])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)


def _read_cpus(path: Path, otherwise: set[int]) -> set[int]:
    try:
        return parse_cpus(path.read_text()) or otherwise
    except (OSError, ValueError):
        return otherwise


def all_cpus() -> set[int]:
    return _read_cpus(SYSTEM_CPUS / "online", os.sched_getaffinity(0))


def same_core(cpu: int) -> frozenset[int]:
    """Return every CPU number of one physical core."""
    return frozenset(_read_cpus(SYSTEM_CPUS / f"cpu{cpu}" / "topology" / "thread_siblings_list", {cpu}))


def _speed(cpu: int) -> int:
    try:
        return int((SYSTEM_CPUS / f"cpu{cpu}" / "cpufreq" / "cpuinfo_max_freq").read_text())
    except (OSError, ValueError):
        return 0


# What is known about this computer. Kept outside the project, so that a new copy knows it too.

def state_folder() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "energy-anomaly"


def read_state() -> dict:
    try:
        state = json.loads((state_folder() / "cpu_check.json").read_text())
        return {**state, "bad": [int(cpu) for cpu in state.get("bad", [])]}
    except (OSError, ValueError, TypeError, AttributeError):
        return {"bad": []}


def _replace(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(f"{path.name}.{os.getpid()}")
    new.write_text(text)
    new.replace(path)


def save_state(**changes) -> None:
    state = {**read_state(), **changes}
    _replace(state_folder() / "cpu_check.json", json.dumps(state))
    # start.sh reads this list before it starts Python
    _replace(state_folder() / "good_cpus", format_cpus(all_cpus() - set(state["bad"])) if state["bad"] else "")


def bad_cpus() -> set[int]:
    return set(read_state()["bad"])


def apply_limit() -> set[int]:
    """Keep this program, and all it starts, off the faulty cores. Returns the CPUs it avoids."""
    bad = bad_cpus()
    if not bad or os.environ.get("ENERGY_ALL_CPUS") or not hasattr(os, "sched_setaffinity"):
        return set()
    now = os.sched_getaffinity(0)
    if now & bad and now - bad:
        os.sched_setaffinity(0, now - bad)
    return bad


def forget() -> None:
    """Use every core again until the next test."""
    save_state(bad=[], time=0)
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, all_cpus())


# Finding faulty cores

def _try_cpu(cpu: int) -> str | None:
    """Return what the CPU calculated, None if it may not be used here, or a description of the failure."""
    try:
        result = subprocess.run([sys.executable, "-c", WORK, str(cpu)], capture_output=True, text=True, timeout=TRY_SECONDS)
    except subprocess.TimeoutExpired:
        return f"CPU {cpu} hung"
    if result.returncode == NOT_ALLOWED:
        return None
    return result.stdout.strip() if result.returncode == 0 else f"CPU {cpu} crashed"


def _failed(outputs: list[tuple[frozenset[int], str | None]]) -> set[frozenset[int]]:
    """Return the cores that crashed or calculated something else than most."""
    known = [(core, output) for core, output in outputs if output is not None]
    common = Counter(output for _, output in known).most_common(1)
    return {core for core, output in known if output != common[0][0] or output.startswith("CPU ")}


def check(show: Callable[[str], None] = lambda text: None,
          progress: Callable[[int, int], None] = lambda done, total: None,
          show_cores: Callable[[list[str]], None] = lambda colours: None) -> tuple[set[int], bool]:
    """Test every core and save the outcome. Returns the CPUs to avoid and whether enough good ones remain.

    Only a core that fails now is avoided. One that failed before and passes is used again, but it gets as many
    tries as the fastest cores, because its fault may be rare. ``show`` gets what is tested now and
    ``progress`` how many tries are done. ``show_cores`` gets a colour for every core: green when it passed so
    far, red when it failed, cyan while it is tested and dim before that.
    """
    known = bad_cpus()
    cores = sorted({same_core(cpu) for cpu in all_cpus()}, key=min)
    top = max((_speed(min(core)) for core in cores), default=0)
    fast = [core for core in cores if _speed(min(core)) == top]
    if len(fast) * 2 > len(cores):
        fast = []  # All cores are alike
    tries = [FAST_TRIES if core in fast or core & known else TRIES for core in cores]
    total = sum(tries) + 2 * TOGETHER
    outputs: list[tuple[frozenset[int], str | None]] = []

    def colours(testing: frozenset[int] | None = None) -> list[str]:
        failed = _failed(outputs)
        tested = {core for core, output in outputs if output is not None}
        return ["red" if core in failed else "cyan" if core == testing else "green" if core in tested else "dim" for core in cores]

    for number, core in enumerate(cores, 1):
        show(f"Testing core {number} of {len(cores)} (CPU {format_cpus(core)})")
        show_cores(colours(core))
        for attempt in range(tries[number - 1]):
            progress(sum(tries[:number - 1]) + attempt, total)
            outputs.append((core, _try_cpu(sorted(core)[attempt % len(core)])))  # Both numbers of a core in turn
            if outputs[-1][1] is None or outputs[-1][1].startswith("CPU "):
                break
    cpus = sorted(cpu for core in cores for cpu in core)
    show(f"Testing all {len(cpus)} CPUs together")
    show_cores(colours())
    if cpus:
        with ThreadPoolExecutor(len(cpus)) as pool:
            for turn in range(2):
                progress(sum(tries) + turn * TOGETHER, total)
                outputs += zip(map(same_core, cpus), pool.map(_try_cpu, cpus))
    failed = _failed(outputs)
    if len(failed) * 2 > len(cores):  # Memory, settings or a broken installation, not single cores
        save_state(time=0)
        return known, False
    bad = {cpu for core in failed for cpu in core} & all_cpus()
    save_state(time=time.time(), bad=sorted(bad))
    if hasattr(os, "sched_setaffinity") and known - bad:
        os.sched_setaffinity(0, os.sched_getaffinity(0) | (known - bad))  # These work again
    apply_limit()
    return bad, True


def _check_and_show() -> tuple[set[int], bool]:
    with working("Testing the CPU") as status:
        return check(status.update, status.progress, status.show_parts)


def _wait_for_lock(lock: IO) -> None:
    """Wait while another run tests the CPU."""
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        with working("Another run is testing the CPU; waiting for it"):
            fcntl.flock(lock, fcntl.LOCK_EX)


def before_run() -> None:
    """Test every core before an experiment starts, unless the menu or script that started it already did."""
    if not hasattr(os, "sched_setaffinity") or os.environ.get("ENERGY_ALL_CPUS"):
        return
    state_folder().mkdir(parents=True, exist_ok=True)
    with open(state_folder() / ".lock", "w") as lock:
        _wait_for_lock(lock)
        if not os.environ.get(TESTED):
            print("Testing the CPU cores before the run, about 2 minutes.", flush=True)
            print(f"This computer has {describe_cpus()}.", flush=True)
            bad, enough = _check_and_show()
            if not enough:
                print("Errors on many CPU cores: results can be wrong. Check the memory, the BIOS and the installation.", flush=True)
            elif bad:
                print(f"CPU tested. {describe_bad(bad)}", flush=True)
            else:
                print("CPU tested: no faulty core found.", flush=True)
    apply_limit()


def describe_cpus() -> str:
    """Explain why there can be more CPU numbers than cores."""
    cpus = all_cpus()
    cores = len({same_core(cpu) for cpu in cpus})
    return f"{len(cpus)} CPUs" + (f" on {cores} cores, because some cores count as two CPUs" if cores < len(cpus) else "")


def describe_bad(bad: set[int]) -> str:
    """Name the cores that failed the test."""
    off = {same_core(cpu) for cpu in bad}
    total = {same_core(cpu) for cpu in all_cpus()}
    return f"{len(off)} of {len(total)} cores failed the test and are not used: CPUs {format_cpus(bad)}."


def after_crash() -> None:
    """Look for a faulty core after a suspicious crash, so that the next attempt avoids it."""
    if not hasattr(os, "sched_setaffinity") or os.environ.get("ENERGY_ALL_CPUS"):
        return
    state_folder().mkdir(parents=True, exist_ok=True)
    with open(state_folder() / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return  # A run on another GPU is testing now
        known = bad_cpus()
        print("This crash can come from a faulty CPU core. Testing the cores, which takes a minute or two.", flush=True)
        bad, enough = _check_and_show()
    if not enough:
        print("Errors on many CPU cores: check the memory (XMP or EXPO), the BIOS and the installation.", flush=True)
    elif bad - known:
        print(f"Faulty CPU cores found. From now on, CPUs {format_cpus(bad)} are not used.", flush=True)


# Starting programs

def _wait_for_start(process: subprocess.Popen, started: Path) -> bool:
    """Show that the program is loading. Returns whether it started; if not, it ended or hangs."""
    end = time.monotonic() + START_SECONDS
    with working("Loading the program"):
        while not started.exists() and process.poll() is None and time.monotonic() < end:
            time.sleep(0.02)
    loaded = started.exists()
    started.unlink(missing_ok=True)  # The program waits for this, so that both never write at the same time
    return loaded


def run_watched(command: Sequence[str], **options) -> int:
    """Run an experiment script. End it if it hangs while starting, and look for the cause of a crash.

    The script calls ``mark_started`` once its libraries are loaded. Later on, slow is normal.
    """
    state_folder().mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=state_folder()) as folder:
        started = Path(folder) / "started"
        environment = {**(options.pop("env", None) or os.environ), STARTED_FILE: str(started)}
        with subprocess.Popen(command, env=environment, **options) as process:
            try:
                loaded = _wait_for_start(process, started)
                if not loaded and process.poll() is None:
                    print(f"The program hung while starting ({START_SECONDS} s), so it was ended.", flush=True)
                    process.kill()
                code = process.wait()
            except BaseException:
                process.kill()
                raise
        if code < 0 or (code not in (0, 2, 130) and not loaded):
            after_crash()
    return code


def mark_started() -> None:
    if path := os.environ.pop(STARTED_FILE, None):
        try:
            Path(path).touch()
            end = time.monotonic() + 1
            while os.path.exists(path) and time.monotonic() < end:
                time.sleep(0.01)
        except OSError:
            pass

"""Name, lab and authors of the project, and the logo at the top of the menu."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import subprocess
from functools import lru_cache
from pathlib import Path

from rich import box
from rich.align import Align
from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

NAME = "FM4EAD"
FULL_NAME = "Framework 4 Energy Anomaly Detection"
LAB = "Edge Intelligence Lab, IISc"
AUTHORS = ("Ganesh Islavath", "Kajeeth Kumar", "Pandarasamy Arjunan")
PAPER = ("FM4EAD: Towards Training-Free Energy Anomaly Detection with Large Language Models "
         "and Time-Series Foundation Models")
GITHUB = "https://github.com/blacknirchinblade/FM4EAD_Latest"
LOGO = """\
███████╗███╗   ███╗██╗  ██╗███████╗ █████╗ ██████╗
██╔════╝████╗ ████║██║  ██║██╔════╝██╔══██╗██╔══██╗
█████╗  ██╔████╔██║███████║█████╗  ███████║██║  ██║
██╔══╝  ██║╚██╔╝██║╚════██║██╔══╝  ██╔══██║██║  ██║
██║     ██║ ╚═╝ ██║     ██║███████╗██║  ██║██████╔╝
╚═╝     ╚═╝     ╚═╝     ╚═╝╚══════╝╚═╝  ╚═╝╚═════╝"""
START, END = (34, 211, 238), (167, 139, 250)  # The logo goes from cyan to violet
DAY = (2, 2, 3, 5, 8, 9, 8, 6, 4, 3)  # Energy use over a day, in eighths of a line
ANOMALIES = {17: 16, 18: 14, 36: 0, 37: 0, 44: 15}  # Position in the curve and the wrong reading
BARS = " ▁▂▃▄▅▆▇█"


def _colour(column: int, width: int) -> str:
    return "#" + "".join(f"{round(a + (b - a) * column / max(1, width - 1)):02x}" for a, b in zip(START, END))


def _logo() -> list[Text]:
    """Draw the logo in a colour gradient, above an energy curve whose anomalies are red."""
    lines = LOGO.splitlines()
    width = max(map(len, lines))
    drawn = [Text.assemble(*((sign, _colour(column, width)) for column, sign in enumerate(line.ljust(width))), no_wrap=True) for line in lines]
    readings = [ANOMALIES.get(hour, DAY[hour % len(DAY)]) for hour in range(width)]
    for base in (8, 0):  # Two lines, the upper one first
        drawn.append(Text.assemble(*(
            ("▁" if not reading and not base else BARS[min(8, max(0, reading - base))],
             "bold red" if hour in ANOMALIES else "#3b82a0") for hour, reading in enumerate(readings)), no_wrap=True))
    return drawn


@lru_cache(maxsize=1)
def version() -> str:
    """Return the commit of this copy and its date, to see whether another computer has the same code."""
    try:
        return subprocess.run(["git", "log", "-1", "--date=format:%d %b %Y", "--format=%h, %cd"], text=True, timeout=5,
                              cwd=Path(__file__).parent, capture_output=True, check=True).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _facts(**rows: str) -> Table:
    facts = Table.grid(padding=(0, 2))
    facts.add_column(style="dim", no_wrap=True)
    facts.add_column(overflow="fold")
    for name, value in rows.items():
        facts.add_row(name, value)
    return facts


def _frame(*parts: RenderableType) -> Panel:
    return Panel(Group(*parts), border_style=_colour(1, 3), box=box.ROUNDED, padding=(0, 2))


def landing(console: Console, room: int) -> RenderableType:
    """Return the largest version that fits in ``room`` lines, from the logo with every fact to one line."""
    who = {"Lab": LAB, "Authors": ", ".join(AUTHORS)}
    few, every = _facts(**who), _facts(Paper=PAPER, **who, GitHub=GITHUB, Version=version())
    name, title = Text(FULL_NAME, "bold"), Text.assemble((NAME, "bold cyan"), (f"  {FULL_NAME}", "bold"))
    logo = _logo()
    centred = [Align.center(line) for line in (*logo, name)]
    beside = Table.grid(padding=(0, 4))
    beside.add_column(no_wrap=True)
    beside.add_column(ratio=1, vertical="middle")
    beside.add_row(Group(*logo), Group(name, Text(), every))
    versions = [(130, _frame(beside)), (60, _frame(*centred, Text(), every)), (60, _frame(*centred, few)),
                (0, _frame(title, every)), (0, _frame(title, few))]
    for width, shown in versions:
        if console.width >= width and len(console.render_lines(shown, console.options.update(height=None))) <= room:
            return shown
    title.no_wrap, title.overflow = True, "ellipsis"
    return title

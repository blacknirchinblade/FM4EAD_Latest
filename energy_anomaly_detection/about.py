"""Name, lab and authors of the project, and the logo at the top of the menu."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import subprocess
from functools import lru_cache
from pathlib import Path

from rich.console import Console, Group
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
COLOURS = ("bright_cyan", "bright_cyan", "cyan", "cyan", "blue", "blue")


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


def landing(console: Console, room: int) -> Group:
    """Return the largest version that fits in ``room`` lines, from the logo with every fact to one line."""
    title = Text.assemble((NAME, "bold cyan"), (f"  {FULL_NAME}", "bold"), no_wrap=True, overflow="ellipsis")
    who = {"Lab": LAB, "Authors": ", ".join(AUTHORS)}
    few, every = _facts(**who), _facts(Paper=PAPER, **who, GitHub=GITHUB, Version=version())
    logo = [Text(line, colour, no_wrap=True) for line, colour in zip(LOGO.splitlines(), COLOURS)]
    logo.append(Text(FULL_NAME, "bold"))
    for parts in ([*logo, every, Text()], [*logo, few, Text()], [title, every], [title, few]):
        shown = Group(*parts)
        fits_width = parts[0] is title or console.width > max(map(len, LOGO.splitlines()))
        if fits_width and len(console.render_lines(shown, console.options.update(height=None))) <= room:
            return shown
    return Group(title)

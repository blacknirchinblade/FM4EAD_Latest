"""Name, lab and authors of the project, and the logo at the top of the menu."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

from rich.console import Console, Group
from rich.table import Table
from rich.text import Text

NAME = "FM4EAD"
FULL_NAME = "Framework 4 Energy Anomaly Detection"
LAB = "Edge Intelligence Lab, IISc"
AUTHORS = ("Ganesh Islavath", "Kajeeth", "Pandarasamy Arjunan")
LOGO = """\
███████╗███╗   ███╗██╗  ██╗███████╗ █████╗ ██████╗
██╔════╝████╗ ████║██║  ██║██╔════╝██╔══██╗██╔══██╗
█████╗  ██╔████╔██║███████║█████╗  ███████║██║  ██║
██╔══╝  ██║╚██╔╝██║╚════██║██╔══╝  ██╔══██║██║  ██║
██║     ██║ ╚═╝ ██║     ██║███████╗██║  ██║██████╔╝
╚═╝     ╚═╝     ╚═╝     ╚═╝╚══════╝╚═╝  ╚═╝╚═════╝"""
COLOURS = ("bright_cyan", "bright_cyan", "cyan", "cyan", "blue", "blue")


def landing(console: Console, room: int) -> Group:
    """Return the largest version that fits in ``room`` lines: the logo, three lines of text or one line."""
    title = Text.assemble((NAME, "bold cyan"), (f"  {FULL_NAME}", "bold"), no_wrap=True, overflow="ellipsis")
    facts = Table.grid(padding=(0, 2))
    facts.add_column(style="dim", no_wrap=True)
    facts.add_column(overflow="fold")
    facts.add_row("Lab", LAB)
    facts.add_row("Authors", ", ".join(AUTHORS))
    logo = [Text(line, colour, no_wrap=True) for line, colour in zip(LOGO.splitlines(), COLOURS)]
    for parts in ([*logo, Text(FULL_NAME, "bold"), facts, Text()], [title, facts]):
        shown = Group(*parts)
        fits_width = parts[0] is title or console.width > max(map(len, LOGO.splitlines()))
        if fits_width and len(console.render_lines(shown, console.options.update(height=None))) <= room:
            return shown
    return Group(title)

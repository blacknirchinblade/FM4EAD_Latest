"""The colours of the terminal screens. Each one has a single meaning everywhere.

They belong to the logo and can be read on a dark and on a light background. The names used in the
code, such as ``cyan``, get these exact colours, because every terminal has its own idea of cyan.
"""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

from typing import Any

import rich.console
from rich.theme import Theme

ACCENT = "#0891b2"  # Chosen, active or running
ACCENT_DARK, ACCENT_LIGHT = "#0e7490", "#22b8d6"  # The two ends of a bar
VALUE = "#8b5cf6"   # Your own settings and nothing else
GOOD = "#16a34a"    # Finished, or the best score
WARNING = "#d97706"  # Needs a look: stopped, waiting for you, time left
BAD = "#ef4444"     # Failed or missing
QUIET = "#7c8798"   # Explanations, names of facts and plain borders

_NAMES = {"cyan": ACCENT, "magenta": VALUE, "green": GOOD, "yellow": WARNING, "red": BAD, "blue": QUIET, "dim": QUIET}
THEME = Theme({f"{weight}{name}": f"{weight}{colour}" for name, colour in _NAMES.items() for weight in ("", "bold ")})


def Console(**options: Any) -> rich.console.Console:  # noqa: N802, used in place of the class
    """Return a Rich console that draws with this palette."""
    return rich.console.Console(theme=THEME, **options)

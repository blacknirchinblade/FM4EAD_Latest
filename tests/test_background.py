"""The background of the tmux session that ./start.sh opens."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not shutil.which("tmux"), reason="tmux is not installed")
@pytest.mark.parametrize("chosen, style", [("", "fg=#e2e8f0,bg=#0b1220"), ("terminal", "default")])
def test_the_session_is_navy_unless_the_terminal_colours_are_wanted(tmp_path, chosen, style):
    environment = {**os.environ, "ENERGY_BACKGROUND": chosen, "TMUX_TMPDIR": str(tmp_path)}
    environment.pop("TMUX", None)
    tmux = ["tmux", "-L", "background", "-f", str(ROOT / "scripts" / "tmux.conf")]
    try:
        subprocess.run([*tmux, "new-session", "-d", "sleep 20"], env=environment, check=True)
        for _ in range(50):  # The condition in the settings is checked in the background
            shown = subprocess.run([*tmux, "show-options", "-gwv", "window-style"], env=environment, capture_output=True, text=True).stdout.strip()
            if shown == style:
                break
        assert shown == style
    finally:
        subprocess.run([*tmux, "kill-server"], env=environment, capture_output=True)

"""Update Ollama when the installed version is too old for a model."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Optional, Tuple

import requests

from energy_anomaly_detection.utils.busy import working

LATEST = "https://api.github.com/repos/ollama/ollama/releases/latest"
SETUP = Path(__file__).resolve().parents[2] / "scripts" / "setup.sh"


def _numbers(version: str) -> Tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version)[:3])


def server_version(api: str) -> str:
    """Return the version of the Ollama server at ``api``, such as http://localhost:11434/api, or an empty text."""
    try:
        return requests.get(f"{api}/version", timeout=5).json()["version"]
    except (requests.RequestException, ValueError, KeyError):
        return ""


def newer_version() -> Optional[Tuple[str, str]]:
    """Return the installed and the latest version when a newer one exists. None also without Ollama or internet."""
    try:
        shown = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=5).stdout
        installed = re.findall(r"\d+\.\d+\.\d+", shown)[-1]
        latest = requests.get(LATEST, timeout=5).json()["tag_name"].lstrip("v")
    except (OSError, subprocess.SubprocessError, IndexError, requests.RequestException, ValueError, KeyError, AttributeError):
        return None
    return (installed, latest) if _numbers(latest) > _numbers(installed) else None


def is_too_old(model: str, api: str) -> bool:
    """Tell if ``model`` needs a newer Ollama. False when that cannot be found out."""
    try:
        shown = requests.post(f"{api}/show", json={"model": model}, timeout=30)
        if shown.ok:
            needed, running = shown.json().get("requires") or "", server_version(api)
            return bool(needed and running) and _numbers(running) < _numbers(needed)
        # Not installed: the reply to a download begins with the reason why it is refused
        with requests.post(f"{api}/pull", json={"model": model}, stream=True, timeout=60) as reply:
            for line in reply.iter_lines():
                message = json.loads(line)
                if "error" in message:
                    return "newer version of ollama" in message["error"].lower()
                if "digest" in message:  # The download was accepted; leaving the block stops it
                    return False
    except (requests.RequestException, ValueError):
        pass
    return False


def update_if_too_old(model: str, api: str) -> bool:
    """Install the current Ollama if ``model`` needs it. Returns False only when an update was needed and failed."""
    with working(f"Checking that Ollama can run {model}"):
        too_old = is_too_old(model, api)
        before = server_version(api) if too_old else ""
    if not too_old:
        return True
    print(f"{model} needs a newer Ollama than {before or 'the installed one'}. Updating Ollama.", flush=True)
    if subprocess.run(["bash", str(SETUP), "--update-ollama"]).returncode:
        return False
    with working("Waiting for the new Ollama to start"):
        for _ in range(30):  # The installer restarts the service
            if server_version(api) not in ("", before):
                return not is_too_old(model, api)
            time.sleep(1)
    print("Ollama was updated, but the running server is still the old one. Restart it, then start again.", flush=True)
    return False

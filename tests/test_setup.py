"""Checks for scripts/setup.sh with stand-ins for uv, Ollama and downloads."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import fcntl
import os
import shutil
import subprocess
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def computer(tmp_path):
    """Create a project copy whose tools only record how they were called."""
    project, tools = tmp_path / "project", tmp_path / "bin"
    shutil.copytree(PROJECT_ROOT / "scripts", project / "scripts")
    tools.mkdir()
    calls = tmp_path / "calls"

    def tool(name, body=""):
        path = tools / name
        path.write_text(f'#!/bin/bash\necho "{name} $*" >> "{calls}"\n{body}\n')
        path.chmod(0o755)

    def run(*arguments):
        calls.unlink(missing_ok=True)
        result = subprocess.run(
            ["bash", str(project / "scripts" / "setup.sh"), *arguments], stdin=subprocess.DEVNULL,
            env={"PATH": f"{tools}:/usr/bin:/bin", "HOME": str(tmp_path), "ENERGY_OLLAMA_HOME": str(tmp_path / "ollama")}, capture_output=True, text=True, timeout=60)
        return result, calls.read_text() if calls.exists() else ""

    for name in ("zstd", "nvidia-smi", "sudo"):
        tool(name)
    tool("curl", "exit 22")
    (project / "start.sh").write_text("#!/bin/bash\n")
    (project / "start.sh").chmod(0o755)
    return project, tool, run


def install_everything(project, tool):
    tool("uv", 'echo "uv 0.11.0"')
    tool("ollama", '[[ $1 == --version ]] && echo "ollama version is 0.34.4"\n'
                   '[[ $1 == list ]] && printf "NAME ID\\ngemma4:12b abc\\n"\nexit 0')
    data = project / "data" / "final"
    data.mkdir(parents=True)
    (data / "train_features_cleaned.csv").touch()


def test_check_lists_missing_items_and_changes_nothing(computer):
    project, _, run = computer
    result, calls = run("--check")
    assert result.returncode == 1
    assert "Still needed: uv, Python packages, Ollama, dataset" in result.stderr
    assert "sudo" not in calls and "curl" not in calls
    assert not (project / "results").exists()


def test_installed_items_are_skipped(computer):
    project, tool, run = computer
    install_everything(project, tool)
    result, calls = run("--models", "gemma4:12b", "--yes")
    assert result.returncode == 0, result.stderr
    assert "gemma4:12b is already installed" in result.stdout
    assert "install.sh" not in calls and "ollama pull" not in calls and "sudo" not in calls


def test_missing_model_is_downloaded_and_a_failure_is_reported(computer):
    project, tool, run = computer
    install_everything(project, tool)
    result, calls = run("--models", "gemma4:31b")
    assert result.returncode == 0
    assert "ollama pull gemma4:31b" in calls
    tool("ollama", "[[ $1 != pull ]]")
    result, _ = run("--models", "wrong:1b")
    assert result.returncode == 1
    assert "Not downloaded: wrong:1b" in result.stderr


def test_nothing_is_installed_without_agreement(computer):
    _, _, run = computer
    result, calls = run()
    assert result.returncode == 1
    assert "uv is required" in result.stderr
    assert "curl" not in calls


def test_failed_download_stops_with_a_reason(computer):
    _, _, run = computer
    result, calls = run("--yes")
    assert result.returncode == 1
    assert "https://astral.sh/uv/install.sh" in calls
    assert "Could not download the uv installer" in result.stderr


def test_running_experiment_blocks_updates(computer):
    project, tool, run = computer
    install_everything(project, tool)
    tool("curl", """echo '"tag_name": "v9.0.0"'""")
    folder = project / "results" / "study" / "run"
    folder.mkdir(parents=True)
    with open(folder / ".run.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result, calls = run("--update")
    assert "an experiment is running" in result.stdout
    assert "install.sh" not in calls and "ollama pull" not in calls


INSTALLER = '''while (( $# )); do [[ $1 == -o ]] && echo 'touch updated' > "$2"; shift; done'''


def test_setup_updates_an_older_ollama(computer):
    project, tool, run = computer
    install_everything(project, tool)
    tool("curl", """[[ "$*" == *api.github.com* ]] && echo '"tag_name": "v9.0.0"' || { [[ $4 == 20 ]]; while (( $# > 1 )); do [[ $1 == -o ]] && echo 'true' > "$2"; shift; done; }""")
    result, calls = run("--yes")
    assert "Updated to Ollama" in result.stdout and "https://ollama.com/install.sh" in calls


def test_only_ollama_is_updated(computer):
    project, tool, run = computer
    install_everything(project, tool)
    tool("curl", INSTALLER)
    result, calls = run("--update-ollama")
    assert result.returncode == 0, result.stderr
    assert (project / "updated").exists() and "https://ollama.com/install.sh" in calls
    assert "uv" not in calls and "ollama pull" not in calls


def test_ollama_is_not_updated_during_an_experiment_or_without_a_password(computer):
    project, tool, run = computer
    install_everything(project, tool)
    tool("curl", INSTALLER)
    folder = project / "results" / "study" / "run"
    folder.mkdir(parents=True)
    with open(folder / ".run.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result, _ = run("--update-ollama")
    assert result.returncode == 1 and "An experiment is running" in result.stderr
    tool("sudo", "exit 1")
    result, _ = run("--update-ollama")
    assert result.returncode == 1 and "needs your password" in result.stderr
    assert not (project / "updated").exists()


def test_locked_models_are_opened_once_without_a_question(computer, tmp_path):
    project, tool, run = computer
    install_everything(project, tool)
    home = tmp_path / "ollama"
    (home / ".ollama/models/blobs").mkdir(parents=True)
    result, calls = run()
    assert result.returncode == 0 and "sudo" not in calls  # Readable already
    home.chmod(0o600)
    if os.access(home, os.X_OK):
        pytest.skip("The administrator can read everything")
    result, calls = run("--check")
    assert result.returncode == 1 and "permission to read the models" in result.stderr and "sudo" not in calls
    result, _ = run()  # This sudo does nothing
    assert result.returncode == 1 and "still cannot be read" in result.stderr
    tool("sudo", f'chmod u+x "{home}"; "$@"')  # The owner here is this user, so the permission of the owner counts
    result, calls = run()
    assert result.returncode == 0 and "can be read" in result.stdout and calls.count("sudo") == 1
    assert home.stat().st_mode & 0o007 == 1 and (home / ".ollama/models/blobs").stat().st_mode & 0o007 == 5
    assert "sudo" not in run()[1]

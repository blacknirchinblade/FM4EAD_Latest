"""Checks for the experiment shell scripts."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from energy_anomaly_detection.models.api_models import APIModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sandbox(tmp_path):
    """Copy the scripts beside a fake start.sh that records its arguments."""
    shutil.copytree(PROJECT_ROOT / "scripts", tmp_path / "scripts")
    shutil.copytree(PROJECT_ROOT / "experiments", tmp_path / "experiments")
    start = tmp_path / "start.sh"
    start.write_text('#!/bin/bash\necho "$*" >> "$(dirname "$0")/calls"\n[[ "$*" != *broken* ]]\n')
    start.chmod(0o755)

    def run(script, *arguments):
        calls = tmp_path / "calls"
        calls.unlink(missing_ok=True)
        environment = {k: v for k, v in os.environ.items() if k not in ("THINKING", "OUTPUT_ROOT", "NORMAL_WINDOWS", "BUILDINGS",
                                                                 "ALERT_EMAIL")}
        environment["RETRY_WAIT"] = "0"
        result = subprocess.run(["bash", str(tmp_path / script), *arguments], cwd=tmp_path,
                                env=environment, capture_output=True, text=True, timeout=60)
        return result.returncode, calls.read_text().splitlines() if calls.exists() else []

    return run


def test_model_lists_match_the_python_catalog():
    names = ("TEXT", "REASONING", "MULTIMODAL", "LIGHTWEIGHT", "LARGE")
    command = "source scripts/models.sh; " + "; ".join(f'echo "${{{name}_MODELS[*]}}"' for name in names)
    output = subprocess.run(["bash", "-c", command], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    for name, line in zip(names, output.stdout.splitlines()):
        assert line.split() == getattr(APIModel, f"OLLAMA_{name}_MODELS")


def test_all_buildings_script_runs_three_windows_in_both_modes(sandbox):
    code, calls = sandbox("experiments/zero_shot_llm/run_all_buildings.sh")
    assert code == 0
    assert [call.split("--window-size ")[1].split()[0] for call in calls] == ["24", "48", "72"]
    for call in calls:
        assert "--prompt-profile meter_indices_v2_types_time" in call
        assert "--thinking both" in call
        assert "--normal-windows off" in call
        assert "--resume" in call
        assert "--max-buildings" not in call


@pytest.mark.parametrize("code, failures, expected_calls, expected_code", [
    (1, 1, 2, 0),    # A random crash: the second attempt works
    (245, 2, 3, 0),  # A native crash, twice
    (1, 9, 3, 1),    # A lasting problem: give up after three attempts
    (2, 9, 1, 1),    # Wrong options
    (4, 9, 1, 1),    # The model does not fit on the GPU
    (130, 9, 1, 130),  # Ctrl+C
])
def test_a_crashed_window_size_is_started_again(sandbox, tmp_path, code, failures, expected_calls, expected_code):
    (tmp_path / "start.sh").write_text(
        '#!/bin/bash\ncd "$(dirname "$0")"\necho "$*" >> calls\n'
        f'(( $(wc -l < calls) > {failures} )) || exit {code}\n')
    result, calls = sandbox("experiments/zero_shot_llm/run_all_buildings.sh", "gemma4:12b", "6")
    assert (result, len(calls)) == (expected_code, expected_calls)
    assert len(set(calls)) == 1 and "--resume" in calls[0]
    log = tmp_path / "results/meter_indices_v2_types_time/restarts.log"
    assert (len(log.read_text().splitlines()) if log.exists() else 0) == expected_calls - 1


def test_suite_continues_after_a_failure_and_reports_it(sandbox):
    code, calls = sandbox("scripts/run_comprehensive_experiments.sh", "--exp6", "--models", "broken good")
    assert code == 1
    assert len(calls) == 12  # Three attempts for each broken window size


def test_all_building_comparison_does_not_pass_a_building_list(sandbox):
    code, calls = sandbox("scripts/run_comprehensive_experiments.sh", "--exp5")
    assert code == 0
    assert calls and not any("--buildings" in call for call in calls)


def test_model_check_fails_without_readable_answers(sandbox):
    # The fake runner exits normally but writes no results.
    code, calls = sandbox("scripts/test_all_models.sh", "good")
    assert len(calls) == 1
    assert code == 1


def test_suite_passes_the_normal_window_amount(sandbox):
    code, calls = sandbox("scripts/run_comprehensive_experiments.sh", "--exp6", "--models", "good",
                          "--normal-windows", "10%")
    assert code == 0
    assert len(calls) == 3
    assert all("--normal-windows 10%" in call for call in calls)


@pytest.mark.parametrize("script, arguments", [
    ("experiments/zero_shot_llm/run_all_buildings.sh", ["good"]),
    ("scripts/run_comprehensive_experiments.sh", ["--exp6", "--models", "good better"]),
    ("scripts/test_all_models.sh", ["good", "better"]),
])
def test_ctrl_c_stops_the_whole_script(sandbox, tmp_path, script, arguments):
    start = tmp_path / "start.sh"
    start.write_text('#!/bin/bash\necho "$*" >> "$(dirname "$0")/calls"\nexit 130\n')
    code, calls = sandbox(script, *arguments)
    assert code == 130
    assert len(calls) == 1


def test_alerts_are_sent_only_with_an_address(sandbox, tmp_path, monkeypatch):
    script = "experiments/zero_shot_llm/run_all_buildings.sh"
    (tmp_path / ".env").write_text("ALERT_EMAIL='me@example.com'\n")
    _, calls = sandbox(script, "good", "24 48")
    assert [call for call in calls if call.startswith("notify")] == [
        "notify good: finished 24 48 hours --results results/meter_indices_v2_types_time --model good"]
    _, calls = sandbox("scripts/run_comprehensive_experiments.sh", "--exp6", "--models", "good")
    text = "\n".join(calls)
    assert "notify All selected experiments finished Results: " in text and "Log: " in text
    code, calls = sandbox(script, "broken", "24")
    assert code == 1
    assert any(call.startswith("notify broken: 24h did not finish") for call in calls)
    (tmp_path / ".env").write_text("ALERT_EMAIL=''\nALERT_EMAIL=\n")
    _, calls = sandbox(script, "good", "24")
    assert not any(call.startswith("notify") for call in calls)

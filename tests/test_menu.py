"""Checks for the interactive menu."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import fcntl
import json

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from energy_anomaly_detection import cli, menu
from energy_anomaly_detection.evaluation.advanced_metrics import METRICS_VERSION
from energy_anomaly_detection.models.api_models import APIModel


UP, DOWN, ENTER, CTRL_C = "\x1b[A", "\x1b[B", "\r", "\x03"


@pytest.fixture
def keys():
    """Send key presses to real prompts."""
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        yield pipe.send_text


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Point the menu at an empty project and record the commands it runs."""
    calls = []
    monkeypatch.setattr(menu, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(menu, "RESULTS_ROOT", tmp_path / "results")
    monkeypatch.setattr(menu, "LAST_SETTINGS", tmp_path / "results" / ".last_menu_settings.json")
    monkeypatch.setattr(menu, "installed_models", lambda: {"gemma4:e2b": 4.6})
    monkeypatch.setattr(menu, "read_windows", lambda: {size: {1: (3, 10), 18: (5, 20)} for size in menu.WINDOWS})
    monkeypatch.setattr(menu, "_run", lambda command, env=None: calls.append((command, env)) or 0)
    return tmp_path, calls


def save_run(root, name="run", done=1, summary=False, **config):
    folder = root / "results" / "study" / "ws24" / name
    config = {"model": "gemma4:e2b", "window_size": 24, "provider": "ollama", "thinking_mode": "off",
              "buildings_selected": 2, "metrics_version": METRICS_VERSION, "timestamp": name, **config}
    for building in range(done):
        (folder / f"building_{building}").mkdir(parents=True)
        scores = {"overall_f1": 0.5, "overall_precision": 0.4, "overall_recall": 0.6, "overall_range_f_score": 0.3,
                  "false_alarm_rate": None}
        (folder / f"building_{building}" / "building_summary.json").write_text(json.dumps(scores))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "experiment_config.json").write_text(json.dumps(config))
    if summary:
        (folder / "experiment_summary.json").write_text("{}")
    return folder


@pytest.mark.parametrize("check, value, expected", [
    (menu.check_model_name, " gemma4:12b ", "gemma4:12b"),
    (menu.check_model_name, "llama3", "llama3:latest"),
    (lambda value: menu.check_building_count(value, 406), "20", 20),
    (lambda value: menu.check_building_ids(value, {1, 18}), "1, 18 1", [1, 18]),
    (menu.check_normal_windows, "10", "10"),
    (menu.check_normal_windows, "10 %", "10%"),
    (menu.check_folder, "results/trial/", "results/trial"),
])
def test_typed_input_is_accepted(check, value, expected):
    assert check(value) == expected


@pytest.mark.parametrize("check, value", [
    (menu.check_model_name, "--help"),
    (menu.check_model_name, "a b"),
    (lambda value: menu.check_building_count(value, 406), "407"),
    (lambda value: menu.check_building_count(value, 406), "0"),
    (lambda value: menu.check_building_ids(value, {1, 18}), "1, 2"),
    (lambda value: menu.check_building_ids(value, None), "all"),
    (menu.check_normal_windows, "0"),
    (menu.check_normal_windows, "150%"),
    (menu.check_folder, " "),
    (menu.check_folder, "."),
])
def test_wrong_input_is_explained(check, value):
    with pytest.raises(ValueError, match=r"\w+"):
        check(value)


def test_call_count_covers_every_choice():
    counts = {24: {1: (3, 10), 18: (5, 20)}, 48: {1: (2, 4), 18: (1, 0)}}
    settings = menu.Settings(models=["a:1", "b:1"], windows=[24, 48], thinking="both", normal_windows="10%")
    # 24 h: 3+1 and 5+2; 48 h: 2+1 and 1+0; two models, two modes
    assert menu.count_calls(settings, counts) == (4 + 7 + 3 + 1) * 4
    settings = menu.Settings(models=["a:1"], windows=[24], thinking="off", max_buildings=1, normal_windows="99")
    assert menu.count_calls(settings, counts) == 13


def test_start_runs_the_script_with_the_shown_settings(project, keys):
    root, calls = project
    keys(ENTER + ENTER)  # Start, then confirm
    assert menu.run_experiment() == 0
    command, env = calls[0]
    assert command == [f"./{menu.RUN_SCRIPT}", "qwen3.8:latest", "24 48 72"]
    assert (env["THINKING"], env["NORMAL_WINDOWS"]) == ("both", "off")
    assert env["OUTPUT_ROOT"] == "results/meter_indices_v1_explanations"


def test_typed_building_ids_reach_the_script_and_are_remembered(project, keys):
    root, calls = project
    keys(DOWN * 4 + ENTER)              # Buildings
    keys(DOWN * 2 + ENTER + "18" + ENTER)  # Chosen IDs
    keys(UP * 4 + ENTER + ENTER)  # Back up to Start, confirm
    menu.run_experiment()
    assert calls[0][1]["BUILDINGS"] == "18"
    assert menu.load_settings().buildings == [18]


def test_going_back_runs_nothing(project, keys):
    root, calls = project
    keys(CTRL_C)
    assert menu.run_experiment() == 0
    keys(CTRL_C)
    assert menu.main() == 0
    assert calls == []


def test_stopping_does_not_start_the_next_model(project, monkeypatch):
    calls = []
    monkeypatch.setattr(menu, "_run", lambda command, env: calls.append(command) or 130)
    assert menu.start_runs(menu.Settings(models=["a:1", "b:1"])) == 130
    assert len(calls) == 1


def test_damaged_saved_settings_fall_back_to_defaults(project):
    root, _ = project
    menu.LAST_SETTINGS.parent.mkdir(parents=True)
    for text in ("{", "[]", '{"models": ["--x"]}', '{"windows": [5]}', '{"unknown": 1}', '{"models": 3}'):
        menu.LAST_SETTINGS.write_text(text)
        assert menu.load_settings() == menu.Settings()


def test_runs_are_classified(project):
    root, _ = project
    save_run(root, "3_partial")
    save_run(root, "2_finished", done=2, summary=True)
    # A trial that finished two buildings is unfinished once more are selected
    save_run(root, "1_extended", done=2, summary=True, buildings_selected=406)
    runs = menu.find_runs(root / "results")
    assert [(run.folder.name, run.finished, run.progress) for run in runs] == [
        ("3_partial", False, "1/2"), ("2_finished", True, "2/2"), ("1_extended", False, "2/406")]
    with open(runs[0].folder / ".run.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert menu.is_running(runs[0].folder)
    assert not menu.is_running(runs[0].folder)


def test_resume_uses_the_saved_settings(project, keys):
    root, calls = project
    save_run(root, prompt_profile="meter_indices_v1", explanation_needed=True, buildings="1,18", normal_windows="10%")
    keys(ENTER)
    menu.resume_run()
    command = calls[0][0]
    options = dict(zip(command, command[1:]))
    assert options["--model"] == "gemma4:e2b"
    assert options["--buildings"] == "1,18"
    assert options["--normal-windows"] == "10%"
    assert options["--thinking"] == "off"
    assert options["--output-dir"] == str(root / "results" / "study" / "ws24")
    assert "--explanation-needed" in command and command[-1] == "--resume"


def test_runs_with_older_metrics_cannot_be_continued(project):
    root, calls = project
    save_run(root, metrics_version=METRICS_VERSION - 1)
    assert menu.resume_run() == 0
    assert calls == []


def test_results_show_scores_and_folder(project, keys, capsys, monkeypatch):
    root, _ = project
    monkeypatch.setattr(menu.console, "width", 200)
    save_run(root)
    keys(DOWN + ENTER + ENTER)  # Open the run, then Back
    menu.view_results()
    shown = capsys.readouterr().out
    assert "0.5000" in shown and "1/2 partial" in shown
    assert "results/study/ws24/run" in shown and "all_buildings_metrics.csv" in shown


def test_every_listed_model_has_a_size_that_fits():
    assert set(APIModel.OLLAMA_MODEL_SIZES_GB) == set(APIModel.OLLAMA_ALL_MODELS)
    assert max(APIModel.OLLAMA_MODEL_SIZES_GB.values()) < 30


def test_menu_needs_a_terminal(monkeypatch, capsys):
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False, raising=False)
    assert cli.main(["menu"]) == 2
    assert "interactive terminal" in capsys.readouterr().err

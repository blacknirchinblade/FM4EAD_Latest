"""Checks for the interactive menu."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import fcntl
import io
import json
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from energy_anomaly_detection import about, cleanup, cli, computer_check, gpus, menu, palette, result_check
from energy_anomaly_detection.evaluation.advanced_metrics import METRICS_VERSION
from energy_anomaly_detection.models import model_names, ollama_version
from energy_anomaly_detection.models.api_models import APIModel


UP, DOWN, ENTER, SPACE, CTRL_C, CTRL_U = "\x1b[A", "\x1b[B", "\r", " ", "\x03", "\x15"
# 12 days each; building 1 has 3 anomalous days and building 18 has 5
LABELS_1 = [int(hour % 24 == 5 and hour // 24 < 3) for hour in range(288)]
LABELS_18 = [int(hour % 24 == 5 and hour // 24 < 5) for hour in range(288)]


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
    monkeypatch.setattr(menu, "LAST_RUN", tmp_path / "results" / ".last_menu_run.json")
    monkeypatch.setattr(cleanup, "loaded_models", lambda: {})  # Never touch the real Ollama
    monkeypatch.setattr(menu, "installed_models", lambda: {"gemma4:e2b": 4.6})
    monkeypatch.setattr(menu, "read_labels", lambda: {1: LABELS_1, 18: LABELS_18})
    monkeypatch.setattr(menu.notify, "ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("ALERT_EMAIL", raising=False)
    monkeypatch.setattr(gpus, "list_gpus", lambda: [])
    monkeypatch.setattr(gpus, "download", lambda models, host: None)
    monkeypatch.setattr(model_names, "exists", lambda name: True)  # Never ask the real website
    monkeypatch.setattr(ollama_version, "newer_version", lambda: None)
    monkeypatch.setattr(menu, "SKIPPED_OLLAMA", tmp_path / "results" / ".skipped_ollama_version")
    monkeypatch.setattr(computer_check, "before_start", lambda: True)
    monkeypatch.setattr(result_check, "check_results", lambda runs: [])
    monkeypatch.delenv("TMUX", raising=False)  # Never touch the windows of a real session
    monkeypatch.setattr(menu, "_run", lambda command, env=None: calls.append((command, env)) or 0)
    return tmp_path, calls


@pytest.mark.parametrize("codes, expected", [([1, -11, 0], 0), ([1, 1, 1], 1), ([130], 130), ([2], 2), ([0], 0)])
def test_a_continued_run_starts_again_after_a_crash(tmp_path, monkeypatch, codes, expected):
    monkeypatch.setattr(menu, "RETRY_WAIT", 0)
    left = list(codes)
    monkeypatch.setattr(menu, "_run", lambda command, env=None: left.pop(0))
    log = tmp_path / "restarts.log"
    assert menu.run_again_after_crash(["run", "--model", "a:1"], {}, log) == expected
    assert not left and (len(log.read_text().splitlines()) if log.exists() else 0) == len(codes) - 1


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
    (menu.check_window_sizes, "96h, 6 6", [6, 96]),
    (menu.check_optional_email, " ", ""),
    (menu.check_optional_email, " me@example.com ", "me@example.com"),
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
    (menu.check_window_sizes, "1"),
    (menu.check_window_sizes, "day"),
    (menu.check_window_sizes, "721"),
    (menu.check_optional_email, "me@home"),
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
    assert env["OUTPUT_ROOT"] == "results/meter_indices_v2_types_time"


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
    for text in ("{", "[]", '{"models": ["--x"]}', '{"windows": [1]}', '{"unknown": 1}', '{"models": 3}'):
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
    keys(DOWN * 2 + ENTER + ENTER)  # Open the run, then Back
    menu.view_results()
    shown = capsys.readouterr().out
    assert "0.5000" in shown and "1/2 stopped" in shown
    assert "results/study/ws24/run" in shown and "all_buildings_metrics.csv" in shown


def test_every_listed_model_has_a_size_that_fits():
    assert set(APIModel.OLLAMA_MODEL_SIZES_GB) == set(APIModel.OLLAMA_ALL_MODELS)
    assert max(APIModel.OLLAMA_MODEL_SIZES_GB.values()) < 30


def test_menu_needs_a_terminal(monkeypatch, capsys):
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False, raising=False)
    assert cli.main(["menu"]) == 2
    assert "interactive terminal" in capsys.readouterr().err


def test_expected_time_uses_measured_speeds(project):
    root, _ = project
    counts = {24: {1: (3, 10), 18: (5, 20)}}
    settings = menu.Settings(models=["gemma4:e2b"], windows=[24], thinking="off")
    assert "not known yet" in menu.estimate_time(settings, counts)
    folder = save_run(root)
    (folder / "building_0" / "building_summary.json").write_text(
        json.dumps({"total_llm_calls": 2, "total_processing_time": 120}))
    assert menu.estimate_time(settings, counts).startswith("about 8 min")  # 8 calls at 60 s
    settings.thinking = "both"
    assert "not known yet" in menu.estimate_time(settings, counts)


def test_typed_window_sizes_reach_the_script(project, keys):
    root, calls = project
    keys(DOWN * 2 + ENTER)                              # Window sizes
    keys(DOWN * 7 + SPACE + ENTER + "6, 100" + ENTER)   # Type other sizes, next to 24, 48 and 72
    keys(UP * 2 + ENTER + ENTER)
    menu.run_experiment()
    assert calls[0][0][2] == "6 24 48 72 100"
    assert menu.describe_leftover([24, 100]) == "100h: the last window has only 88 hours"


def test_email_is_optional_and_passed_to_the_script(project, keys, monkeypatch):
    root, calls = project
    keys(ENTER + ENTER)
    menu.run_experiment()
    assert "ALERT_EMAIL" not in dict(menu.build_runs(menu.Settings())[0][0])
    menu.save_alert_settings({"SMTP_HOST": "mail.example.com"})
    keys(UP * 2 + ENTER + "me@example.com" + ENTER)     # Email alert is second from the bottom
    keys(UP * 7 + ENTER + ENTER)
    menu.run_experiment()
    assert calls[1][1]["ALERT_EMAIL"] == "me@example.com"


def test_rejected_mail_account_is_not_kept(project, keys, monkeypatch):
    monkeypatch.setattr(menu.notify, "send", lambda *arguments, **more: "the mail server refused the account or password")
    keys("me@example.com" + ENTER + ENTER + ENTER + "wrong" + ENTER)  # Address, Gmail, same account, password
    assert menu.choose_email("") == ""
    assert "SMTP_PASSWORD" not in menu.notify.dotenv_values(menu.notify.ENV_FILE)


def test_settings_of_the_earlier_prompt_get_the_new_folder():
    assert menu.read_settings({"output_root": menu.OLD_RESULTS}).output_root == f"results/{menu.PROMPT}"
    assert menu.read_settings({"output_root": "results/mine"}).output_root == "results/mine"


def test_the_script_uses_the_prompt_of_the_menu():
    script = (menu.PROJECT_ROOT / "experiments/zero_shot_llm/run_all_buildings.sh").read_text()
    assert f"--prompt-profile {menu.PROMPT}\n" in script and f"results/{menu.PROMPT}}}" in script


def test_added_model_uses_the_earlier_settings(project, keys):
    root, calls = project
    common = {"prompt_profile": menu.PROMPT, "explanation_needed": True, "stride": 24, "normal_windows": "10%",
              "buildings": "1,18"}
    save_run(root, "a", **common)
    save_run(root, "b", **{**common, "thinking_mode": "on"})
    save_run(root, "c", **{**common, "prompt_profile": "standard"})  # Not comparable
    [(settings, models)] = menu.find_studies()
    assert models == {"gemma4:e2b"} and settings.thinking == "both"
    keys(ENTER)                    # The only experiment
    keys(DOWN * 2 + SPACE + ENTER)  # The second model, below the option to type names
    keys(ENTER + ENTER)            # Start, confirm
    menu.add_model()
    command, env = calls[0]
    assert command[1:] == [APIModel.OLLAMA_ALL_MODELS[0], "24"]  # The installed model is listed first
    assert (env["BUILDINGS"], env["NORMAL_WINDOWS"], env["OUTPUT_ROOT"]) == ("1,18", "10%", "results/study")


def test_options_have_a_number_and_an_explanation():
    choices = [menu.Choice("Run", "run", description="Starts it."), menu.Separator(" "), menu.Choice("Old", "old", disabled="not now"),
               menu._Setting("Thinking", "both", "thinking")]
    first, line, second, setting = menu._explain(choices, numbered=True)
    assert first.title == [("class:text", "1. Run")] and first.description == "Starts it."
    assert line is choices[1]  # An empty line between groups gets no number
    assert second.title == "2. Old" and second.disabled == "not now"
    assert setting.title == [("class:text", "3. Thinking         "), ("class:value", "both")]


def test_only_the_chosen_option_is_coloured_and_explained():
    question = menu.questionary.select("Pick", menu._explain([
        menu.Choice("A", "a", description="About A."), menu.Choice("B", "b", description="About B.")], numbered=True), pointer="❯")
    control = next(window.content for window in question.application.layout.find_all_windows()
                   if isinstance(window.content, menu.InquirerControl))
    menu._polish(control)
    for chosen, other in (("A", "B"), ("B", "A")):
        tokens = control.text()
        assert [text for style, text in tokens if style == "class:highlighted" and text] == [f"{'AB'.index(chosen) + 1}. {chosen}"]
        shown = "".join(text for _, text in tokens)
        assert f"About {chosen}." in shown and f"About {other}." not in shown and "Description" not in shown
        control.select_next()


def test_number_key_moves_to_an_option(project, keys):
    keys("3" + ENTER)
    assert menu._select("Pick", [menu.Choice(name, name) for name in ("a", "b", "c")]) == "c"


def test_ticking_everything_does_not_require_typing(project, keys):
    keys("a" + ENTER + ENTER)
    assert menu.choose_windows([24]) == sorted({*menu.WINDOWS, *menu.MORE_WINDOWS})


def test_several_model_names_can_be_typed():
    assert menu.check_model_names("gemma4:12b, llama3") == ["gemma4:12b", "llama3:latest"]


def test_gmail_account_is_saved_after_a_successful_test(project, keys, monkeypatch):
    sent = []
    monkeypatch.setattr(menu.notify, "send", lambda title, message, address, **more: sent.append(address) or "sent")
    keys("you@example.com" + ENTER + ENTER + CTRL_U + "lab@gmail.com" + ENTER + "abcd efgh ijkl mnop" + ENTER)
    assert menu.choose_email("") == "you@example.com"
    assert sent == ["you@example.com"]
    assert menu.notify.dotenv_values(menu.notify.ENV_FILE) == {
        "SMTP_HOST": "smtp.gmail.com", "SMTP_PORT": "587", "SMTP_USER": "lab@gmail.com",
        "SMTP_PASSWORD": "abcdefghijklmnop"}


def test_another_mail_server_can_be_used(project, keys, monkeypatch):
    monkeypatch.setattr(menu.notify, "send", lambda *arguments, **more: "sent")
    keys("2" + ENTER + "mail.example.com" + ENTER + CTRL_U + "465" + ENTER + ENTER + "a pass word" + ENTER)
    assert menu.set_up_sender("me@example.com")
    saved = menu.notify.dotenv_values(menu.notify.ENV_FILE)
    assert (saved["SMTP_HOST"], saved["SMTP_PORT"], saved["SMTP_PASSWORD"]) == ("mail.example.com", "465", "a pass word")


def test_a_run_that_stopped_is_offered_again(project, keys):
    root, calls = project
    settings = menu.Settings(models=["a:1", "b:1"], windows=[24])
    assert menu.stopped_run() is None
    menu.start_runs(settings)
    assert menu.stopped_run() is None  # It finished
    menu.save_last_run(settings, finished=False)
    with open(menu.LAST_RUN) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert menu.stopped_run() is None  # It is still running
    calls.clear()
    keys(ENTER)  # Yes, continue it
    menu.offer_to_continue()
    assert [command[1] for command, _ in calls] == ["a:1", "b:1"]
    assert menu.stopped_run() is None
    menu.save_last_run(settings, finished=False)
    keys("4" + ENTER)  # Do not ask again
    menu.offer_to_continue()
    assert menu.stopped_run() is None and len(calls) == 2


def test_a_stopped_or_failed_run_can_be_continued(project, monkeypatch):
    for code in (130, 1):
        monkeypatch.setattr(menu, "_run", lambda command, env=None: code)
        assert menu.start_runs(menu.Settings(models=["a:1"])) == code
        assert menu.stopped_run()[0].models == ["a:1"]


def test_trial_runs_one_building_and_then_offers_the_full_run(project, keys):
    root, calls = project
    keys(ENTER + "2" + ENTER + ENTER)  # Start, try 1 building, then the full run
    menu.run_experiment()
    assert [command[3:] for command, _ in calls] == [["1"], []]
    assert calls[0][1]["OUTPUT_ROOT"] == calls[1][1]["OUTPUT_ROOT"]


def test_changes_are_kept_after_going_back(project, keys):
    keys(DOWN * 3 + ENTER + DOWN + ENTER + CTRL_C)  # Thinking: from both to off
    menu.run_experiment()
    assert menu.load_settings().thinking == "off"


def test_several_models_can_be_typed_in_the_menu(project, keys):
    keys(SPACE + ENTER + "gemma4:12b, qwen3.6:27b" + ENTER)
    assert menu.choose_models(["gemma4:e2b"]) == ["gemma4:e2b", "gemma4:12b", "qwen3.6:27b"]


@pytest.mark.parametrize("width", [40, 80, 200])
def test_options_fit_the_terminal(monkeypatch, width):
    monkeypatch.setattr(menu.console, "width", width)
    monkeypatch.setattr(menu.console, "height", 60)
    choices = [menu.Choice("Results folder   " + "x" * 150, 1, description="A long explanation. " * 8),
               menu.Choice("y" * 150, 2, disabled="running now")]
    first, second = menu._explain(choices, numbered=True)
    label = "".join(part for _, part in first.title)
    explanation = first.description.split("\n")
    assert len(label) + 3 <= width and max(map(len, explanation)) <= width  # The pointer takes 3
    assert len(f"   - {second.title} (running now)") <= width


def test_results_fit_the_terminal(project, monkeypatch):
    root, _ = project
    run = menu.find_runs(save_run(root, model="nemotron-3-nano:30b").parent)[0]
    scored = [(run, menu.read_scores(run), 3)]
    for width in (70, 90, 120, 200):
        monkeypatch.setattr(menu.console, "width", width)
        lines = menu.console.render_lines(menu.results_table(scored), pad=False)
        shown = "\n".join("".join(segment.text for segment in line) for line in lines)
        assert "nemotron-3-nano:30b" in shown and "0.5000" in shown and "Failed" in shown
        assert ("Range F1" in shown) == (width >= 120)


def test_experiments_without_a_seed_are_continued_without_one(project):
    root, _ = project
    save_run(root, "old")
    save_run(root, "new", seed=42)
    commands = [menu.resume_command(run) for run in menu.find_runs(root / "results")]
    assert {command[command.index("--seed") + 1] for command in commands} == {"none", "42"}
    menu.save_last_run(menu.Settings(), finished=False)
    saved = json.loads(menu.LAST_RUN.read_text())
    assert menu.stopped_run()[0].seed == 42
    del saved["settings"]["seed"]  # Saved by an earlier version
    menu.LAST_RUN.write_text(json.dumps(saved))
    assert menu.stopped_run()[0].seed is None
    assert menu.build_runs(menu.stopped_run()[0])[0][0]["SEED"] == "none"


def fail_windows(folder, count):
    path = folder / "building_0" / "building_summary.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "total_errors": count, "windows_processed": 9,
                                "total_llm_calls": 9}))


def test_failed_windows_can_be_redone(project, keys, capsys, monkeypatch):
    root, calls = project
    first = save_run(root, "a", done=2, summary=True)
    second = save_run(root, "b", done=2, summary=True, model="gemma4:12b")
    save_run(root, "c", done=2, summary=True, model="qwen3.5:2b")  # Nothing failed
    fail_windows(first, 3)
    fail_windows(second, 1)

    def redo(command, env=None):
        calls.append((command, env))
        fail_windows(first, 1)
        return 0

    monkeypatch.setattr(menu, "_run", redo)
    keys(ENTER)  # All of them
    assert menu.redo_failed() == 0
    assert [command[command.index("--model") + 1] for command, _ in calls] == ["gemma4:12b", "gemma4:e2b"]
    assert all(command[-2:] == ["--resume", "--redo-failed"] for command, _ in calls)
    assert "2 of 4 failed windows now have an answer" in capsys.readouterr().out


def test_redo_says_when_nothing_failed(project, capsys):
    root, calls = project
    save_run(root, done=2, summary=True)
    assert menu.redo_failed() == 0
    assert calls == [] and "No failed windows" in capsys.readouterr().out


@pytest.mark.parametrize("answer, redone", [(ENTER, 1), (DOWN + ENTER, 0)])
def test_a_run_that_ends_with_failed_windows_offers_a_redo(project, keys, answer, redone):
    root, calls = project
    fail_windows(save_run(root, done=2, summary=True), 2)
    keys(answer)
    menu.start_runs(menu.Settings(models=["gemma4:e2b"], windows=[24], thinking="off", output_root="results/study"))
    assert sum("--redo-failed" in command for command, _ in calls) == redone


@pytest.mark.parametrize("width, height", [(40, 16), (60, 24), (80, 24), (80, 32), (120, 45)])
def test_the_first_page_names_the_project_and_fits(project, monkeypatch, width, height):
    console = Console(file=io.StringIO(), width=width, height=height)
    monkeypatch.setattr(menu, "console", console)
    asked = {}
    monkeypatch.setattr(menu, "_select", lambda message, choices, above=None, **rest: asked.update(choices=choices, above=above))
    assert menu.main("menu") == 0
    lines = [line.rstrip("\n") for line in _drawn(console, asked["above"]())]
    shown = "\n".join(lines)
    assert "FM4EAD" in shown or "███" in shown
    assert max(map(len, lines)) <= width
    if height >= 24:
        assert len(lines) + len(asked["choices"]) + 3 <= height
    if height >= 45:
        assert "███" in shown
        for text in (about.FULL_NAME, about.LAB, *about.AUTHORS, about.GITHUB, about.version(), "Training-Free"):
            assert text in shown


def _drawn(console, renderable):
    console.print(renderable)
    return console.file.getvalue().splitlines()


def test_every_line_of_the_logo_has_the_same_width():
    assert len({len(line.plain) for line in about._logo()}) == 1  # Otherwise centring moves the lines apart


@pytest.mark.skipif(not shutil.which("tmux"), reason="tmux is not installed")
@pytest.mark.parametrize("rows, columns", [(50, 130), (26, 90), (45, 170)])
def test_going_back_leaves_only_one_first_page(rows, columns, tmp_path):
    """Use a real terminal, because the pages that were left behind are only there."""
    program = tmp_path / "program.py"
    program.write_text("""
from questionary import Choice
from rich.panel import Panel
from energy_anomaly_detection import menu

def section():
    with menu._without_answers():
        while menu._select("Section", [Choice("Change", "change"), Choice("Back", "back")], page=True) == "change":
            menu._text("Value", "any", str, page=True)
    menu.console.print("A message to read")

menu.offer_ollama_update = lambda: None
menu.read_status = lambda: Panel("ready", title="Status")
menu.offer_to_continue = lambda: None
menu.main_menu({"run": section})
""")
    tmux = ["tmux", "-L", f"energy-test-{tmp_path.name}", "-f", "/dev/null"]

    def screen(*options):
        return subprocess.check_output([*tmux, "capture-pane", "-p", *options, "-t", "t"], text=True)

    def press(*keys, then):
        subprocess.run([*tmux, "send-keys", "-t", "t", *keys], check=True)
        wait_for(then)

    def wait_for(text):
        end = time.monotonic() + 20
        while text not in screen():
            assert time.monotonic() < end, screen()
            time.sleep(0.05)
        time.sleep(0.2)  # Until the keys are read again

    subprocess.run([*tmux, "new-session", "-d", "-s", "t", "-x", str(columns), "-y", str(rows), "-c", str(menu.PROJECT_ROOT),
                    f"env PYTHONPATH={menu.PROJECT_ROOT} {sys.executable} {program}"], check=True)
    try:
        wait_for("What would you like to do?")
        for _ in range(3):
            press("Enter", then="Section")
            assert "Status" not in screen()
            row, line = next((row, line) for row, line in enumerate(screen().splitlines()) if "Section" in line)
            assert line.index("Section") == (columns - menu.PAGE_WIDTH) // 2 + 1
            assert 0 <= row - (rows - menu.PAGE_HEIGHT) // 2 <= 4  # Below the messages of earlier rounds
            press("Enter", then="Value")
            press("x", "Enter", then="Section")
            press("C-c", then="What would you like to do?")
        everything = screen("-S", "-")
        assert everything.count("Framework 4 Energy Anomaly Detection") == everything.count("Status") == 1
        assert "Section" not in everything and "Value" not in everything
        assert everything.count("A message to read") == 3  # Messages stay
        subprocess.run([*tmux, "resize-window", "-t", "t", "-x", str(columns - 10), "-y", str(rows - 2)], check=True)
        time.sleep(1)
        assert screen().count("Framework 4 Energy Anomaly Detection") == 1
    finally:
        subprocess.run([*tmux, "kill-server"], check=False)


def update_commands(calls):
    return [command for command, _ in calls if "--update-ollama" in command]


def test_the_menu_offers_a_newer_ollama_first(project, keys, monkeypatch):
    _, calls = project
    monkeypatch.setattr(ollama_version, "newer_version", lambda: ("0.32.15", "0.41.0"))
    keys(DOWN + ENTER + CTRL_C)  # Not now, then leave the menu
    menu.main()
    assert not update_commands(calls)
    keys(ENTER + CTRL_C)  # A plain Enter updates
    menu.main()
    assert len(update_commands(calls)) == 1
    keys(DOWN * 2 + ENTER)
    menu.offer_ollama_update()
    menu.offer_ollama_update()  # Skipped, so there is no question that would wait for a key
    monkeypatch.setattr(ollama_version, "newer_version", lambda: ("0.32.15", "0.42.0"))
    keys(ENTER)
    menu.offer_ollama_update()
    assert len(update_commands(calls)) == 2


def test_ollama_in_use_is_not_updated_by_a_plain_enter(project, keys, monkeypatch):
    monkeypatch.setattr(ollama_version, "newer_version", lambda: ("0.32.15", "0.41.0"))
    monkeypatch.setattr(cleanup, "loaded_models", lambda: {"other:7b": 5.0})
    keys(ENTER)
    menu.offer_ollama_update()
    assert not project[1]


def test_ollama_is_not_offered_during_an_experiment(project, monkeypatch):
    tmp_path, calls = project
    save_run(tmp_path)
    monkeypatch.setattr(menu, "is_running", lambda folder: True)
    monkeypatch.setattr(ollama_version, "newer_version", lambda: pytest.fail("must not look it up"))
    menu.offer_ollama_update()
    assert not calls


@pytest.mark.parametrize("width, widest, columns", [(170, 40, 49), (170, 145, 24), (80, 40, 4), (72, 40, 0), (60, 90, 0)])
def test_menus_are_in_the_middle_and_lose_no_text(monkeypatch, width, widest, columns):
    monkeypatch.setattr(menu, "console", Console(file=io.StringIO(), width=width))
    assert menu._margin(widest) == columns


def test_a_long_setting_does_not_move_the_page(monkeypatch):
    monkeypatch.setattr(menu, "console", Console(file=io.StringIO(), width=110))
    models, back = menu._explain([menu._Setting("Models", "gemma4:12b, " * 20, "models"), menu.Choice("Back", "back")], numbered=True)
    assert menu._margin(models.widest) == (110 - menu.PAGE_WIDTH) // 2
    text = "".join(part for _, part in models.title)
    assert text.endswith("…") and menu._margin(models.widest) + 3 + len(text) < 110


def test_messages_begin_where_the_menus_begin(monkeypatch):
    console = palette.Console(file=io.StringIO(), width=170, indent=menu.console._indent)
    monkeypatch.setattr(menu, "console", console)
    console.print("[bold]Saved[/bold]")
    console.print("as it is", soft_wrap=True)
    first, second = console.file.getvalue().splitlines()
    assert first.rstrip() == " " * 50 + "Saved" and second == "as it is"


def test_every_missing_model_is_downloaded_before_the_first_run(project, monkeypatch):
    order = []
    monkeypatch.setattr(gpus, "download", lambda models, host: order.append(models))
    monkeypatch.setattr(menu, "_run", lambda command, env=None: order.append(command[1]) or 0)
    menu._run_models(menu.Settings(models=["a:1", "b:2"], windows=[24], thinking="off"))
    assert order == [["a:1", "b:2"], "a:1", "b:2"]


def test_a_failed_download_is_shown_and_the_others_go_on(monkeypatch):
    pulled = []
    monkeypatch.setattr(ollama_version, "update_if_too_old", lambda model, api: True)
    monkeypatch.setattr(gpus.requests, "get", lambda *_, **__: SimpleNamespace(json=lambda: {"models": [{"name": "a:1"}]}))
    monkeypatch.setattr(gpus.subprocess, "run", lambda command, **_: pulled.append(command[-1]) or SimpleNamespace(returncode=command[-1] == "b:2"))
    monkeypatch.setattr(gpus, "console", Console(file=io.StringIO(), width=100))
    gpus.download(["a:1", "b:2", "c:3"], "127.0.0.1:1")
    assert pulled == ["b:2", "c:3"] and "b:2 could not be downloaded" in gpus.console.file.getvalue()

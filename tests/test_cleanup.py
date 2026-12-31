"""Checks for stopping runs, freeing the GPU and deleting results."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import fcntl
import subprocess
import sys

import pytest

from energy_anomaly_detection import cleanup, menu
from test_menu import CTRL_C, DOWN, ENTER, SPACE, keys, project, save_run  # noqa: F401

COMMON = {"prompt_profile": menu.PROMPT, "explanation_needed": True, "stride": 24}


def settings_for(**changes):
    return menu.Settings(**{"models": ["gemma4:e2b"], "windows": [24], "thinking": "off", "output_root": "results/study", **changes})


@pytest.fixture
def running(project):  # noqa: F811
    """A real process that holds a run's lock, like the runner."""
    root, _ = project
    folder = save_run(root, "live")
    code = ("import fcntl, os, sys, time; lock = open(sys.argv[2], 'a'); fcntl.flock(lock, fcntl.LOCK_EX); "
            "lock.write(str(os.getpid())); lock.flush(); print('ready', flush=True); time.sleep(60)")
    process = subprocess.Popen([sys.executable, "-c", code, "run_all_buildings", str(folder / ".run.lock")],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)
    process.stdout.readline()
    yield folder, process
    process.kill()
    process.wait()


def test_a_run_is_stopped_only_after_yes(running, keys):  # noqa: F811
    folder, process = running
    keys(ENTER)  # No is the first option
    cleanup.stop_runs()
    assert process.poll() is None and menu.is_running(folder)
    keys("2" + ENTER)
    cleanup.stop_runs()
    assert process.wait(timeout=10) != 0 and not menu.is_running(folder)
    assert (folder / "building_0" / "building_summary.json").is_file()


def test_other_processes_are_never_stopped(project):  # noqa: F811
    root, _ = project
    folder = save_run(root)
    bystander = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        (folder / ".run.lock").write_text(str(bystander.pid))  # Its number was used again by another program
        with open(folder / ".run.lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert not cleanup.stop_run(menu.find_runs(root / "results")[0])
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


def test_deleting_asks_and_keeps_everything_else(project, keys):  # noqa: F811
    root, _ = project
    partial, other = save_run(root, "a_partial"), save_run(root, "b_partial")
    keys(SPACE + ENTER + ENTER)  # Tick the first, then No
    cleanup.delete_results()
    assert partial.exists() and other.exists()
    keys(SPACE + ENTER + "2" + ENTER)
    cleanup.delete_results()
    assert sorted(path.name for path in other.parent.iterdir()) in (["a_partial"], ["b_partial"])


def test_finished_results_need_a_typed_word(project, keys):  # noqa: F811
    root, _ = project
    folder = save_run(root, done=2, summary=True)
    keys(SPACE + ENTER + "2" + ENTER + ENTER)
    cleanup.delete_results()
    assert folder.exists()
    keys(SPACE + ENTER + "2" + ENTER + "delete" + ENTER)
    cleanup.delete_results()
    assert not folder.exists() and (root / "results").is_dir()


def test_running_and_unknown_folders_are_not_deleted(project):  # noqa: F811
    root, _ = project
    folder = save_run(root)
    [run] = menu.find_runs(root / "results")
    with open(folder / ".run.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert cleanup.delete_runs([run]) == 0
    (folder / "experiment_config.json").unlink()
    assert cleanup.delete_runs([run]) == 0 and folder.exists()


def test_earlier_results_can_be_continued_kept_or_deleted(project, keys):  # noqa: F811
    root, calls = project
    folder = save_run(root, **COMMON)
    assert not cleanup.earlier_results(settings_for(thinking="on"))
    assert not cleanup.earlier_results(settings_for(normal_windows="10"))
    keys(ENTER)
    settings = settings_for()
    assert cleanup.prepare_start(settings) and settings.output_root == "results/study"
    keys("2" + ENTER)
    assert cleanup.prepare_start(settings) and settings.output_root == "results/study_2" and folder.exists()
    keys("3" + ENTER + "2" + ENTER)
    assert cleanup.prepare_start(settings_for()) and not folder.exists()
    save_run(root, **COMMON)
    keys(CTRL_C)
    assert not cleanup.prepare_start(settings_for())


def test_saved_runs_show_their_state_in_colour(project):  # noqa: F811
    root, _ = project
    run = menu.find_runs(save_run(root, **COMMON).parent)[0]
    for running, finished, state in ((True, False, "running"), (False, True, "finished"), (False, False, "stopped")):
        run.running, run.finished = running, finished
        option = menu._explain([menu.run_choice(run)], numbered=True)[0]
        assert [text.strip() for colour, text in option.title if colour == f"class:{state}"] == [state]
        assert "".join(text for _, text in option.title).startswith(f"1. {state}")
    assert len(cleanup.runs_table([run] * 12).rows) == 9  # Long lists stay short


def test_gpu_is_freed_except_for_models_in_use(project, monkeypatch):  # noqa: F811
    root, _ = project
    sent = []
    monkeypatch.setattr(cleanup, "loaded_models", lambda: {"gemma4:e2b": 1.0, "a:1": 2.0, "b:1": 3.0})
    monkeypatch.setattr(cleanup.requests, "post", lambda url, json, timeout: sent.append(json) or type(
        "Answer", (), {"raise_for_status": lambda self: None})())
    with open(save_run(root) / ".run.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert cleanup.free_gpu(["gemma4:e2b", "a:1"]) == ["a:1"]
    assert sent == [{"model": "a:1", "keep_alive": 0}]

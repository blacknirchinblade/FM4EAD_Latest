"""Checks for adding results that another computer calculated."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import fcntl
import json
from types import SimpleNamespace

import pytest

from energy_anomaly_detection import add_results, menu, run_queue
from energy_anomaly_detection.models import model_names
from test_checks import LABELS, change
from test_menu import CTRL_U, ENTER, keys, project  # noqa: F401
from test_resume_all_buildings import FakeModel, workspace  # noqa: F401

SETTINGS = ["--prompt-profile", menu.PROMPT, "--explanation-needed", "--seed", "42", "--thinking", "off", "--window-size", "24"]


@pytest.fixture
def computers(project, workspace, monkeypatch):  # noqa: F811
    """This computer and another one, which calculate results with the real runner."""
    root, _ = project
    runner, run, _ = workspace
    monkeypatch.setattr(runner, "resolve_thinking_mode", lambda model, requested: requested)  # Never ask the real Ollama
    monkeypatch.setattr(menu, "read_labels", lambda: LABELS)
    monkeypatch.setattr(menu.console, "width", 160)
    told = []
    monkeypatch.setattr(menu, "_tell", lambda title, lines=None: told.append("\n".join([title, *(lines or [])])) or 0)
    menu.save_last_run(menu.Settings(models=["a:latest", "b:1"], windows=[24], thinking="off", output_root="results/study"), finished=False)

    def calculate(model, *extra, there=True, buildings=3):
        where = "from_server" if there else "results/study"
        fake = FakeModel() if buildings == 3 else FakeModel(stop_after=2 * buildings, error=KeyboardInterrupt)
        try:
            run(fake, *SETTINGS, "--model", model, *extra, output=f"{where}/ws24")
        except KeyboardInterrupt:
            assert buildings < 3

    def contents(folder):
        return {path.relative_to(folder): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}

    source = root / "from_server"
    return SimpleNamespace(root=root, source=source, told=told, calculate=calculate, contents=lambda: contents(source),
                           here=lambda: menu.find_runs(root / "results"), run=run)


def test_results_are_copied_and_shown(computers, keys):  # noqa: F811
    computers.calculate("b:1")
    run_queue.leave_out(["b:1"])
    before = computers.contents()
    keys(CTRL_U + str(computers.source) + ENTER + ENTER)
    assert add_results.main() == 0
    [run] = computers.here()
    assert run.finished and run.config["model"] == "b:1" and run.folder.parent == computers.root / "results/study/ws24"
    assert run.config["imported"]["folder"] == "from_server"
    assert computers.contents() == before  # The copy on this computer is only read
    assert "Results are added" in computers.told[0] and not (computers.root / "results/study/.incoming").exists()
    keys(CTRL_U + str(computers.source) + ENTER)
    assert add_results.main() == 0 and "already here" in computers.told[1] and len(computers.here()) == 1


def test_a_half_finished_run_goes_on_here_under_the_name_of_this_computer(computers, keys, monkeypatch):  # noqa: F811
    monkeypatch.setattr(model_names, "same_model", lambda one, other: True)
    computers.calculate("a:27b", buildings=1)
    keys(CTRL_U + str(computers.source) + ENTER + ENTER + ENTER)  # Folder, results, yes the same model
    assert add_results.main() == 0
    [run] = computers.here()
    assert run.config["model"] == "a:latest" and run.config["imported"]["model"] == "a:27b" and run.progress == "1/3"
    model = FakeModel()
    computers.run(model, *SETTINGS, "--model", "a:latest", "--resume", output="results/study/ws24")
    [run] = computers.here()
    assert model.calls == 4 and run.finished and run.config["imported"]["model"] == "a:27b"  # Buildings 2 and 3 only
    assert "a:27b" not in (run.folder / "all_buildings_metrics.csv").read_text()


@pytest.mark.parametrize("same, asked", [(True, True), (None, True), (False, False)])
def test_only_names_that_may_be_the_same_model_are_asked(computers, monkeypatch, same, asked):
    questions = []
    monkeypatch.setattr(model_names, "same_model", lambda one, other: same)
    monkeypatch.setattr(menu, "_select", lambda message, *_, **__: questions.append(message) or False)
    run = SimpleNamespace(config={"model": "a:27b"})
    assert add_results._names([run], menu.Settings(models=["a:latest", "c:1"]), []) == {"a:27b": "a:27b"}
    assert bool(questions) == asked


@pytest.mark.parametrize("extra, reason", [
    (["--seed", "7"], "other seed, 7 and not 42"), (["--prompt-profile", "meter_indices_v1"], "other prompt"),
    (["--buildings", "1,2"], "other buildings"), (["--normal-windows", "all"], "other normal windows"),
])
def test_results_that_cannot_be_compared_say_why(computers, keys, extra, reason):  # noqa: F811
    computers.calculate("b:1", *extra)
    keys(CTRL_U + str(computers.source) + ENTER)
    assert add_results.main() == 0
    assert reason in computers.told[0] and not computers.here()


@pytest.mark.parametrize("key, value, reason", [
    ("metrics_version", 1, "other scoring version"), ("temporal_filter", {"original_count": 5}, "other dataset"),
    ("temperature", 0.9, "other temperature"),
])
def test_older_versions_and_other_data_are_refused(computers, keys, key, value, reason):  # noqa: F811
    computers.calculate("a:latest", there=False)
    computers.calculate("b:1")
    [path] = computers.source.glob("*/*/experiment_config.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), key: value}))
    keys(CTRL_U + str(computers.source) + ENTER)
    add_results.main()
    assert reason in computers.told[0] and len(computers.here()) == 1


def test_wrong_scores_are_refused_even_with_a_mark_from_there(computers, keys):  # noqa: F811
    from energy_anomaly_detection import result_check

    computers.calculate("b:1")
    [run] = menu.find_runs(computers.source)
    assert result_check.check_run(run, LABELS) == []  # Leaves its mark
    path = run.folder / "building_2" / "building_summary.json"
    change(path, r'"overall_f1": 1.0', '"overall_f1": 0.98')
    keys(CTRL_U + str(computers.source) + ENTER + ENTER)
    assert add_results.main() == 1
    assert "1 buildings do not match" in computers.told[0] and not computers.here()


@pytest.mark.parametrize("answer, done, moved", [(ENTER, 3, 1), ("1" + ENTER, 1, 0)])
def test_the_user_chooses_when_both_computers_have_results(computers, keys, answer, done, moved):  # noqa: F811
    computers.calculate("b:1", there=False, buildings=1)
    [old] = computers.here()
    computers.calculate("b:1")
    [new] = computers.source.glob("*/*")
    new.rename(new.with_name(new.name + "_there"))
    keys(CTRL_U + str(computers.source) + ENTER + ENTER + answer)  # The fuller results are the default
    assert add_results.main() == 0
    [run] = computers.here()
    kept = list((computers.root / "results/study").glob(".replaced/*"))
    assert run.done == done and len(kept) == moved
    assert all(folder.name.startswith(old.folder.name) and (folder / "building_1/building_summary.json").is_file() for folder in kept)


def test_a_run_that_works_here_is_never_replaced(computers, keys):  # noqa: F811
    computers.calculate("b:1", there=False, buildings=1)
    computers.calculate("b:1")
    [old] = computers.here()
    [new] = menu.find_runs(computers.source)
    with open(old.folder / ".run.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        root = computers.root / "results/study"
        assert add_results.copy_run(add_results.Incoming(new, "b:1", [old]), root, computers.source) is None
        keys(CTRL_U + str(computers.source) + ENTER + ENTER)
        assert add_results.main() == 0
        assert [run.folder for run in computers.here()] == [old.folder] and not (root / ".incoming").exists()


def test_the_copied_folder_must_lie_outside_the_results(computers):
    (computers.root / "results/copy").mkdir(parents=True)
    for value in ("", "missing", "results/copy", "results", "."):
        with pytest.raises(ValueError):
            add_results.check_source(value)


def test_the_tip_can_be_pasted(computers, monkeypatch):
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 50000 10.0.0.2 22")
    monkeypatch.setattr(add_results.getpass, "getuser", lambda: "me")
    menu.save_last_run(menu.Settings(models=["a:1"], windows=[24, 48], output_root="results/my run"), finished=False)
    tip = add_results.explain_copy()
    assert "scp -r 'results/my run' me@10.0.0.2:~/from_server" in tip and "ws24, ws48" in tip


def test_names_are_compared_by_their_files(monkeypatch):
    model_names._manifest.cache_clear()
    files = {"latest": b"one", "27b": b"one", "9b": b"two"}
    monkeypatch.setattr(model_names.requests, "get", lambda address, timeout: SimpleNamespace(
        ok=address.split("/")[-1] in files, content=files.get(address.split("/")[-1])))
    found = [model_names.same_model("a:latest", other) for other in ("a:27b", "a:9b", "a:3b", "b:latest")]
    model_names._manifest.cache_clear()
    assert found == [True, False, None, False]

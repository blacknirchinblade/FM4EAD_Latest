"""Checks for resuming interrupted all-buildings experiments."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from energy_anomaly_detection.models.llm_interface import LLMInterface


RUNNER_PATH = Path(__file__).resolve().parents[1] / "experiments" / "zero_shot_llm" / "run_all_buildings.py"


class FakeModel(LLMInterface):
    """Answer every window, optionally failing once a request limit is reached."""

    def __init__(self, stop_after=None, error=None):
        super().__init__("fake")
        self.stop_after = stop_after
        self.error = error
        self.calls = 0

    def generate_response(self, prompt, max_tokens=-1, temperature=0.0, **kwargs):
        if self.stop_after is not None and self.calls >= self.stop_after:
            if self.error:
                raise self.error
            return {"success": False, "content": "ERROR: connection refused"}
        self.calls += 1
        return {"success": True, "content": '{"anomaly_indices": [3]}', "prompt_tokens": 5,
                "completion_tokens": 2, "total_tokens": 7}


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    sys.path.insert(0, str(RUNNER_PATH.parent))
    spec = importlib.util.spec_from_file_location("run_all_buildings_resume", RUNNER_PATH)
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, "ensure_ollama_ready", lambda model: True)
    monkeypatch.setattr(runner, "check_ollama_running", lambda *args: True)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    frames = []
    for building_id in (1, 2, 3):
        labels = [int(hour % 24 == 3) for hour in range(48)]
        frames.append(pd.DataFrame({
            "building_id": building_id,
            "timestamp": pd.date_range("2016-01-01", periods=48, freq="h"),
            "meter_reading": [90.0 if label else 10.0 for label in labels],
            "anomaly": labels,
        }))
    data_path = tmp_path / "data.csv"
    pd.concat(frames).to_csv(data_path, index=False)

    def run(model, *extra, output="out"):
        monkeypatch.setattr(runner, "create_model", lambda **kwargs: model)
        monkeypatch.setattr(sys, "argv", [
            "run", "--model", "fake", "--prompt-profile", "meter_indices_v1", "--api-sleep", "0",
            "--data-path", str(data_path), "--output-dir", str(tmp_path / output), *extra,
        ])
        stopped = None
        try:
            runner.main()
        except (KeyboardInterrupt, SystemExit) as error:
            stopped = type(error)(*error.args)
        # Raise a fresh exception so the old frames, and the run lock they hold, are released
        # as they would be when a real process exits.
        if stopped is not None:
            raise stopped

    return runner, run, tmp_path


def metrics(folder):
    volatile = {"completed_at", "total_processing_time", "avg_time_per_window"}
    with open(folder / "all_buildings_metrics.csv", newline="") as handle:
        return [{k: v for k, v in row.items() if k not in volatile} for row in csv.DictReader(handle)]


def only_folder(path):
    folders = list(path.iterdir())
    assert len(folders) == 1
    return folders[0]


def test_resume_matches_an_uninterrupted_run(workspace):
    _, run, tmp_path = workspace
    run(FakeModel(), output="reference")

    with pytest.raises(KeyboardInterrupt):
        run(FakeModel(stop_after=3, error=KeyboardInterrupt))
    folder = only_folder(tmp_path / "out")
    assert not (folder / "building_2" / "building_summary.json").exists()

    model = FakeModel()
    run(model, "--resume")

    assert only_folder(tmp_path / "out") == folder
    assert model.calls == 4  # Buildings 2 and 3 only
    assert metrics(folder) == metrics(only_folder(tmp_path / "reference"))
    assert len(list((folder / "interrupted").iterdir())) == 1
    summary = json.loads((folder / "experiment_summary.json").read_text())
    assert len(summary["per_building_results"]) == 3
    assert len(json.loads((folder / "experiment_config.json").read_text())["resumed_at"]) == 1


def test_thinking_starts_warmer_and_a_continued_run_keeps_its_temperature(workspace, monkeypatch):
    runner, run, tmp_path = workspace
    monkeypatch.setattr(runner, "resolve_thinking_mode", lambda model, mode: mode)

    class Recorder(FakeModel):
        def generate_response(self, prompt, max_tokens=-1, temperature=0.0, **kwargs):
            used.append(temperature)
            return super().generate_response(prompt, max_tokens, temperature, **kwargs)

    for output, mode, expected in (("off", "off", 0.1), ("on", "on", 0.6)):
        used = []
        run(Recorder(), "--thinking", mode, "--max-buildings", "1", output=output)
        config_path = only_folder(tmp_path / output) / "experiment_config.json"
        config = json.loads(config_path.read_text())
        assert set(used) == {expected} == {config["temperature"]}

    del config["temperature"]  # As saved by a run from before this setting existed
    config_path.write_text(json.dumps(config))
    used = []
    run(Recorder(), "--thinking", "on", "--resume", output="on")
    assert len(used) == 4 and set(used) == {0.1}
    assert json.loads(config_path.read_text())["temperature"] == 0.1


def test_finished_trial_can_be_extended_and_is_never_shrunk(workspace):
    _, run, tmp_path = workspace
    run(FakeModel(), "--max-buildings", "1")
    model = FakeModel()
    run(model, "--resume")
    assert model.calls == 4

    model = FakeModel()
    run(model, "--resume", "--max-buildings", "1")
    assert model.calls == 0
    assert len(metrics(only_folder(tmp_path / "out"))) == 3


def test_different_settings_start_a_new_experiment(workspace):
    _, run, tmp_path = workspace
    run(FakeModel(), "--max-buildings", "1")
    run(FakeModel(), "--resume", "--max-buildings", "1", "--window-size", "48")
    assert len(list((tmp_path / "out").iterdir())) == 2


def test_server_outage_is_not_saved_as_a_completed_building(workspace, monkeypatch):
    runner, run, tmp_path = workspace
    monkeypatch.setattr(runner, "check_ollama_running", lambda *args: False)
    with pytest.raises(SystemExit) as stopped:
        run(FakeModel(stop_after=3))
    assert stopped.value.code == 1
    folder = only_folder(tmp_path / "out")
    assert set(runner.load_completed_buildings(folder)) == {1}

    monkeypatch.setattr(runner, "check_ollama_running", lambda *args: True)
    run(FakeModel(), "--resume")
    assert set(runner.load_completed_buildings(folder)) == {1, 2, 3}


def test_changed_dataset_is_not_resumed(workspace):
    _, run, tmp_path = workspace
    run(FakeModel(), "--max-buildings", "1")
    data = pd.read_csv(tmp_path / "data.csv")
    data.iloc[:-24].to_csv(tmp_path / "data.csv", index=False)
    with pytest.raises(SystemExit) as stopped:
        run(FakeModel(), "--resume")
    assert stopped.value.code == 1


def test_runs_with_and_without_a_seed_are_never_mixed(workspace):
    _, run, tmp_path = workspace
    run(FakeModel(), "--max-buildings", "1")
    config_path = only_folder(tmp_path / "out") / "experiment_config.json"
    config = json.loads(config_path.read_text())
    assert config.pop("seed") == 42
    config_path.write_text(json.dumps(config))  # As saved by an earlier version

    model = FakeModel()
    run(model, "--resume", "--seed", "none")  # Continues it
    assert model.calls == 4 and only_folder(tmp_path / "out") == config_path.parent
    config_path.parent.rename(tmp_path / "out" / "earlier")  # Folder names only differ by the second
    run(FakeModel(), "--resume", "--max-buildings", "1")  # The seed starts another experiment
    assert len(list((tmp_path / "out").iterdir())) == 2


class FailingModel(FakeModel):
    """Give no usable answer to the calls with these numbers."""

    def __init__(self, *failing):
        super().__init__()
        self.failing = failing

    def generate_response(self, prompt, max_tokens=-1, temperature=0.0, **kwargs):
        answer = super().generate_response(prompt, max_tokens, temperature, **kwargs)
        return {**answer, "content": "I cannot help"} if self.calls in self.failing else answer


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_only_failed_windows_are_redone(workspace):
    _, run, tmp_path = workspace
    run(FakeModel(), output="reference")
    # Three attempts each: window 1 of building 1 and window 0 of building 3
    run(FailingModel(2, 3, 4, 7, 8, 9))
    folder = only_folder(tmp_path / "out")
    errors = [int(row["total_errors"]) for row in metrics(folder)]
    assert errors == [1, 0, 1]
    before = read_lines(folder / "building_1" / "window_predictions.jsonl")
    untouched = (folder / "building_2" / "building_summary.json").read_bytes()

    model = FakeModel()
    run(model, "--redo-failed")

    assert model.calls == 2  # Only the failed windows
    assert metrics(folder) == metrics(only_folder(tmp_path / "reference"))
    assert (folder / "building_2" / "building_summary.json").read_bytes() == untouched
    after = read_lines(folder / "building_1" / "window_predictions.jsonl")
    for key in ("predictions", "total_tokens", "retry_count"):
        assert after[0][key] == before[0][key]
    assert after[0]["processing_time_seconds"] >= before[0]["processing_time_seconds"]
    config = json.loads((folder / "experiment_config.json").read_text())
    assert config["seed"] == 42
    assert [(entry["windows"], entry["still_failed"]) for entry in config["redone"]] == [
        ({"1": [1], "3": [0]}, {"1": 0, "3": 0})]
    summary = json.loads((folder / "experiment_summary.json").read_text())
    assert sum(building["total_errors"] for building in summary["per_building_results"]) == 0
    assert len(list((folder / "interrupted").iterdir())) == 2

    again = FakeModel()
    run(again, "--redo-failed")
    assert again.calls == 0


def test_a_redo_that_fails_or_stops_keeps_the_saved_results(workspace):
    _, run, tmp_path = workspace
    run(FailingModel(2, 3, 4))
    folder = only_folder(tmp_path / "out")
    saved = {path: path.read_bytes() for path in (folder / "building_1").iterdir()}

    with pytest.raises(KeyboardInterrupt):
        run(FakeModel(stop_after=0, error=KeyboardInterrupt), "--redo-failed")
    assert {path: path.read_bytes() for path in (folder / "building_1").iterdir()} == saved

    run(FailingModel(1, 2, 3), "--redo-failed")
    assert {path: path.read_bytes() for path in (folder / "building_1").iterdir()} == saved

    model = FakeModel()
    run(model, "--redo-failed")
    assert model.calls == 1
    config = json.loads((folder / "experiment_config.json").read_text())
    assert [entry["still_failed"] for entry in config["redone"]] == [{"1": 1}, {"1": 0}]


def test_redo_stops_when_the_prompt_has_changed(workspace):
    _, run, tmp_path = workspace
    run(FailingModel(2, 3, 4))
    folder = only_folder(tmp_path / "out")
    log = folder / "building_1" / "llm_interactions.jsonl"
    log.write_text("".join(json.dumps({**line, "full_prompt": "old"}) + "\n" for line in read_lines(log)))
    model = FakeModel()
    with pytest.raises(SystemExit) as stopped:
        run(model, "--redo-failed")
    assert stopped.value.code == 2 and model.calls == 0
    assert (folder / "building_1" / "building_summary.json").is_file()


def test_redo_needs_an_earlier_experiment(workspace):
    _, run, tmp_path = workspace
    with pytest.raises(SystemExit):
        run(FakeModel(), "--redo-failed")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("name, content", [
    ("building_summary.json", b""), ("building_summary.json", b"\0" * 300), ("predictions_detailed.csv", b""),
    ("window_predictions.jsonl", b""), ("llm_interactions.jsonl", b""), ("windows.csv", b"window\n" + b"\0" * 9000),
])
def test_a_building_damaged_by_a_crash_runs_again(workspace, name, content):
    _, run, tmp_path = workspace
    run(FakeModel(), output="reference")
    with pytest.raises(KeyboardInterrupt):
        run(FakeModel(stop_after=4, error=KeyboardInterrupt))
    folder = only_folder(tmp_path / "out")
    (folder / "building_2" / name).write_bytes(content)
    model = FakeModel()
    run(model, "--resume")
    assert model.calls == 4  # Buildings 2 and 3; building 1 is fine
    assert metrics(folder) == metrics(only_folder(tmp_path / "reference"))
    [kept] = (folder / "interrupted").glob("building_2_*")
    assert (kept / name).read_bytes() == content


def test_a_building_counts_as_finished_only_when_its_files_are_on_the_disk(workspace, monkeypatch):
    runner, run, tmp_path = workspace
    from energy_anomaly_detection.utils import safe_files

    order = []
    fsync, replace = safe_files.os.fsync, safe_files.os.replace
    monkeypatch.setattr(safe_files.os, "fsync", lambda file: order.append(safe_files.os.readlink(f"/proc/self/fd/{file}")) or fsync(file))
    monkeypatch.setattr(safe_files.os, "replace", lambda old, new: order.append(f"done {new}") or replace(old, new))
    run(FakeModel(), "--max-buildings", "1")
    building = only_folder(tmp_path / "out") / "building_1"
    done = order.index(f"done {building / 'building_summary.json'}")
    for path in building.iterdir():
        assert str(path if path.name != "building_summary.json" else f"{path}.tmp") in order[:done]

"""Tests for unified CLI routing."""

from robust_anomaly_detection import cli


def test_help_is_available(capsys):
    assert cli.main(["--help"]) == 0
    assert "experiment" in capsys.readouterr().out


def test_experiment_command_forwards_arguments(monkeypatch):
    observed = []
    monkeypatch.setattr(cli, "_run", lambda command: observed.extend(command) or 0)

    result = cli.main(["experiment", "run", "--", "--model", "llama3:8b"])

    assert result == 0
    assert observed[-2:] == ["--model", "llama3:8b"]
    assert observed[1].endswith("run_all_buildings_test.py")


def test_evaluate_command_routes_to_metric_script(monkeypatch):
    observed = []
    monkeypatch.setattr(cli, "_run", lambda command: observed.extend(command) or 0)

    assert cli.main(["evaluate", "--", "--help"]) == 0
    assert observed[1].endswith("recalculate_vus_metrics.py")
    assert observed[-1] == "--help"


def test_data_build_help_is_forwarded(monkeypatch):
    observed = []
    monkeypatch.setattr(cli, "_run", lambda command, **kwargs: observed.extend(command) or 0)

    assert cli.main(["data", "build", "--", "--help"]) == 0
    assert observed[1].endswith("new_data/create_dataset.py")
    assert observed[-1] == "--help"


def test_exec_requires_command():
    try:
        cli.main(["exec"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("missing exec command should fail")

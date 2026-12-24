"""Tests for unified CLI routing."""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


from energy_anomaly_detection import cli


def test_help_is_available(capsys):
    assert cli.main(["--help"]) == 0
    assert "experiment" in capsys.readouterr().out


def test_experiment_command_forwards_arguments(monkeypatch):
    observed = []
    monkeypatch.setattr(cli, "_run", lambda command, **kwargs: observed.extend(command) or 0)

    result = cli.main(["experiment", "run", "--", "--model", "llama3:8b"])

    assert result == 0
    assert observed[-2:] == ["--model", "llama3:8b"]
    assert observed[1].endswith("run_all_buildings.py")


def test_experiment_validation_routes_to_existing_runner(monkeypatch):
    observed = []
    monkeypatch.setattr(cli, "_run", lambda command, **kwargs: observed.extend(command) or 0)

    assert cli.main(["experiment", "validate", "--", "--quick"]) == 0
    assert observed[1].endswith("validate_setup.py")
    assert observed[-1] == "--quick"


def test_evaluate_command_routes_to_metric_script(monkeypatch):
    observed = []
    monkeypatch.setattr(cli, "_run", lambda command, **kwargs: observed.extend(command) or 0)

    assert cli.main(["evaluate", "--", "--help"]) == 0
    assert observed[1].endswith("recalculate_vus_metrics.py")
    assert observed[-1] == "--help"


def test_data_build_help_is_forwarded(monkeypatch):
    observed = []
    monkeypatch.setattr(cli, "_run", lambda command, **kwargs: observed.extend(command) or 0)

    assert cli.main(["data", "build", "--", "--help"]) == 0
    assert observed[1].endswith("scripts/dataset/build_dataset.py")
    assert observed[-1] == "--help"


def test_data_split_help_is_forwarded(monkeypatch):
    observed = []
    monkeypatch.setattr(cli, "_run", lambda command, **kwargs: observed.extend(command) or 0)

    assert cli.main(["data", "split", "--", "--help"]) == 0
    assert observed[1].endswith("scripts/dataset/split_dataset.py")
    assert observed[-1] == "--help"


def test_exec_requires_command():
    try:
        cli.main(["exec"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("missing exec command should fail")


def test_commands_displays_workflow_catalog(capsys):
    assert cli.main(["commands"]) == 0
    assert "experiment run" in capsys.readouterr().out


def test_debug_flag_is_removed_from_forwarded_runner_args(monkeypatch):
    observed = []
    debug_values = []

    def capture(command, **kwargs):
        observed.extend(command)
        debug_values.append(kwargs["debug"])
        return 0

    monkeypatch.setattr(cli, "_run", capture)
    assert cli.main(["--debug", "experiment", "run", "--", "--quick"]) == 0
    assert observed[-1] == "--quick"
    assert debug_values == [True]


def test_interactive_menu_dispatches_selected_workflow(monkeypatch):
    answers = iter(["5", "--quick"])
    monkeypatch.setattr(cli.Prompt, "ask", lambda *args, **kwargs: next(answers))
    observed = []
    monkeypatch.setattr(cli, "_run", lambda command, **kwargs: observed.extend(command) or 0)

    assert cli.main(["menu"]) == 0
    assert observed[1].endswith("validate_setup.py")
    assert observed[-1] == "--quick"


def test_missing_executable_returns_actionable_error(capsys):
    assert cli._run(["/path/that/does/not/exist"]) == 127
    assert "Command could not start" in capsys.readouterr().err


def test_signal_exit_reports_signal_name(monkeypatch, capsys):
    monkeypatch.setattr(cli.subprocess, "run", lambda *args, **kwargs: type("Result", (), {"returncode": -11})())
    assert cli._run(["runner"]) == -11
    assert "SIGSEGV" in capsys.readouterr().err

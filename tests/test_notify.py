"""Checks for email alerts. Nothing is sent outside this computer."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import smtplib
import socket

import pytest

from energy_anomaly_detection import menu
from energy_anomaly_detection.utils import notify


@pytest.fixture(autouse=True)
def private_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(notify, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(notify, "PROJECT_ROOT", tmp_path)
    for name in ("ALERT_EMAIL", "SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD"):
        monkeypatch.delenv(name, raising=False)


class FakeMailServer:
    log: list = []
    refuse = False

    def __init__(self, host, port, timeout):
        self.log.append(("connect", host, port))

    def __enter__(self):
        return self

    def __exit__(self, *details):
        pass

    def starttls(self, context):
        self.log.append("encrypt")

    def login(self, user, password):
        if self.refuse:
            raise smtplib.SMTPAuthenticationError(535, b"bad password for me@example.com")
        self.log.append(("login", user, password))

    def send_message(self, mail):
        self.log.append(("send", mail["To"], mail["Subject"], mail.get_content().strip()))


@pytest.fixture
def mail(monkeypatch):
    monkeypatch.setattr(FakeMailServer, "log", [])
    monkeypatch.setattr(FakeMailServer, "refuse", False)
    monkeypatch.setattr(notify.smtplib, "SMTP", FakeMailServer)
    menu.save_alert_settings({"SMTP_HOST": "mail.example.com", "SMTP_USER": "me@example.com",
                              "SMTP_PASSWORD": "it's a #pass word"})
    return FakeMailServer


def test_nothing_is_sent_without_an_address(mail, monkeypatch):
    assert notify.send("title", "message") is None
    assert notify.main(["title"]) == 0
    menu.save_alert_settings({"ALERT_EMAIL": "me@example.com"})
    monkeypatch.setenv("ALERT_EMAIL", "")  # Left empty for this run
    assert notify.send("title", "message") is None
    assert mail.log == []


def test_email_is_encrypted_before_login(mail):
    assert notify.send("title", "message", "you@example.com") == "sent"
    assert mail.log == [("connect", "mail.example.com", 587), "encrypt",
                        ("login", "me@example.com", "it's a #pass word"),
                        ("send", "you@example.com", "title", f"message\n\nComputer: {socket.gethostname()}")]


def test_failures_are_explained_without_private_details(mail, monkeypatch, capsys):
    mail.refuse = True
    monkeypatch.setenv("ALERT_EMAIL", "you@example.com")
    assert notify.main(["title"]) == 1
    shown = capsys.readouterr().err
    assert "refused the account or password" in shown and "@" not in shown


def test_saving_and_removing_the_account_keeps_other_secrets():
    notify.ENV_FILE.write_text("GEMINI_API_KEY=abc\n")
    menu.save_alert_settings({"SMTP_PASSWORD": "secret"})
    assert notify.ENV_FILE.stat().st_mode & 0o777 == 0o600
    assert notify.dotenv_values(notify.ENV_FILE) == {"GEMINI_API_KEY": "abc", "SMTP_PASSWORD": "secret"}
    menu.save_alert_settings({"SMTP_PASSWORD": "", "SMTP_HOST": ""})
    assert notify.dotenv_values(notify.ENV_FILE) == {"GEMINI_API_KEY": "abc"}


def save_run(folder, stamp, buildings, model="m:1"):
    for number, building in enumerate(buildings):
        path = folder / f"building_{number}"
        path.mkdir(parents=True)
        (path / "building_summary.json").write_text(json.dumps(building))
    (folder / "experiment_config.json").write_text(json.dumps(
        {"model": model, "window_size": 24, "thinking_mode": "off", "timestamp": stamp, "buildings_selected": 3}))


def test_summary_shows_scores_and_folder_of_the_newest_run(tmp_path, mail):
    root = tmp_path / "study" / "ws24"
    save_run(root / "old", "20260101_000000", [{"overall_f1": 0.1}])
    save_run(root / "other", "20260301_000000", [{"overall_f1": 0.9}], model="n:1")
    save_run(root / "new", "20260201_000000", [
        {"overall_f1": 0.4, "overall_precision": 0.5, "overall_recall": 0.3, "overall_range_f_score": 0.2,
         "windows_processed": 1500, "total_errors": 2, "total_processing_time": 3600,
         "normal_windows_tested": 10, "normal_windows_flagged": 1},
        {"overall_f1": 0.6, "overall_precision": 0.7, "overall_recall": 0.5, "overall_range_f_score": 0.4,
         "windows_processed": 500},
        {"overall_f1": 0.0, "windows_processed": 0},  # No anomalies, so not part of the mean
    ])
    menu.save_alert_settings({"ALERT_EMAIL": "me@example.com"})
    assert notify.main(["m:1: finished", "--results", "study", "--model", "m:1"]) == 0
    text = mail.log[-1][3]
    assert "F1 0.500   Precision 0.600   Recall 0.400   Range F1 0.300" in text
    assert "Buildings: 3 of 3, windows: 2,000, failed windows: 2, model time: 1:00:00" in text
    assert "False alarms: 10.0% of 10 normal windows" in text
    assert f"Folder: {root / 'new'}\n" in text
    assert "all_buildings_metrics.csv" in text and "Computer: " in text
    assert text.count("Folder: ") == 1


def test_summary_survives_missing_and_broken_results(tmp_path):
    assert notify.describe_results(tmp_path / "none", "m:1") == f"Results folder: {tmp_path / 'none'}"
    folder = tmp_path / "study" / "ws24" / "run"
    save_run(folder, "20260101_000000", [{"overall_f1": 0.5}])
    (folder / "building_0" / "building_summary.json").write_text('{"overall')
    text = notify.describe_results(tmp_path / "study", "m:1")
    assert "F1" not in text and f"Folder: {folder}" in text

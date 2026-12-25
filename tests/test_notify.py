"""Checks for email alerts. Nothing is sent outside this computer."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import smtplib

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
                        ("send", "you@example.com", "title", "message")]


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


def test_summary_uses_the_newest_run_and_counts_failures(tmp_path):
    def save(name, stamp, f1, errors, model="m:1"):
        folder = tmp_path / "study" / "ws24" / name / "building_1"
        folder.mkdir(parents=True)
        (folder / "building_summary.json").write_text(json.dumps({"overall_f1": f1, "total_errors": errors}))
        (folder.parent / "experiment_config.json").write_text(json.dumps(
            {"model": model, "window_size": 24, "thinking_mode": "off", "timestamp": stamp}))

    save("old", "20260101_000000", 0.1, 0)
    save("new", "20260201_000000", 0.5, 2)
    save("other", "20260301_000000", 0.9, 0, model="n:1")
    assert notify.describe_results(tmp_path / "study", "m:1") == "24h, thinking off: F1 0.500, 1 buildings, 2 failed windows"

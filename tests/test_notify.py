"""Checks for email alerts. Nothing is sent outside this computer."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import fcntl
import json
import logging
import os
import smtplib
import socket
import time

import pytest

from energy_anomaly_detection import menu
from energy_anomaly_detection.plan import Cell, Score
from energy_anomaly_detection.utils import computer_usage, mail_page, notify


@pytest.fixture(autouse=True)
def private_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(notify, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(notify, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(notify, "STATUS_FILE", tmp_path / "results" / ".status_mail")
    monkeypatch.setattr(menu, "saved_roots", lambda: [tmp_path / "study"])
    monkeypatch.setattr(menu, "LAST_RUN", tmp_path / "none.json")
    monkeypatch.setattr(computer_usage, "read_usage", lambda: [computer_usage.Usage(0, "RTX 5090", 97, 21, 32, 66, 410, 575)])
    for name in ("ALERT_EMAIL", "ALERT_HOURS", "SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD"):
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
        self.log.append(("send", mail["To"], mail["Subject"], mail.get_body(("plain",)).get_content(), mail.get_body(("html",)).get_content()))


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
    assert mail.log[:3] == [("connect", "mail.example.com", 587), "encrypt", ("login", "me@example.com", "it's a #pass word")]
    assert mail.log[3][:3] == ("send", "you@example.com", f"FM4EAD | INFO | title | {socket.gethostname()}")
    assert all("message" in content for content in mail.log[3][3:])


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
    assert notify.main(["m:1, 24h", "--status", "finished", "--results", "study", "--model", "m:1"]) == 0
    _, _, subject, text, page = mail.log[-1]
    assert subject == f"FM4EAD | FINISHED | m:1, 24h | {socket.gethostname()}"
    assert "F1 0.500   Precision 0.600   Recall 0.400   Range F1 0.300" in text
    assert "Buildings: 3 of 3 (100%), windows: 2,000, failed windows: 2, model time: 1 h 0 min" in text
    assert "False alarms: 10.0% of 10 normal windows" in text
    assert f"Folder: {root / 'new'}\n" in text and text.count("Folder: ") == 1
    assert "all_buildings_metrics.csv" in text and "RTX 5090, 97% busy" in text
    for part in ("FM4EAD", "0.500", "0.300", "Folder: ws24/new", str(tmp_path / "study"), "2,000 windows", "97% busy"):
        assert part in page


def test_the_last_model_says_that_all_runs_are_finished(tmp_path, mail):
    menu.save_alert_settings({"ALERT_EMAIL": "me@example.com"})
    folder = tmp_path / "study" / "ws24" / "run"
    save_run(folder, "20260101_000000", [{"overall_f1": 0.5}] * 3)
    (folder / "experiment_summary.json").write_text("{}")
    assert notify.send("m:1, 24h", status="finished", results=(tmp_path / "study", "m:1")) == "sent"
    assert "| ALL FINISHED |" in mail.log[-1][2]


def test_missing_and_broken_results_do_not_stop_an_alert(tmp_path, mail, monkeypatch):
    menu.save_alert_settings({"ALERT_EMAIL": "me@example.com"})
    assert notify.describe_results(tmp_path / "none", "m:1") == []
    folder = tmp_path / "study" / "ws24" / "run"
    save_run(folder, "20260101_000000", [{"overall_f1": 0.5}])
    (folder / "building_0" / "building_summary.json").write_text('{"overall')
    assert notify.describe_results(tmp_path / "study", "m:1")[0]["f1"] is None
    monkeypatch.setattr(notify, "_add_dashboard", lambda *arguments: 1 / 0)
    assert notify.send("m:1, 24h", status="failed", results=(tmp_path / "study", "m:1")) == "sent"
    assert "| FAILED | m:1, 24h |" in mail.log[-1][2]


def test_status_email_describes_every_running_experiment(tmp_path, mail):
    menu.save_alert_settings({"ALERT_EMAIL": "me@example.com"})
    assert notify.send_status() is None  # Nothing runs
    folder = tmp_path / "study" / "ws24" / "run"
    save_run(folder, "20260101_000000", [{"overall_f1": 0.5, "overall_range_f_score": 0.6, "total_llm_calls": 9}], model="<m>:1")
    (folder / ".live.json").write_text(json.dumps({"mean_f1": 0.5, "mean_range_f1": 0.6, "answers": 900, "failed": 7, "parallel": 14,
                                                   "tokens_per_second": 446, "time_left": "3 h left", "last_answer": time.time()}))
    with open(folder / ".run.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert notify.main(["--send-status"]) == 0
    _, _, subject, text, page = mail.log[-1]
    assert subject == f"FM4EAD | RUNNING | <m>:1 24h, 33% done | {socket.gethostname()}"
    for part in ("1 of 3 (33%)", "F1 0.500, Range F1 0.600", "900, 7 failed", "446 tokens/s", "14 windows at once", "3 h left"):
        assert part in text and part in page
    assert "<m>" not in page and "&lt;m&gt;:1" in page


def test_a_long_plan_stays_readable():
    cells = [Cell(f"m:{number}", "off", 24, "waiting") for number in range(100)]
    cells[70] = Cell("best:1", "off", 24, "finished", 1, Score(0.61, 0.7, 0, 50))
    cells[80] = Cell("busy:1", "off", 24, "running", 0.4, Score(0.9, 0.7, 3, 50))
    report = mail_page.Report(cells=cells, time_left="about 3 h left, ends Mon 04 Jan 13:04")
    for content in (mail_page.as_text("running", "t", "", report), mail_page.as_html("running", "t", "", report)):
        assert "best:1" in content and "busy:1" in content and "m:1," not in content
        assert "98 waiting" in content and "bout 3 h left, ends Mon 04 Jan" in content
    assert mail_page.as_html("running", "t", "", report).count("font-weight:bold;\">0.610") == 1  # Unfinished runs cannot be the best


def test_status_emails_keep_their_rhythm_over_several_runs():
    def set_age(hours):
        moment = time.time() - hours * 3600
        os.utime(notify.STATUS_FILE, (moment, moment))

    assert not notify.status_is_due(6)  # The first run only starts the time
    set_age(5.9)
    assert not notify.status_is_due(6)
    set_age(6.01)
    assert notify.status_is_due(6)
    assert not notify.status_is_due(6)  # Another GPU already sent it
    set_age(50)
    assert not notify.status_is_due(6)  # Nothing ran for days, so it starts again


@pytest.mark.parametrize("value, hours", [("", 6), ("12", 12), ("0", 0), ("often", 6)])
def test_status_hours_can_be_changed(value, hours):
    menu.save_alert_settings({"ALERT_HOURS": value})
    assert notify.status_hours() == hours


def test_no_status_emails_without_an_address_or_when_off(mail, monkeypatch):
    started = []
    monkeypatch.setattr(notify.threading, "Thread", lambda **options: started.append(1) or type("T", (), {"start": lambda self: None})())
    notify.start_status_mails(logging.getLogger("test"))
    menu.save_alert_settings({"ALERT_EMAIL": "me@example.com", "ALERT_HOURS": "0"})
    notify.start_status_mails(logging.getLogger("test"))
    assert not started
    menu.save_alert_settings({"ALERT_HOURS": "6"})
    notify.start_status_mails(logging.getLogger("test"))
    assert started

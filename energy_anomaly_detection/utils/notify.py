"""Send an email when an experiment finishes or fails, and every few hours while it runs.

Nothing is sent unless ALERT_EMAIL holds an address. The sending account comes
from SMTP_HOST, SMTP_PORT, SMTP_USER and SMTP_PASSWORD. All of them can be set
in the environment or in the private .env file; the environment wins, and an
empty ALERT_EMAIL turns alerts off for one run.
"""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import argparse
import fcntl
import json
import logging
import os
import smtplib
import socket
import ssl
import subprocess
import sys
import threading
import time
from email.message import EmailMessage
from pathlib import Path
from statistics import fmean
from typing import Any

from dotenv import dotenv_values

from energy_anomaly_detection.utils import mail_page
from energy_anomaly_detection.utils.time_left import format_duration

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
TIMEOUT = 15
STATUS_HOURS = 6  # Between two status emails of a running experiment; ALERT_HOURS changes it and 0 turns them off
STATUS_FILE = PROJECT_ROOT / "results" / ".status_mail"  # Its time is that of the last status email


def read_settings() -> dict[str, str]:
    values = {**dotenv_values(ENV_FILE), **os.environ}
    return {key: value for key, value in values.items() if value}


def _send_email(settings: dict[str, str], subject: str, text: str, page: str) -> None:
    mail = EmailMessage()
    mail["Subject"] = subject
    mail["From"] = settings.get("SMTP_USER", settings["ALERT_EMAIL"])
    mail["To"] = settings["ALERT_EMAIL"]
    mail.set_content(text)
    mail.add_alternative(page, subtype="html")
    port = int(settings.get("SMTP_PORT", 587))
    context = ssl.create_default_context()
    if port == 465:
        connection = smtplib.SMTP_SSL(settings["SMTP_HOST"], port, timeout=TIMEOUT, context=context)
    else:
        connection = smtplib.SMTP(settings["SMTP_HOST"], port, timeout=TIMEOUT)
    with connection as server:
        if port != 465:
            server.starttls(context=context)  # Never send the password unencrypted
        if "SMTP_USER" in settings and "SMTP_PASSWORD" in settings:
            server.login(settings["SMTP_USER"], settings["SMTP_PASSWORD"])
        server.send_message(mail)


def send(title: str, message: str = "", address: str | None = None, status: str = "info",
         results: tuple[Path, str] | None = None) -> str | None:
    """Email ``address``, or ALERT_EMAIL when it is not given. Never raises.

    ``status`` is one of mail_page.STATUS. ``results`` is a results folder and the model to describe.

    Returns "sent", None when alerts are off, or the reason for a failure.
    """
    settings = read_settings()
    if address:
        settings["ALERT_EMAIL"] = address
    if "ALERT_EMAIL" not in settings:
        return None
    if "SMTP_HOST" not in settings:
        return "no sending account is set up"
    try:
        report = read_report(results, everything=status != "test")
        if status == "finished" and report.cells and all(cell.state == "finished" for cell in report.cells):
            status = "all"
        content = (status, title, message, report)
        _send_email(settings, mail_page.subject(status, title), mail_page.as_text(*content), mail_page.as_html(*content))
    except smtplib.SMTPAuthenticationError:
        return "the mail server refused the account or password"
    except smtplib.SMTPServerDisconnected:
        return "the mail server closed the connection, often because of a wrong account or password"
    except Exception as error:  # A failed alert must never affect an experiment
        return f"the mail server could not be used ({type(error).__name__})"
    return "sent"


def scored_buildings(folder: Path) -> list[dict]:
    """Read the finished buildings whose scores count: those where the model was called."""
    buildings = []
    for path in folder.glob("building_*/building_summary.json"):
        try:
            building = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if building.get("windows_processed", 1):
            buildings.append(building)
    return buildings


def describe_run(folder: Path, config: dict) -> dict[str, Any]:
    """Summarize one experiment: scores, counts and where it is saved."""
    buildings = scored_buildings(folder)

    def total(key: str) -> float:
        return sum(building.get(key) or 0 for building in buildings)

    def mean(key: str) -> float | None:
        return fmean(building.get(key) or 0 for building in buildings) if buildings else None

    tested = total("normal_windows_tested")
    return {"window": config["window_size"], "mode": config.get("thinking_mode", "default"),
            "f1": mean("overall_f1"), "precision": mean("overall_precision"), "recall": mean("overall_recall"),
            "range_f1": mean("overall_range_f_score"),
            "done": sum(1 for _ in folder.glob("building_*/building_summary.json")), "total": config.get("buildings_selected"),
            "windows": total("windows_processed"), "failed": total("total_errors"),
            "time": format_duration(total("total_processing_time")),
            "false_alarms": f"{total('normal_windows_flagged') / tested:.1%} of {tested:,} normal windows" if tested else "",
            "folder": folder.resolve()}


def describe_results(root: Path, model: str) -> list[dict[str, Any]]:
    """Summarize the newest experiments of ``model`` below ``root``, by window size and thinking mode."""
    newest: dict[tuple, tuple[str, Path, dict]] = {}
    for path in root.glob("ws*/*/experiment_config.json"):
        try:
            config = json.loads(path.read_text())
            if config["model"] != model:
                continue
            key = (config["window_size"], config.get("thinking_mode", "default"))
            stamp = max([config["timestamp"], *config.get("resumed_at", [])])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if key not in newest or stamp > newest[key][0]:
            newest[key] = (stamp, path.parent, config)
    return [describe_run(folder, config) for _, (_, folder, config) in sorted(newest.items())]


def read_report(results: tuple[Path, str] | None = None, everything: bool = True) -> mail_page.Report:
    """Collect what an email shows. The alert matters more than its tables, so a part that cannot be read is left out."""
    report = mail_page.Report(computer=[("Name", socket.gethostname())])
    if results:
        root, model = PROJECT_ROOT / results[0], results[1]
        report.computer.append(("Results folder", str(root.resolve())))
        try:
            report.results = describe_results(root, model)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if everything:
        try:
            _add_dashboard(report, results[1] if results else None)
        except Exception:
            pass
    return report


def _add_dashboard(report: mail_page.Report, model: str | None) -> None:
    """Add the runs, problems and usage that the dashboard shows now."""
    from energy_anomaly_detection import dashboard, menu
    from energy_anomaly_detection.plan import Cell

    now = dashboard.Reader().read()
    report.running, report.problems = now.running, now.problems
    models = {state.get("model") for state in now.running} | ({model} if model else set())
    if now.plan and models <= {cell.model for cell in now.plan.cells}:
        report.cells, report.time_left = [cell for cell in now.plan.cells if cell.state != "left out"], now.plan.time_left
    else:  # Started without the menu, so there is no plan; show what these models have
        report.cells = [Cell(run.config["model"], run.config.get("thinking_mode", "default"), run.config["window_size"],
                             "running" if run.running else "finished" if run.finished else "stopped", run.done / run.total if run.total else 0, score)
                        for run, score in now.scores if run.config.get("model") in models]
    for gpu in now.usage.gpus:
        facts = [f"{gpu.busy:.0f}% busy" if gpu.busy is not None else "", f"{gpu.memory:.0f} of {gpu.total:.0f} GB" if gpu.memory is not None and gpu.total else "",
                 f"{gpu.heat:.0f}°C" if gpu.heat is not None else ""]
        report.computer.append((f"GPU {gpu.index}", ", ".join([gpu.name, *filter(None, facts)])))
    report.computer.append(("Free disk", menu.describe_disk()))


# Status emails while an experiment runs

def status_hours() -> float:
    """Return the hours between two status emails, or 0 for none."""
    try:
        return max(0.0, float(read_settings().get("ALERT_HOURS", STATUS_HOURS)))
    except ValueError:
        return STATUS_HOURS


def status_is_due(hours: float) -> bool:
    """Tell if a status email must be sent now, and count it as sent.

    All runs of this computer share one file, so runs on several GPUs send one email together
    and the next window size continues the time of the one before.
    """
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATUS_FILE, "a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        file.seek(0)
        started = not file.read()
        waited = time.time() - STATUS_FILE.stat().st_mtime
        # After a long time without a run, the time starts again with this one
        if not started and waited < hours * 3600:
            return False
        file.truncate(0)
        file.write("The time of this file is the time of the last status email.\n")
        file.flush()
        os.utime(STATUS_FILE)
        return not started and waited < hours * 3600 + 3600


def send_status() -> str | None:
    """Email how far every running experiment is."""
    report = read_report()
    if not report.running:
        return None
    first = report.running[0]
    if len(report.running) == 1:
        done, total = first.get("done") or 0, first.get("total")
        title = f"{first.get('model')} {first.get('window_size')}h, " + (f"{done / total:.0%} done" if total else f"{done} buildings done")
    else:
        title = f"{len(report.running)} runs: " + ", ".join(f"{state.get('model')} {state.get('window_size')}h" for state in report.running)
    return send(title, f"This is the regular status, sent every {status_hours():g} hours while something runs.", status="running")


def start_status_mails(logger: logging.Logger) -> None:
    """Send a status email every few hours until this program ends. Without an address, nothing happens."""
    settings, hours = read_settings(), status_hours()
    if not hours or not {"ALERT_EMAIL", "SMTP_HOST"} <= settings.keys():
        return

    def watch() -> None:
        while True:
            try:
                if status_is_due(hours):
                    # A program of its own, so that reading all results does not slow down the experiment
                    sent = subprocess.run([sys.executable, "-m", "energy_anomaly_detection.utils.notify", "--send-status"],
                                          cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
                    if sent.returncode:
                        logger.warning(sent.stderr.strip()[-300:])
            except (OSError, subprocess.SubprocessError) as error:
                logger.warning(f"The status email was not sent ({type(error).__name__})")
            time.sleep(60)

    threading.Thread(target=watch, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="./start.sh notify", description="Email an alert to ALERT_EMAIL.")
    parser.add_argument("title", nargs="?", default="")
    parser.add_argument("message", nargs="?", default="")
    parser.add_argument("--status", choices=list(mail_page.STATUS), default="info", help="What happened; shown in the subject and as a colour")
    parser.add_argument("--results", type=Path, help="Results folder to summarize in the alert")
    parser.add_argument("--model", help="Model to summarize; use with --results")
    parser.add_argument("--send-status", action="store_true", help="Email how far the running experiments are")
    args = parser.parse_args(argv)
    if not args.title and not args.send_status:
        parser.error("a title is needed")

    if args.send_status:
        outcome = send_status()
    else:
        outcome = send(args.title, args.message, status=args.status, results=(args.results, args.model) if args.results and args.model else None)
    if outcome is None:
        print("Nothing was sent: no alert address is set, or nothing is running.")
    elif outcome == "sent":
        print("Alert email sent")
    else:
        print(f"Alert email not sent: {outcome}", file=sys.stderr)
    return 0 if outcome in (None, "sent") else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Send an email when an experiment finishes or fails.

Nothing is sent unless ALERT_EMAIL holds an address. The sending account comes
from SMTP_HOST, SMTP_PORT, SMTP_USER and SMTP_PASSWORD. All of them can be set
in the environment or in the private .env file; the environment wins, and an
empty ALERT_EMAIL turns alerts off for one run.
"""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import argparse
import json
import os
import smtplib
import socket
import ssl
import sys
from datetime import timedelta
from email.message import EmailMessage
from pathlib import Path
from statistics import fmean

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
TIMEOUT = 15
HOW_TO_OPEN = ("In each folder, open all_buildings_metrics.csv first: one row per building with every score.\n"
               "To compare runs on that computer: ./start.sh results")


def read_settings() -> dict[str, str]:
    values = {**dotenv_values(ENV_FILE), **os.environ}
    return {key: value for key, value in values.items() if value}


def _send_email(settings: dict[str, str], title: str, message: str) -> None:
    mail = EmailMessage()
    mail["Subject"] = title
    mail["From"] = settings.get("SMTP_USER", settings["ALERT_EMAIL"])
    mail["To"] = settings["ALERT_EMAIL"]
    mail.set_content(f"{message}\n\nComputer: {socket.gethostname()}")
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


def send(title: str, message: str, address: str | None = None) -> str | None:
    """Email ``address``, or ALERT_EMAIL when it is not given. Never raises.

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
        _send_email(settings, title, message)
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


def describe_run(folder: Path, config: dict) -> str:
    """Summarize one experiment: scores, counts and where it is saved."""
    lines = [f"{config['window_size']}h, thinking {config.get('thinking_mode', 'default')}"]
    buildings = scored_buildings(folder)
    if buildings:
        lines.append("  " + "   ".join(
            f"{name} {fmean(building.get(key) or 0 for building in buildings):.3f}"
            for name, key in (("F1", "overall_f1"), ("Precision", "overall_precision"),
                              ("Recall", "overall_recall"), ("Range F1", "overall_range_f_score"))))

    def total(key: str) -> float:
        return sum(building.get(key) or 0 for building in buildings)

    done = sum(1 for _ in folder.glob("building_*/building_summary.json"))
    selected = config.get("buildings_selected")
    lines.append(f"  Buildings: {done}{f' of {selected}' if selected else ''}, "
                 f"windows: {total('windows_processed'):,}, failed windows: {total('total_errors'):,}, "
                 f"model time: {timedelta(seconds=round(total('total_processing_time')))}")
    if tested := total("normal_windows_tested"):
        lines.append(f"  False alarms: {total('normal_windows_flagged') / tested:.1%} of {tested:,} normal windows")
    lines.append(f"  Folder: {folder.resolve()}")
    return "\n".join(lines)


def describe_results(root: Path, model: str) -> str:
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
    if not newest:
        return f"Results folder: {root.resolve()}"
    runs = [describe_run(folder, config) for _, (_, folder, config) in sorted(newest.items())]
    return "\n\n".join(["Latest results of this model (mean over buildings)", *runs, HOW_TO_OPEN])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="./start.sh notify", description="Email an alert to ALERT_EMAIL.")
    parser.add_argument("title")
    parser.add_argument("message", nargs="?", default="")
    parser.add_argument("--results", type=Path, help="Results folder to summarize in the alert")
    parser.add_argument("--model", help="Model to summarize; use with --results")
    args = parser.parse_args(argv)

    message = args.message
    if args.results and args.model:
        try:
            message = f"{message}\n\n{describe_results(PROJECT_ROOT / args.results, args.model)}".strip()
        except (OSError, ValueError, KeyError, TypeError):
            pass  # The alert matters more than its summary
    outcome = send(args.title, message or args.title)
    if outcome is None:
        print("No alert address is set, so nothing was sent.")
    elif outcome == "sent":
        print("Alert email sent")
    else:
        print(f"Alert email not sent: {outcome}", file=sys.stderr)
    return 0 if outcome in (None, "sent") else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""The content of an email: a coloured page, and the same as plain text for programs that show no HTML.

Mail programs ignore style sheets, so every element carries its own style and the layout uses tables.
"""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import socket
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from energy_anomaly_detection.utils.run_screen import describe_parallel

GREEN, TEAL, AMBER, RED, GREY = "#15803d", "#0e7490", "#b45309", "#b91c1c", "#64748b"
# What happened: the word in the subject, and its colour
STATUS = {"running": ("RUNNING", TEAL), "finished": ("FINISHED", GREEN), "all": ("ALL FINISHED", GREEN),
          "failed": ("FAILED", RED), "warning": ("WARNING", AMBER), "test": ("TEST", GREY), "info": ("INFO", GREY)}
CELLS = {"running": TEAL, "finished": GREEN, "stopped": AMBER, "waiting": GREY}
MOST_ROWS = 40


@dataclass
class Report:
    """What the tables show. Everything is optional."""

    running: list[dict[str, Any]] = field(default_factory=list)  # The live state of each run
    results: list[dict[str, Any]] = field(default_factory=list)  # The runs of the model that the mail is about
    cells: list[Any] = field(default_factory=list)  # Every model with every window size
    time_left: str = ""
    problems: list[tuple[str, str]] = field(default_factory=list)
    computer: list[tuple[str, str]] = field(default_factory=list)
    root: Path | None = None


def subject(status: str, title: str) -> str:
    return " ".join(f"FM4EAD | {STATUS[status][0]} | {title} | {socket.gethostname()}".split())


def _score(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _share(done: int, total: int | None) -> str:
    return f"{done} of {total} ({done / total:.0%})" if total else str(done)


def _running_facts(state: dict[str, Any]) -> list[tuple[str, str]]:
    facts = [("Buildings", _share(state.get("done") or 0, state.get("total")))]
    if state.get("mean_f1") is not None:
        facts.append(("Average so far", f"F1 {_score(state['mean_f1'])}, Range F1 {_score(state.get('mean_range_f1'))}"))
    if state.get("answers"):
        facts.append(("Answers", f"{state['answers']:,}, {state.get('failed') or 0:,} failed"))
    if state.get("tokens_per_second"):
        facts.append(("Speed", f"{state['tokens_per_second']:,.0f} tokens/s"))
    if state.get("parallel"):
        facts.append(("Parallel", describe_parallel(state["parallel"])))
    return [*facts, ("Time left", state.get("time_left") or "estimating")]


def _running_name(state: dict[str, Any]) -> str:
    gpu = f"GPU {state['gpu']}: " if state.get("gpu") is not None else ""
    return f"{gpu}{state.get('model', '?')}, {state.get('window_size', '?')}h, thinking {state.get('thinking', 'default')}"


def _best(cells: list[Any]) -> dict[int, float]:
    """The highest F1 of each window size, from finished runs only."""
    best: dict[int, float] = {}
    for cell in cells:
        if cell.state == "finished" and cell.score.f1 is not None:
            best[cell.window] = max(best.get(cell.window, 0), cell.score.f1)
    return best


def _plan_rows(cells: list[Any]) -> tuple[list[Any], str]:
    """Return the runs to list and a line about the others. Runs that wait say the least."""
    order = {"running": 0, "stopped": 1, "finished": 2}
    rows = sorted((cell for cell in cells if cell.state in order), key=lambda cell: order[cell.state])
    waiting = [cell for cell in cells if cell.state == "waiting"]
    room = MOST_ROWS - len(rows)
    if len(waiting) <= room:
        return rows + waiting, ""
    hidden = [f"{len(rows) - MOST_ROWS} more with results"] if room < 0 else []
    return rows[:MOST_ROWS], "Not listed: " + ", ".join([*hidden, f"{len(waiting)} waiting"])


def _counts(cells: list[Any]) -> str:
    counted = [(state, sum(cell.state == state for cell in cells)) for state in ("finished", "running", "stopped", "waiting")]
    return ", ".join(f"{count} {state}" for state, count in counted if count)


# Plain text

def as_text(status: str, title: str, message: str, report: Report) -> str:
    parts = [f"FM4EAD: zero-shot energy anomaly detection\n{STATUS[status][0]}: {title}"]
    if message:
        parts.append(message)
    if report.problems:
        parts.append("\n".join(["NEEDS ATTENTION", *(f"  ! {problem}" for problem, _ in report.problems)]))
    for state in report.running:
        parts.append("\n".join(["RUNNING NOW", f"  {_running_name(state)}", *(f"  {name:<16}{value}" for name, value in _running_facts(state))]))
    if report.results:
        lines = ["RESULTS OF THIS MODEL (mean over buildings)"]
        for run in report.results:
            lines += [f"  {run['window']}h, thinking {run['mode']}",
                      f"    F1 {_score(run['f1'])}   Precision {_score(run['precision'])}   Recall {_score(run['recall'])}   Range F1 {_score(run['range_f1'])}",
                      f"    Buildings: {_share(run['done'], run['total'])}, windows: {run['windows']:,}, failed windows: {run['failed']:,}, model time: {run['time']}"]
            if run["false_alarms"]:
                lines.append(f"    False alarms: {run['false_alarms']}")
            lines.append(f"    Folder: {run['folder']}")
        parts.append("\n".join(lines))
    if report.cells:
        rows, rest = _plan_rows(report.cells)
        lines = [f"ALL RUNS: {_counts(report.cells)}", *([f"  {report.time_left}"] if report.time_left else [])]
        lines += [f"  {cell.state:<9} {cell.share:>4.0%}  F1 {_score(cell.score.f1):<6} Range F1 {_score(cell.score.range_f1):<6} "
                  f"{cell.model}, {cell.window}h, thinking {cell.mode}" for cell in rows]
        parts.append("\n".join([*lines, *([f"  {rest}"] if rest else [])]))
    parts.append("\n".join(["COMPUTER", *(f"  {name:<16}{value}" for name, value in report.computer)]))
    if report.results:
        parts.append(HOW_TO_OPEN)
    return "\n\n".join(parts) + "\n"


# HTML

HOW_TO_OPEN = ("In each folder, open all_buildings_metrics.csv first: one row per building with every score.\n"
               "To compare runs on that computer: ./start.sh results")
FONT = "font-family:Arial,Helvetica,sans-serif;"


def _cell(content: str, style: str = "", tag: str = "td", align: str = "left") -> str:
    return f'<{tag} align="{align}" style="{FONT}font-size:14px;padding:7px 8px;border-bottom:1px solid #e2e8f0;{style}">{content}</{tag}>'


def _pill(text: str, colour: str) -> str:
    return (f'<span style="display:inline-block;background-color:{colour};color:#ffffff;font-size:12px;font-weight:bold;'
            f'padding:3px 9px;border-radius:10px;white-space:nowrap">{escape(text)}</span>')


def _section(title: str, content: str, note: str = "") -> str:
    small = f'<div style="{FONT}font-size:13px;color:{GREY};margin-bottom:8px">{escape(note)}</div>' if note else ""
    return (f'<tr><td style="padding:18px 24px 0 24px"><div style="{FONT}font-size:16px;font-weight:bold;color:#0f172a;margin-bottom:6px">'
            f'{escape(title)}</div>{small}{content}</td></tr>')


def _table(names: list[tuple[str, str]], rows: list[str]) -> str:
    head = "".join(_cell(escape(name), f"color:{GREY};font-size:12px;font-weight:bold;background-color:#f1f5f9;", "th", align) for name, align in names)
    return (f'<table width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse">'
            f'<tr>{head}</tr>{"".join(rows)}</table>')


def _facts(facts: list[tuple[str, str]]) -> str:
    rows = "".join(f'<tr>{_cell(escape(name), f"color:{GREY};width:120px;")}{_cell(escape(value), "word-break:break-word;")}</tr>' for name, value in facts)
    return f'<table width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;table-layout:fixed">{rows}</table>'


def _bar(share: float) -> str:
    percent = min(100, max(0, round(share * 100)))
    done = f'<td width="{percent}%" height="10" bgcolor="{TEAL}" style="font-size:0;line-height:0">&nbsp;</td>' if percent else ""
    left = f'<td height="10" bgcolor="#e2e8f0" style="font-size:0;line-height:0">&nbsp;</td>' if percent < 100 else ""
    return f'<table width="100%" cellpadding="0" cellspacing="0" border="0" style="margin:6px 0"><tr>{done}{left}</tr></table>'


def _running_section(state: dict[str, Any]) -> str:
    share = (state.get("done") or 0) / state["total"] if state.get("total") else 0
    return _section(f"Running now: {_running_name(state)}", _bar(share) + _facts(_running_facts(state)))


def _results_section(results: list[dict[str, Any]]) -> str:
    rows = []
    for run in results:
        details = f"{run['windows']:,} windows, model time {run['time']}" + (f", false alarms {run['false_alarms']}" if run["false_alarms"] else "")
        rows.append("<tr>" + _cell(f"<b>{run['window']}h</b><br><span style=\"font-size:12px;color:{GREY}\">thinking {escape(run['mode'])}</span>", "border-bottom:0;")
                    + _cell(f"<b>{_score(run['f1'])}</b>", "border-bottom:0;", align="right")
                    + "".join(_cell(_score(run[name]), "border-bottom:0;", align="right") for name in ("range_f1", "precision", "recall"))
                    + _cell(f"{run['done']}/{run['total'] or '?'}", "border-bottom:0;", align="right")
                    + _cell(f"{run['failed']:,}", f"border-bottom:0;{f'color:{RED};font-weight:bold;' if run['failed'] else ''}", align="right") + "</tr>"
                    + f'<tr><td colspan="7" style="{FONT}font-size:12px;color:{GREY};padding:0 8px 8px 8px;border-bottom:1px solid #e2e8f0;word-break:break-all">'
                      f"{escape(details)}<br>Folder: {escape('/'.join(Path(run['folder']).parts[-2:]))}</td></tr>")
    names = [("Window", "left"), ("F1", "right"), ("Range F1", "right"), ("Precision", "right"), ("Recall", "right"), ("Buildings", "right"), ("Failed", "right")]
    return _section("Results of this model", _table(names, rows), "Mean over buildings. Failed counts windows without a usable answer.")


def _plan_section(report: Report) -> str:
    cells, best = report.cells, _best(report.cells)
    listed, rest = _plan_rows(cells)
    rows = []
    for cell in listed:
        first = cell.state == "finished" and cell.score.f1 is not None and cell.score.f1 == best.get(cell.window)
        rows.append("<tr>" + _cell(f'{escape(cell.model)}<br><span style="font-size:12px;color:{GREY}">thinking {escape(cell.mode)}</span>')
                    + _cell(f"{cell.window}h", align="right") + _cell(_pill(cell.state, CELLS[cell.state]))
                    + _cell("" if cell.state == "waiting" else f"{cell.share:.0%}", align="right")
                    + _cell(_score(cell.score.f1), f"color:{GREEN};font-weight:bold;" if first else "", align="right")
                    + _cell(_score(cell.score.range_f1), align="right")
                    + _cell(f"{cell.score.failed:,}" if cell.score.calls else "-", f"color:{RED};font-weight:bold;" if cell.score.failed else "", align="right") + "</tr>")
    names = [("Model", "left"), ("Window", "right"), ("Status", "left"), ("Done", "right"), ("F1", "right"), ("Range F1", "right"), ("Failed", "right")]
    note = ". ".join(filter(None, [_counts(cells), report.time_left[:1].upper() + report.time_left[1:],
                                   "Green F1: best finished run of its window size" if best else "", rest]))
    return _section("All runs", _table(names, rows), note)


def as_html(status: str, title: str, message: str, report: Report) -> str:
    word, colour = STATUS[status]
    parts = []
    if message:
        parts.append(f'<tr><td style="{FONT}font-size:14px;line-height:20px;color:#0f172a;padding:16px 24px 0 24px">{escape(message).replace(chr(10), "<br>")}</td></tr>')
    if report.problems:
        lines = "".join(f'<div style="{FONT}font-size:14px;line-height:21px;color:{RED if style == "red" else AMBER}">&#9888; {escape(problem)}</div>'
                        for problem, style in report.problems)
        parts.append(_section("Needs attention", lines))
    parts += [_running_section(state) for state in report.running]
    if report.results:
        parts.append(_results_section(report.results))
    if report.cells:
        parts.append(_plan_section(report))
    parts.append(_section("Computer", _facts(report.computer)))
    if report.results:
        parts.append(f'<tr><td style="{FONT}font-size:13px;line-height:19px;color:{GREY};padding:14px 24px 0 24px">{escape(HOW_TO_OPEN).replace(chr(10), "<br>")}</td></tr>')
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{escape(title)}</title></head>
<body style="margin:0;padding:0;background-color:#e2e8f0">
<table width="100%" cellpadding="0" cellspacing="0" border="0" bgcolor="#e2e8f0"><tr><td align="center" style="padding:20px 8px">
<table width="680" cellpadding="0" cellspacing="0" border="0" bgcolor="#ffffff" style="max-width:680px;width:100%;table-layout:fixed;color:#0f172a">
<tr><td bgcolor="#0f172a" style="padding:18px 24px;{FONT}"><div style="font-size:24px;font-weight:bold;letter-spacing:2px;color:#ffffff">FM4EAD</div>
<div style="font-size:13px;color:#cbd5e1">Zero-shot energy anomaly detection with language models</div></td></tr>
<tr><td bgcolor="{colour}" style="padding:12px 24px;{FONT}color:#ffffff"><div style="font-size:13px;font-weight:bold;letter-spacing:1px">{word}</div>
<div style="font-size:18px;font-weight:bold">{escape(title)}</div></td></tr>
{"".join(parts)}
<tr><td style="{FONT}font-size:12px;color:{GREY};padding:18px 24px">Sent by FM4EAD on {datetime.now():%a %d %b %Y at %H:%M}. Change or stop these emails with: ./start.sh alerts</td></tr>
</table></td></tr></table></body></html>
"""

"""Recalculate saved scores from the model answers, to find numbers that a faulty computer got wrong."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import csv
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from energy_anomaly_detection import menu
from energy_anomaly_detection.menu import SavedRun, console
from energy_anomaly_detection.utils.busy import working

CHECKED = ".checked.json"
Problem = tuple[str, str]  # Building and what is wrong


def read_answer(text: str, length: int) -> list[int] | None:
    """Return the 0/1 predictions in a raw answer, or None when it is not a plain list of indices."""
    try:
        indices = json.loads(text[text.find("{"):text.rfind("}") + 1])["anomaly_indices"]
        if all(type(index) is int and 0 <= index < length for index in indices):
            flagged = set(indices)
            return [int(hour in flagged) for hour in range(length)]
    except (ValueError, KeyError, TypeError):
        pass
    return None


def check_building(folder: Path, labels, table: dict[str, str] | None) -> list[str]:
    """Compare one building's answers, hourly predictions, scores and table row. Uses whole-number counts only."""
    summary = json.loads((folder / "building_summary.json").read_text())
    hours = pd.read_csv(folder / "predictions_detailed.csv",
                        usecols=lambda name: name in ("window_index", "true_label", "predicted_label", "normal_sample"))
    true, predicted = hours["true_label"].astype(int).tolist(), hours["predicted_label"].astype(int).tolist()
    problems = []
    if labels is not None and len(labels) == len(true) and [int(label > 0) for label in labels] != true:
        problems.append("the saved labels differ from the dataset")

    windows: dict[int, list[int]] = {}
    for position, window in enumerate(hours["window_index"].tolist()):
        windows.setdefault(int(window), []).append(position)
    answers = {}
    if (folder / "llm_interactions.jsonl").is_file():
        with open(folder / "llm_interactions.jsonl") as lines:
            for line in lines:
                answer = json.loads(line)
                answers[answer["window_index"]] = answer  # The last answer counts
    for window, answer in answers.items():
        positions = windows.get(window, [])
        expected = None if answer.get("error_occurred") else read_answer(answer.get("raw_response") or "", len(positions))
        if expected is not None and expected != [predicted[position] for position in positions]:
            problems.append(f"window {window}: the saved prediction differs from the model's answer")

    if len(set(true)) > 1:
        # Sampled normal windows are scored separately
        normal = hours["normal_sample"].astype(str).eq("True").tolist() if "normal_sample" in hours else [False] * len(true)
        flagged = [bool(value) and not skip for value, skip in zip(predicted, normal)]
        correct = sum(1 for label, flag in zip(true, flagged) if label and flag)
        actual, reported = sum(true), sum(flagged)
        scores = {"overall_precision": correct / reported if reported else 0.0, "overall_recall": correct / actual,
                  "overall_f1": 2 * correct / (actual + reported),
                  "true_positives": correct, "false_positives": reported - correct, "false_negatives": actual - correct}
        for name, value in scores.items():
            if name in summary and abs(summary[name] - value) > 1e-9:
                problems.append(f"{name} is saved as {summary[name]:.6g} but should be {value:.6g}")
        if table and abs(float(table["f1_score"]) - scores["overall_f1"]) > 1e-4:
            problems.append(f"F1 in all_buildings_metrics.csv is {table['f1_score']} but should be {scores['overall_f1']:.4f}")
    return problems


def check_run(run: SavedRun, labels: dict | None) -> list[Problem]:
    """Check every finished building. A run that passed is not read again until it changes."""
    summaries = sorted(run.folder.glob("building_*/building_summary.json"))
    state = {"buildings": len(summaries), "newest": max((path.stat().st_mtime for path in summaries), default=0)}
    marker = run.folder / CHECKED
    if menu._read_json(marker) == state:
        return []
    problems = check_buildings(run.folder, labels)
    if not problems:
        marker.write_text(json.dumps(state))
    return problems


def check_buildings(folder: Path, labels: dict | None) -> list[Problem]:
    """Check every finished building and change nothing in the folder."""
    table = {}
    try:
        with open(folder / "all_buildings_metrics.csv", newline="") as rows:
            table = {row["building_id"]: row for row in csv.DictReader(rows)}
    except (OSError, KeyError):
        pass  # A stopped run may not have it yet
    problems = []
    for path in sorted(folder.glob("building_*/building_summary.json")):
        building = path.parent.name.removeprefix("building_")
        try:
            found = check_building(path.parent, (labels or {}).get(int(building)), table.get(building))
        except Exception as error:  # A damaged file is a finding too
            found = [f"could not be read: {type(error).__name__}: {error}"]
        problems += [(building, text) for text in found]
    return problems


def set_aside(run: SavedRun, buildings: set[str]) -> None:
    """Move buildings out of the results, so that continuing runs them again. Nothing is deleted."""
    target = run.folder / "interrupted"
    target.mkdir(exist_ok=True)
    for building in buildings:
        os.replace(run.folder / f"building_{building}", target / f"building_{building}_wrong_{datetime.now():%Y%m%d_%H%M%S}")
    (run.folder / CHECKED).unlink(missing_ok=True)


def check_results(runs: list[SavedRun]) -> list[tuple[SavedRun, list[Problem]]]:
    """Check runs, show the outcome and return those with problems."""
    runs = [run for run in runs if run.done and not run.running]
    if not runs:
        console.print("There are no results to check.")
        return []
    wrong = []
    with working("Checking saved results", console) as status:
        labels = menu.read_labels()
        for number, run in enumerate(runs, 1):
            status.update(f"Checking saved results, run {number} of {len(runs)}")
            status.progress(number - 1, len(runs))
            if problems := check_run(run, labels):
                wrong.append((run, problems))
    total = sum(run.done for run in runs)
    if not wrong:
        console.print(f"[green]✓[/green] Results checked: {total:,} buildings in {len(runs)} runs match the model answers.")
    for run, problems in wrong:
        console.print(f"[red]✗ {' '.join(run.label.split())}: {len({building for building, _ in problems})} buildings are wrong[/red]")
        for building, text in problems[:5]:
            console.print(f"    building {building}: {text}", highlight=False, markup=False)
        if len(problems) > 5:
            console.print(f"    and {len(problems) - 5} more")
    return wrong


def ask_to_repeat(wrong: list[tuple[SavedRun, list[Problem]]]) -> bool:
    """Offer to run wrong buildings again. Returns whether the user agreed."""
    from energy_anomaly_detection import cleanup

    count = sum(len({building for building, _ in problems}) for _, problems in wrong)
    if not wrong or not cleanup.ask_yes_no(
            f"Run the {count} wrong buildings again?",
            "The wrong files are kept in the folder interrupted. Check this computer first, from Set up this computer.",
            "Everything stays as it is. Do not use these buildings in a report."):
        return False
    for run, problems in wrong:
        set_aside(run, {building for building, _ in problems})
    return True

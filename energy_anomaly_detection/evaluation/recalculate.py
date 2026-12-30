"""Calculate the scores of saved experiments again after a metric definition changed. No model is asked."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import csv
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from sklearn.metrics import f1_score

from energy_anomaly_detection.evaluation.advanced_metrics import (
    EXTRA_SCORES, METRICS_VERSION, compute_auc_pr, compute_auc_roc, compute_extra_scores, compute_range_f_score,
    compute_vus_pr, compute_vus_roc,
)

UPDATABLE = (2, 3)  # Versions whose saved answers hold everything that the scores of today need
SCORES = ("auc_pr", "auc_roc", "vus_pr", "vus_roc", "range_precision", "range_recall", "range_f_score", *EXTRA_SCORES)


def _write(path: Path, text: str) -> None:
    """Replace a file in one step, so that a stop in between leaves the old one."""
    new = path.with_name(path.name + ".new")
    new.write_text(text)
    os.replace(new, path)


def _write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    """Replace a CSV file in one step."""
    new = path.with_name(path.name + ".new")
    with open(new, "w", newline="") as file:
        writer = csv.DictWriter(file, list(dict.fromkeys(name for row in rows for name in row)), restval="")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(new, path)


def scores_of(labels: list[int], predictions: list[int]) -> dict[str, float]:
    return {"auc_pr": compute_auc_pr(labels, predictions), "auc_roc": compute_auc_roc(labels, predictions),
            "vus_pr": compute_vus_pr(labels, predictions), "vus_roc": compute_vus_roc(labels, predictions),
            **compute_range_f_score(labels, predictions), **compute_extra_scores(labels, predictions)}


def update_windows(folder: Path) -> None:
    """Update the range scores of every window in both files that hold them."""
    path, table = folder / "window_predictions.jsonl", folder / "windows.csv"
    lines, scores = [], {}
    with open(path) as file:
        for line in file:
            # A range F1 of 0 stays 0 in every version, and so do its precision and recall
            if '"range_f_score": 0.0,' not in line:
                window = json.loads(line)
                new = compute_range_f_score(window["true_labels"], window["predictions"])
                scores[str(window["window_index"])] = new
                line = json.dumps({**window, **new}) + "\n"
            lines.append(line)
    if not scores:
        return
    with open(table, newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if row["range_f_score"]:  # Empty where the model gave no answer
            row.update({name: round(float(value), 4) for name, value in scores.get(row["window_index"], {}).items()})
    _write(path, "".join(lines))
    _write_table(table, rows)


def update_building(folder: Path) -> dict[str, float]:
    """Update the summary of a finished building from its saved answers and return the new scores."""
    path = folder / "building_summary.json"
    summary = json.loads(path.read_text())
    labels, predictions, asked = [], [], []
    with open(folder / "predictions_detailed.csv", newline="") as file:
        for row in csv.DictReader(file):
            normal = row["normal_sample"] == "True"  # Sampled normal windows never count here
            labels.append(int(row["true_label"]))
            predictions.append(0 if normal else int(row["predicted_label"]))
            asked.append(row["status"] != "skipped" and not normal)
    if len(set(labels)) < 2:  # Such a building has no scores
        return {}
    if not math.isclose(f1_score(labels, predictions, zero_division=0), summary["overall_f1"], abs_tol=1e-9):
        raise ValueError(f"The saved answers in {folder} do not give its saved F1, so nothing was changed there")
    scores = {f"overall_{name}": value for name, value in scores_of(labels, predictions).items()}
    if len({label for label, use in zip(labels, asked) if use}) > 1:
        kept = [(label, prediction) for label, prediction, use in zip(labels, predictions, asked) if use]
        scores.update({f"llm_processed_{name}": value for name, value in scores_of(*map(list, zip(*kept))).items()})
    update_windows(folder)
    _write(path, json.dumps({**summary, **scores}, indent=2))
    return scores


def update_experiment(folder: Path, workers: int | None = None) -> int:
    """Update every finished building and the files about all buildings. Returns the number of buildings.

    The version changes last, so an update that was stopped is simply done again. The caller holds the lock.
    """
    buildings = [path.parent for path in sorted(folder.glob("building_*/building_summary.json"))]
    workers = workers or min(8, os.cpu_count() or 1)
    if workers == 1 or len(buildings) < 4:
        updated = [update_building(building) for building in buildings]
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            updated = list(pool.map(update_building, buildings, chunksize=4))
    scores = {building.name.removeprefix("building_"): new for building, new in zip(buildings, updated)}

    table = folder / "all_buildings_metrics.csv"
    if table.exists():
        with open(table, newline="") as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            for name, value in scores.get(row["building_id"], {}).items():
                row[name.removeprefix("overall_")] = round(float(value), 4)
        _write_table(table, rows)

    summary_path = folder / "experiment_summary.json"
    if summary_path.exists():
        summary: dict[str, Any] = json.loads(summary_path.read_text())
        for building in summary["per_building_results"]:
            building.update(scores.get(str(building["building_id"]), {}))
        scored = [building for building in summary["per_building_results"] if building["windows_processed"] > 0]
        for name in SCORES if scored else ():
            values = [building.get(f"overall_{name}", 0.0) for building in scored]
            if f"{name}_statistics" in summary or name in EXTRA_SCORES:
                summary[f"{name}_statistics"] = {"mean": fmean(values), "std": pstdev(values), "min": min(values), "max": max(values)}
        for building in (*summary.get("top_5_buildings_by_f1", ()), *summary.get("bottom_5_buildings_by_f1", ())):
            building["range_f"] = scores.get(str(building["building_id"]), {}).get("overall_range_f_score", building["range_f"])
        summary["experiment_config"]["metrics_version"] = METRICS_VERSION
        _write(summary_path, json.dumps(summary, indent=2))

    config_path = folder / "experiment_config.json"
    config = json.loads(config_path.read_text())
    _write(config_path, json.dumps({**config, "metrics_version": METRICS_VERSION}, indent=2))
    return len(buildings)

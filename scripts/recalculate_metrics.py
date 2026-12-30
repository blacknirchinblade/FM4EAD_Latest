#!/usr/bin/env python3
"""Update the scores of saved experiments to the metric definitions of today. No model is asked."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import argparse
import fcntl
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from energy_anomaly_detection import palette  # noqa: E402
from energy_anomaly_detection.evaluation import recalculate  # noqa: E402
from energy_anomaly_detection.evaluation.advanced_metrics import METRICS_VERSION  # noqa: E402
from energy_anomaly_detection.utils.busy import working  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=PROJECT_ROOT / "results", help="An experiment, or a folder with experiments (default: results)")
    parser.add_argument("--dry-run", action="store_true", help="Only list what would be updated")
    args = parser.parse_args()
    console, failed, updated = palette.Console(), 0, 0
    for config_path in sorted(args.path.rglob("experiment_config.json")):
        folder = config_path.parent
        version = json.loads(config_path.read_text()).get("metrics_version")
        if version == METRICS_VERSION:
            continue
        if version not in recalculate.UPDATABLE:
            console.print(f"[yellow]Left out, too old:[/yellow] {folder.name}")
            continue
        if args.dry_run:
            console.print(f"Would update {folder.name}")
            continue
        with open(folder / ".run.lock", "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                console.print(f"[yellow]Left out, running now:[/yellow] {folder.name}")
                continue
            try:
                with working(f"Updating {folder.name}", console):
                    count = recalculate.update_experiment(folder)
            except (OSError, ValueError, KeyError) as error:
                failed += 1
                console.print(f"[red]✗ {folder.name}:[/red] {error}")
                continue
        updated += 1
        console.print(f"[green]✓[/green] {folder.name}: {count} buildings")
    console.print(f"Experiments updated: {updated}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Recalculate VUS (Volume Under Surface) metrics for all experiment results.

This script fixes the VUS metrics that were previously incorrectly calculated
(they were just returning AUC values). Now uses proper temporal tolerance
integration as per the VLDB 2022 VUS paper.

Files updated:
1. window_predictions.jsonl - per-window predictions
2. predictions_detailed.csv - hourly breakdown  
3. building_summary.json - per-building summary
4. all_buildings_metrics.csv - aggregated metrics
5. experiment_summary.json - final summary

Usage:
    python scripts/recalculate_vus_metrics.py [--dry-run] [--path PATH]
    
    --dry-run: Show what would be changed without modifying files
    --path: Specific experiment path to process (default: all)
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from datetime import datetime
import shutil

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table
from rich.panel import Panel
from rich.theme import Theme
from rich import print as rprint

# Force colors in terminal
console = Console(force_terminal=True, color_system="truecolor")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from energy_anomaly_detection.evaluation.advanced_metrics import (
    compute_vus_pr, compute_vus_roc, compute_auc_pr, compute_auc_roc
)


def _compute_tolerant_labels(y_true: np.ndarray, tolerance: int) -> np.ndarray:
    """Expand ground truth by tolerance for VUS calculation."""
    n = len(y_true)
    expanded_true = np.zeros(n, dtype=int)
    anomaly_indices = np.where(y_true == 1)[0]
    for idx in anomaly_indices:
        start = max(0, idx - tolerance)
        end = min(n, idx + tolerance + 1)
        expanded_true[start:end] = 1
    return expanded_true


def recalculate_window_vus(true_labels: List[int], predictions: List[int]) -> Tuple[float, float]:
    """Recalculate VUS-PR and VUS-ROC for a single window.
    
    Returns NaN for windows without anomalies (VUS is undefined).
    """
    if not true_labels or not predictions:
        return np.nan, np.nan
    
    y_true = np.array(true_labels)
    y_pred = np.array(predictions)
    
    vus_pr = compute_vus_pr(y_true, y_pred)
    vus_roc = compute_vus_roc(y_true, y_pred)
    
    return vus_pr, vus_roc


def process_window_predictions_jsonl(filepath: Path, dry_run: bool = False) -> Dict[str, Any]:
    """Process window_predictions.jsonl file and update VUS metrics."""
    if not filepath.exists():
        return {"status": "skipped", "reason": "file not found"}
    
    updated_lines = []
    changes = 0
    
    with open(filepath, 'r') as f:
        for line in f:
            if not line.strip():
                updated_lines.append(line)
                continue
            
            try:
                data = json.loads(line)
                true_labels = data.get('true_labels', [])
                predictions = data.get('predictions', [])
                
                old_vus_pr = data.get('vus_pr', 0.0)
                old_vus_roc = data.get('vus_roc', 0.5)
                
                # Recalculate VUS
                new_vus_pr, new_vus_roc = recalculate_window_vus(true_labels, predictions)
                
                # Handle NaN comparisons properly
                old_is_nan_pr = np.isnan(old_vus_pr) if isinstance(old_vus_pr, float) else False
                old_is_nan_roc = np.isnan(old_vus_roc) if isinstance(old_vus_roc, float) else False
                new_is_nan_pr = np.isnan(new_vus_pr)
                new_is_nan_roc = np.isnan(new_vus_roc)
                
                # Check if values changed (handle NaN cases)
                pr_changed = (old_is_nan_pr != new_is_nan_pr) or \
                             (not old_is_nan_pr and not new_is_nan_pr and abs(new_vus_pr - old_vus_pr) > 1e-6)
                roc_changed = (old_is_nan_roc != new_is_nan_roc) or \
                              (not old_is_nan_roc and not new_is_nan_roc and abs(new_vus_roc - old_vus_roc) > 1e-6)
                
                if pr_changed or roc_changed:
                    # Store as None for JSON serialization (NaN is not valid JSON)
                    data['vus_pr'] = None if np.isnan(new_vus_pr) else float(new_vus_pr)
                    data['vus_roc'] = None if np.isnan(new_vus_roc) else float(new_vus_roc)
                    changes += 1
                
                updated_lines.append(json.dumps(data) + '\n')
            except json.JSONDecodeError:
                updated_lines.append(line)
    
    if not dry_run and changes > 0:
        # Backup original
        backup_path = filepath.with_suffix('.jsonl.bak')
        if not backup_path.exists():
            shutil.copy(filepath, backup_path)
        
        with open(filepath, 'w') as f:
            f.writelines(updated_lines)
    
    return {"status": "updated", "changes": changes}


def process_predictions_detailed_csv(filepath: Path, dry_run: bool = False) -> Dict[str, Any]:
    """Process predictions_detailed.csv and update VUS columns."""
    if not filepath.exists():
        return {"status": "skipped", "reason": "file not found"}
    
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        return {"status": "error", "reason": str(e)}
    
    if 'window_vus_pr' not in df.columns or 'window_vus_roc' not in df.columns:
        return {"status": "skipped", "reason": "no VUS columns"}
    
    # Group by window_index and recalculate VUS for each window
    changes = 0
    
    for window_idx in df['window_index'].unique():
        window_mask = df['window_index'] == window_idx
        window_data = df[window_mask]
        
        true_labels = window_data['true_label'].tolist()
        pred_labels = window_data['predicted_label'].tolist()
        
        new_vus_pr, new_vus_roc = recalculate_window_vus(true_labels, pred_labels)
        
        old_vus_pr = df.loc[window_mask, 'window_vus_pr'].iloc[0]
        old_vus_roc = df.loc[window_mask, 'window_vus_roc'].iloc[0]
        
        # Handle NaN comparisons properly
        old_is_nan_pr = pd.isna(old_vus_pr)
        old_is_nan_roc = pd.isna(old_vus_roc)
        new_is_nan_pr = np.isnan(new_vus_pr)
        new_is_nan_roc = np.isnan(new_vus_roc)
        
        pr_changed = (old_is_nan_pr != new_is_nan_pr) or \
                     (not old_is_nan_pr and not new_is_nan_pr and abs(new_vus_pr - old_vus_pr) > 1e-6)
        roc_changed = (old_is_nan_roc != new_is_nan_roc) or \
                      (not old_is_nan_roc and not new_is_nan_roc and abs(new_vus_roc - old_vus_roc) > 1e-6)
        
        if pr_changed or roc_changed:
            df.loc[window_mask, 'window_vus_pr'] = new_vus_pr  # NaN is valid in pandas
            df.loc[window_mask, 'window_vus_roc'] = new_vus_roc
            changes += 1
    
    if not dry_run and changes > 0:
        backup_path = filepath.with_suffix('.csv.bak')
        if not backup_path.exists():
            shutil.copy(filepath, backup_path)
        df.to_csv(filepath, index=False)
    
    return {"status": "updated", "changes": changes}


def process_building_summary_json(filepath: Path, building_dir: Path, dry_run: bool = False) -> Dict[str, Any]:
    """Process building_summary.json and recalculate overall VUS from predictions."""
    if not filepath.exists():
        return {"status": "skipped", "reason": "file not found"}
    
    # Load predictions to recalculate overall VUS
    predictions_file = building_dir / "predictions_detailed.csv"
    if not predictions_file.exists():
        return {"status": "skipped", "reason": "no predictions file"}
    
    try:
        df = pd.read_csv(predictions_file)
        with open(filepath, 'r') as f:
            summary = json.load(f)
    except Exception as e:
        return {"status": "error", "reason": str(e)}
    
    # Calculate overall VUS from all predictions
    all_true = df['true_label'].tolist()
    all_pred = df['predicted_label'].tolist()
    
    new_vus_pr, new_vus_roc = recalculate_window_vus(all_true, all_pred)
    
    old_vus_pr = summary.get('overall_vus_pr', 0.0)
    old_vus_roc = summary.get('overall_vus_roc', 0.5)
    
    # Handle None from JSON
    if old_vus_pr is None:
        old_vus_pr = np.nan
    if old_vus_roc is None:
        old_vus_roc = np.nan
    
    # Handle NaN comparisons
    old_is_nan_pr = np.isnan(old_vus_pr) if isinstance(old_vus_pr, float) else False
    old_is_nan_roc = np.isnan(old_vus_roc) if isinstance(old_vus_roc, float) else False
    new_is_nan_pr = np.isnan(new_vus_pr)
    new_is_nan_roc = np.isnan(new_vus_roc)
    
    pr_changed = (old_is_nan_pr != new_is_nan_pr) or \
                 (not old_is_nan_pr and not new_is_nan_pr and abs(new_vus_pr - old_vus_pr) > 1e-6)
    roc_changed = (old_is_nan_roc != new_is_nan_roc) or \
                  (not old_is_nan_roc and not new_is_nan_roc and abs(new_vus_roc - old_vus_roc) > 1e-6)
    
    changes = 0
    if pr_changed or roc_changed:
        # Store as None for JSON (NaN is not valid JSON)
        summary['overall_vus_pr'] = None if np.isnan(new_vus_pr) else float(new_vus_pr)
        summary['overall_vus_roc'] = None if np.isnan(new_vus_roc) else float(new_vus_roc)
        changes = 1
    
    if not dry_run and changes > 0:
        backup_path = filepath.with_suffix('.json.bak')
        if not backup_path.exists():
            shutil.copy(filepath, backup_path)
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
    
    return {"status": "updated", "changes": changes, "vus_pr": new_vus_pr, "vus_roc": new_vus_roc}


def process_all_buildings_metrics_csv(filepath: Path, experiment_dir: Path, dry_run: bool = False) -> Dict[str, Any]:
    """Process all_buildings_metrics.csv and update VUS columns from building summaries."""
    if not filepath.exists():
        return {"status": "skipped", "reason": "file not found"}
    
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        return {"status": "error", "reason": str(e)}
    
    if 'vus_pr' not in df.columns or 'vus_roc' not in df.columns:
        return {"status": "skipped", "reason": "no VUS columns"}
    
    changes = 0
    
    for idx, row in df.iterrows():
        building_id = str(row['building_id'])
        building_dir = experiment_dir / f"building_{building_id}"
        summary_file = building_dir / "building_summary.json"
        
        if summary_file.exists():
            try:
                with open(summary_file, 'r') as f:
                    summary = json.load(f)
                
                new_vus_pr = summary.get('overall_vus_pr', row['vus_pr'])
                new_vus_roc = summary.get('overall_vus_roc', row['vus_roc'])
                
                # Handle None from JSON (represents NaN)
                if new_vus_pr is None:
                    new_vus_pr = np.nan
                if new_vus_roc is None:
                    new_vus_roc = np.nan
                
                # Handle NaN comparisons
                old_is_nan_pr = pd.isna(row['vus_pr'])
                old_is_nan_roc = pd.isna(row['vus_roc'])
                new_is_nan_pr = pd.isna(new_vus_pr)
                new_is_nan_roc = pd.isna(new_vus_roc)
                
                pr_changed = (old_is_nan_pr != new_is_nan_pr) or \
                             (not old_is_nan_pr and not new_is_nan_pr and abs(new_vus_pr - row['vus_pr']) > 1e-6)
                roc_changed = (old_is_nan_roc != new_is_nan_roc) or \
                              (not old_is_nan_roc and not new_is_nan_roc and abs(new_vus_roc - row['vus_roc']) > 1e-6)
                
                if pr_changed or roc_changed:
                    df.at[idx, 'vus_pr'] = new_vus_pr
                    df.at[idx, 'vus_roc'] = new_vus_roc
                    changes += 1
            except Exception:
                pass
    
    if not dry_run and changes > 0:
        backup_path = filepath.with_suffix('.csv.bak')
        if not backup_path.exists():
            shutil.copy(filepath, backup_path)
        df.to_csv(filepath, index=False)
    
    return {"status": "updated", "changes": changes}


def process_experiment_summary_json(filepath: Path, experiment_dir: Path, dry_run: bool = False) -> Dict[str, Any]:
    """Process experiment_summary.json and recalculate VUS statistics."""
    if not filepath.exists():
        return {"status": "skipped", "reason": "file not found"}
    
    # Load all building VUS values from metrics CSV
    metrics_file = experiment_dir / "all_buildings_metrics.csv"
    if not metrics_file.exists():
        # Try finding any metrics CSV
        metrics_files = list(experiment_dir.glob("*_metrics.csv"))
        if metrics_files:
            metrics_file = metrics_files[0]
        else:
            return {"status": "skipped", "reason": "no metrics file"}
    
    try:
        df = pd.read_csv(metrics_file)
        with open(filepath, 'r') as f:
            summary = json.load(f)
    except Exception as e:
        return {"status": "error", "reason": str(e)}
    
    if 'vus_pr' not in df.columns or 'vus_roc' not in df.columns:
        return {"status": "skipped", "reason": "no VUS columns in metrics"}
    
    # Calculate statistics
    vus_pr_values = df['vus_pr'].dropna()
    vus_roc_values = df['vus_roc'].dropna()
    
    new_vus_pr_stats = {
        "mean": float(vus_pr_values.mean()) if len(vus_pr_values) > 0 else 0.0,
        "std": float(vus_pr_values.std()) if len(vus_pr_values) > 0 else 0.0,
        "min": float(vus_pr_values.min()) if len(vus_pr_values) > 0 else 0.0,
        "max": float(vus_pr_values.max()) if len(vus_pr_values) > 0 else 0.0
    }
    
    new_vus_roc_stats = {
        "mean": float(vus_roc_values.mean()) if len(vus_roc_values) > 0 else 0.5,
        "std": float(vus_roc_values.std()) if len(vus_roc_values) > 0 else 0.0,
        "min": float(vus_roc_values.min()) if len(vus_roc_values) > 0 else 0.5,
        "max": float(vus_roc_values.max()) if len(vus_roc_values) > 0 else 0.5
    }
    
    changes = 0
    old_vus_pr_stats = summary.get('vus_pr_statistics', {})
    old_vus_roc_stats = summary.get('vus_roc_statistics', {})
    
    if old_vus_pr_stats.get('mean', 0) != new_vus_pr_stats['mean'] or \
       old_vus_roc_stats.get('mean', 0) != new_vus_roc_stats['mean']:
        summary['vus_pr_statistics'] = new_vus_pr_stats
        summary['vus_roc_statistics'] = new_vus_roc_stats
        summary['vus_recalculated_at'] = datetime.now().isoformat()
        changes = 1
    
    if not dry_run and changes > 0:
        backup_path = filepath.with_suffix('.json.bak')
        if not backup_path.exists():
            shutil.copy(filepath, backup_path)
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
    
    return {
        "status": "updated", 
        "changes": changes,
        "vus_pr_mean": new_vus_pr_stats['mean'],
        "vus_roc_mean": new_vus_roc_stats['mean']
    }


def process_experiment_run(experiment_dir: Path, dry_run: bool = False, progress: Progress = None, task_id = None) -> Dict[str, Any]:
    """Process a single experiment run (e.g., all_buildings_qwen2.5_14b_24h_...)."""
    results = {
        "buildings_processed": 0,
        "total_changes": 0,
        "files_updated": [],
        "vus_pr_mean": None,
        "vus_roc_mean": None
    }
    
    # Find all building directories
    building_dirs = sorted([d for d in experiment_dir.iterdir() 
                    if d.is_dir() and d.name.startswith("building_")])
    
    total_buildings = len(building_dirs)
    
    # Process each building
    for i, building_dir in enumerate(building_dirs):
        if progress and task_id:
            progress.update(task_id, advance=0, description=f"[cyan]{experiment_dir.name[:40]}... [dim]({i+1}/{total_buildings})")
        
        # 1. Process window_predictions.jsonl
        wp_file = building_dir / "window_predictions.jsonl"
        wp_result = process_window_predictions_jsonl(wp_file, dry_run)
        if wp_result.get('changes', 0) > 0:
            results['total_changes'] += wp_result['changes']
        
        # 2. Process predictions_detailed.csv
        pd_file = building_dir / "predictions_detailed.csv"
        pd_result = process_predictions_detailed_csv(pd_file, dry_run)
        if pd_result.get('changes', 0) > 0:
            results['total_changes'] += pd_result['changes']
        
        # 3. Process building_summary.json
        bs_file = building_dir / "building_summary.json"
        bs_result = process_building_summary_json(bs_file, building_dir, dry_run)
        if bs_result.get('changes', 0) > 0:
            results['total_changes'] += bs_result['changes']
        
        results['buildings_processed'] += 1
    
    # 4. Process all_buildings_metrics.csv
    metrics_file = experiment_dir / "all_buildings_metrics.csv"
    metrics_result = process_all_buildings_metrics_csv(metrics_file, experiment_dir, dry_run)
    if metrics_result.get('changes', 0) > 0:
        results['total_changes'] += metrics_result['changes']
        results['files_updated'].append("all_buildings_metrics.csv")
    
    # 5. Process experiment_summary.json
    summary_file = experiment_dir / "experiment_summary.json"
    summary_result = process_experiment_summary_json(summary_file, experiment_dir, dry_run)
    if summary_result.get('changes', 0) > 0:
        results['total_changes'] += summary_result['changes']
        results['files_updated'].append("experiment_summary.json")
        results['vus_pr_mean'] = summary_result.get('vus_pr_mean')
        results['vus_roc_mean'] = summary_result.get('vus_roc_mean')
    
    return results


def find_all_experiment_dirs(base_path: Path) -> List[Path]:
    """Find all experiment run directories."""
    experiment_dirs = []
    
    # Check results/experiments/
    results_exp = base_path / "results" / "experiments"
    if results_exp.exists():
        for exp_type in results_exp.iterdir():
            if exp_type.is_dir():
                for run_dir in exp_type.iterdir():
                    if run_dir.is_dir() and run_dir.name.startswith("all_buildings_"):
                        experiment_dirs.append(run_dir)
    
    # Check old_results_split_30/
    old_results = base_path / "old_results_split_30"
    if old_results.exists():
        for run_dir in old_results.iterdir():
            if run_dir.is_dir() and run_dir.name.startswith("all_buildings_"):
                experiment_dirs.append(run_dir)
    
    return experiment_dirs


def main():
    parser = argparse.ArgumentParser(description="Recalculate VUS metrics for experiment results")
    parser.add_argument("--dry-run", action="store_true", help="Show changes without modifying files")
    parser.add_argument("--path", type=str, help="Specific experiment path to process")
    args = parser.parse_args()
    
    base_path = Path(__file__).parent.parent
    
    # Header
    console.print(Panel.fit(
        "[bold cyan]VUS Metrics Recalculation Script[/bold cyan]\n"
        "[dim]Fixing VUS-PR and VUS-ROC with proper temporal tolerance[/dim]",
        border_style="cyan"
    ))
    
    console.print(f"\n[bold]Base path:[/bold] {base_path}")
    console.print(f"[bold]Mode:[/bold] {'[yellow]DRY RUN[/yellow]' if args.dry_run else '[green]APPLY CHANGES[/green]'}")
    
    if args.path:
        experiment_dirs = [Path(args.path)]
    else:
        experiment_dirs = find_all_experiment_dirs(base_path)
    
    experiment_dirs = sorted(experiment_dirs)
    console.print(f"[bold]Experiments found:[/bold] {len(experiment_dirs)}\n")
    
    if args.dry_run:
        console.print("[yellow]*** DRY RUN MODE - No files will be modified ***[/yellow]\n")
    
    total_stats = {
        "experiments": 0,
        "buildings": 0,
        "changes": 0
    }
    
    # Results table
    results_data = []
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False
    ) as progress:
        
        main_task = progress.add_task("[bold green]Processing experiments...", total=len(experiment_dirs))
        
        for exp_dir in experiment_dirs:
            result = process_experiment_run(exp_dir, args.dry_run, progress, main_task)
            
            total_stats["experiments"] += 1
            total_stats["buildings"] += result["buildings_processed"]
            total_stats["changes"] += result["total_changes"]
            
            # Extract model name from directory
            name_parts = exp_dir.name.split('_')
            model_name = name_parts[2] if len(name_parts) > 2 else exp_dir.name[:30]
            
            results_data.append({
                "experiment": exp_dir.parent.name if exp_dir.parent.name.startswith("exp") else "old_results",
                "model": model_name,
                "buildings": result["buildings_processed"],
                "changes": result["total_changes"],
                "vus_pr": result.get("vus_pr_mean"),
                "vus_roc": result.get("vus_roc_mean")
            })
            
            progress.update(main_task, advance=1, description=f"[bold green]Completed {total_stats['experiments']}/{len(experiment_dirs)}")
    
    # Results table
    console.print("\n")
    table = Table(title="VUS Recalculation Results", show_header=True, header_style="bold magenta")
    table.add_column("Experiment", style="cyan")
    table.add_column("Model", style="white")
    table.add_column("Buildings", justify="right", style="green")
    table.add_column("Changes", justify="right", style="yellow")
    table.add_column("VUS-PR Mean", justify="right", style="blue")
    table.add_column("VUS-ROC Mean", justify="right", style="blue")
    
    for row in results_data:
        vus_pr_str = f"{row['vus_pr']:.4f}" if row['vus_pr'] is not None else "-"
        vus_roc_str = f"{row['vus_roc']:.4f}" if row['vus_roc'] is not None else "-"
        table.add_row(
            row["experiment"],
            row["model"],
            str(row["buildings"]),
            str(row["changes"]),
            vus_pr_str,
            vus_roc_str
        )
    
    console.print(table)
    
    # Summary panel
    summary_text = (
        f"[bold]Experiments processed:[/bold] {total_stats['experiments']}\n"
        f"[bold]Buildings processed:[/bold] {total_stats['buildings']}\n"
        f"[bold]Total changes made:[/bold] {total_stats['changes']}"
    )
    
    if args.dry_run:
        summary_text += "\n\n[yellow]*** This was a dry run. Run without --dry-run to apply changes ***[/yellow]"
        console.print(Panel(summary_text, title="[yellow]Dry Run Summary[/yellow]", border_style="yellow"))
    else:
        summary_text += "\n\n[green]✓ VUS metrics recalculated successfully![/green]\n[dim]Backup files created with .bak extension[/dim]"
        console.print(Panel(summary_text, title="[green]Success[/green]", border_style="green"))


if __name__ == "__main__":
    main()

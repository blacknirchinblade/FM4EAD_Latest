#!/usr/bin/env python3
"""
Extract Summary Files from All Experiments
==========================================

Copies all_buildings_metrics.csv and experiment_summary.json files
from all experiments while maintaining the directory structure.

Usage:
    python scripts/extract_summary_files.py [--output-dir OUTPUT_DIR]
    
    --output-dir: Output directory (default: results/csv_only)
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import os
import sys
import shutil
import argparse
from pathlib import Path
from datetime import datetime

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console(force_terminal=True, color_system="truecolor")


def find_experiment_dirs(base_path: Path) -> list:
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
    
    return sorted(experiment_dirs)


def extract_files(base_path: Path, output_dir: Path) -> dict:
    """Extract summary files from all experiments."""
    
    experiment_dirs = find_experiment_dirs(base_path)
    
    stats = {
        "experiments_found": len(experiment_dirs),
        "metrics_copied": 0,
        "summaries_copied": 0,
        "errors": []
    }
    
    results_data = []
    
    for exp_dir in experiment_dirs:
        # Determine the relative path structure
        # e.g., results/experiments/exp1_meter_base/all_buildings_xxx
        # Should become: csv_only/exp1_meter_base/all_buildings_xxx
        
        try:
            # Get parent directory name (exp1_meter_base or old_results_split_30)
            if "old_results_split_30" in str(exp_dir):
                parent_name = "old_results"
            else:
                parent_name = exp_dir.parent.name  # e.g., exp1_meter_base
            
            # Create target directory
            target_dir = output_dir / parent_name / exp_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)
            
            # Files to copy
            metrics_file = exp_dir / "all_buildings_metrics.csv"
            summary_file = exp_dir / "experiment_summary.json"
            
            metrics_copied = False
            summary_copied = False
            
            # Copy metrics file
            if metrics_file.exists():
                shutil.copy2(metrics_file, target_dir / "all_buildings_metrics.csv")
                stats["metrics_copied"] += 1
                metrics_copied = True
            
            # Copy summary file
            if summary_file.exists():
                shutil.copy2(summary_file, target_dir / "experiment_summary.json")
                stats["summaries_copied"] += 1
                summary_copied = True
            
            # Extract model name from directory
            name_parts = exp_dir.name.split('_')
            model_name = name_parts[2] if len(name_parts) > 2 else exp_dir.name[:20]
            
            results_data.append({
                "experiment": parent_name,
                "model": model_name,
                "run_name": exp_dir.name[:50] + "..." if len(exp_dir.name) > 50 else exp_dir.name,
                "metrics": "✅" if metrics_copied else "❌",
                "summary": "✅" if summary_copied else "❌"
            })
            
        except Exception as e:
            stats["errors"].append(f"{exp_dir.name}: {str(e)}")
    
    return stats, results_data


def main():
    parser = argparse.ArgumentParser(description="Extract summary files from all experiments")
    parser.add_argument("--output-dir", type=str, default="results/csv_only",
                        help="Output directory (default: results/csv_only)")
    args = parser.parse_args()
    
    base_path = Path(__file__).parent.parent
    output_dir = base_path / args.output_dir
    
    # Header
    console.print(Panel.fit(
        "[bold cyan]Extract Summary Files[/bold cyan]\n"
        "[dim]Copying all_buildings_metrics.csv and experiment_summary.json[/dim]",
        border_style="cyan"
    ))
    
    console.print(f"\n[bold]Source:[/bold] {base_path}")
    console.print(f"[bold]Output:[/bold] {output_dir}\n")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract files
    stats, results_data = extract_files(base_path, output_dir)
    
    # Results table
    table = Table(title="Extracted Files", show_header=True, header_style="bold magenta")
    table.add_column("Experiment", style="cyan", max_width=30)
    table.add_column("Model", style="white", max_width=15)
    table.add_column("Metrics CSV", justify="center")
    table.add_column("Summary JSON", justify="center")
    
    for row in results_data:
        table.add_row(
            row["experiment"],
            row["model"],
            row["metrics"],
            row["summary"]
        )
    
    console.print(table)
    
    # Summary
    summary_text = (
        f"[bold]Experiments found:[/bold] {stats['experiments_found']}\n"
        f"[bold]Metrics files copied:[/bold] {stats['metrics_copied']}\n"
        f"[bold]Summary files copied:[/bold] {stats['summaries_copied']}\n"
        f"[bold]Output directory:[/bold] {output_dir}"
    )
    
    if stats["errors"]:
        summary_text += f"\n[red]Errors: {len(stats['errors'])}[/red]"
        for err in stats["errors"][:5]:
            summary_text += f"\n  - {err}"
    
    console.print(Panel(summary_text, title="[green]Complete[/green]", border_style="green"))
    
    # Create a manifest file
    manifest_path = output_dir / "manifest.txt"
    with open(manifest_path, 'w') as f:
        f.write(f"Summary Files Extraction\n")
        f.write(f"========================\n")
        f.write(f"Extracted at: {datetime.now().isoformat()}\n")
        f.write(f"Source: {base_path}\n")
        f.write(f"Experiments: {stats['experiments_found']}\n")
        f.write(f"Metrics files: {stats['metrics_copied']}\n")
        f.write(f"Summary files: {stats['summaries_copied']}\n\n")
        f.write(f"Directory Structure:\n")
        for row in results_data:
            f.write(f"  {row['experiment']}/{row['model']}\n")
    
    console.print(f"\n[dim]Manifest saved to: {manifest_path}[/dim]")


if __name__ == "__main__":
    main()

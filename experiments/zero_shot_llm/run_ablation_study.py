#!/usr/bin/env python3
"""
Comprehensive Ablation Study Script for LLM Anomaly Detection
=============================================================

This script tests ALL 15 models across 96 randomly selected buildings with two
feature configurations: no_features and all_features.

Key Features:
- Dynamic instance scaling based on model size
- 12 workers per instance for optimal throughput
- Comprehensive logging with detailed metrics
- Model size categorization for ablation analysis
- GPU memory-aware scheduling

Usage:
    python run_ablation_study.py                          # Full ablation study
    python run_ablation_study.py --quick                  # Quick test (24 buildings, 3 models)
    python run_ablation_study.py --models llama3:8b       # Test specific model(s)
    python run_ablation_study.py --num_buildings 48       # Custom number of buildings
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import argparse
import sys
import logging
import json
from pathlib import Path
from datetime import datetime
import time
from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
import warnings
import random
import traceback
from dataclasses import dataclass, asdict, field
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, classification_report, roc_auc_score,
    precision_recall_curve, average_precision_score
)

# Rich library for beautiful terminal output
try:
    from rich.console import Console, Group
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn, MofNCompleteColumn, TaskProgressColumn, TaskID
    from rich.table import Table
    from rich.panel import Panel
    from rich.live import Live
    from rich.layout import Layout
    from rich import box
    from rich.text import Text
    from rich.rule import Rule
    from rich.columns import Columns
    from rich.style import Style
    from rich.align import Align
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("⚠️  Install 'rich' for better progress bars: pip install rich")

warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent.parent


def display_intro_banner(console: 'Console', num_models: int, num_buildings: int, window_size: int) -> None:
    """Display beautiful intro banner with experiment overview"""
    if not RICH_AVAILABLE:
        return
    
    banner_text = Text()
    banner_text.append("🔬 ", style="bold cyan")
    banner_text.append("COMPREHENSIVE ABLATION STUDY", style="bold white")
    banner_text.append(" 🔬", style="bold cyan")
    
    subtitle = Text()
    subtitle.append("LLM-Based Building Energy Anomaly Detection", style="italic dim")
    
    console.print()
    console.print(Panel(
        Align.center(Group(banner_text, subtitle)),
        box=box.DOUBLE_EDGE,
        border_style="cyan",
        padding=(1, 2)
    ))
    console.print()
    
    # Quick stats row
    stats = Columns([
        Panel(f"[bold cyan]🤖 {num_models}[/]\n[dim]Models[/]", expand=True, box=box.ROUNDED),
        Panel(f"[bold green]🏢 {num_buildings}[/]\n[dim]Buildings[/]", expand=True, box=box.ROUNDED),
        Panel(f"[bold yellow]⏱️ {window_size}h[/]\n[dim]Window Size[/]", expand=True, box=box.ROUNDED),
    ], equal=True, expand=True)
    console.print(stats)
    console.print()


def display_system_status(console: 'Console', ports: list, gpu_info: str = None) -> None:
    """Display system status panel with Ollama instances and GPU info"""
    if not RICH_AVAILABLE:
        return
    
    status_table = Table(show_header=False, box=box.SIMPLE, padding=(0, 1))
    status_table.add_column("Key", style="cyan")
    status_table.add_column("Value", style="green")
    
    # Ollama status
    if ports:
        status_table.add_row("🟢 Ollama Instances", f"{len(ports)} active: {', '.join(map(str, ports))}")
    else:
        status_table.add_row("🔴 Ollama Instances", "None found!")
    
    # GPU status (try to get info)
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu', 
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            gpu_lines = result.stdout.strip().split('\n')
            for i, line in enumerate(gpu_lines):
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 4:
                    name, used, total, util = parts[:4]
                    status_table.add_row(f"🎮 GPU {i}", f"{name} | {used}/{total}MB ({util}% util)")
    except:
        pass
    
    console.print(Panel(status_table, title="[bold]System Status[/]", border_style="blue", box=box.ROUNDED))
    console.print()


class RichProgressTracker:
    """Rich-based progress tracker with beautiful, flicker-free display"""
    
    def __init__(self, total_tests: int, total_buildings: int, windows_per_building: int):
        self.total_tests = total_tests
        self.total_buildings = total_buildings
        self.windows_per_building = windows_per_building
        
        # Overall experiment stats
        self.current_test = 0
        self.tests_successful = 0
        self.tests_failed = 0
        self.best_f1 = 0.0
        self.best_model = ""
        self.experiment_start = time.time()
        
        # Current test stats
        self.current_model = ""
        self.current_mode = ""
        self.buildings_completed = 0
        self.buildings_successful = 0
        self.buildings_failed = 0
        self.windows_processed = 0
        self.windows_successful = 0
        self.current_f1 = 0.0
        self.current_precision = 0.0
        self.current_recall = 0.0
        self.test_start = time.time()
        
        # Ollama status
        self.ollama_ports = []
        self.ollama_status = "Not started"
        
        # Rich console and live display
        self.console = Console()
        self.live = None
        self._started = False
    
    def _format_time(self, seconds: float) -> str:
        """Format seconds as MM:SS or HH:MM:SS"""
        hours, remainder = divmod(int(seconds), 3600)
        mins, secs = divmod(remainder, 60)
        if hours > 0:
            return f"{hours:02d}:{mins:02d}:{secs:02d}"
        return f"{mins:02d}:{secs:02d}"
    
    def _create_progress_bar(self, completed: int, total: int, width: int = 25, 
                             color: str = "green") -> str:
        """Create a text-based progress bar"""
        if total <= 0:
            return "░" * width
        pct = min(1.0, completed / total)
        filled = int(width * pct)
        return f"[{color}]{'█' * filled}[/]{'░' * (width - filled)}"
    
    def _build_display(self) -> Panel:
        """Build the Rich panel for display"""
        # Calculate timings
        elapsed = time.time() - self.experiment_start
        if self.current_test > 0:
            avg_time = elapsed / self.current_test
            remaining = avg_time * (self.total_tests - self.current_test)
            eta_str = self._format_time(remaining)
        else:
            eta_str = "--:--"
        
        # Build content
        lines = []
        
        # === EXPERIMENT PROGRESS ===
        overall_pct = (self.current_test / self.total_tests * 100) if self.total_tests > 0 else 0
        overall_bar = self._create_progress_bar(self.current_test, self.total_tests, 25, "cyan")
        lines.append(f"[bold cyan]🎯 EXPERIMENT[/] [{overall_bar}] [bold]{self.current_test}/{self.total_tests}[/] ({overall_pct:.0f}%) [cyan]⏱️ {self._format_time(elapsed)}[/] → [dim]{eta_str}[/]")
        
        # === STATS LINE ===
        best_info = f"[cyan]{self.best_model[:25]}[/] [yellow]F1:{self.best_f1:.4f}[/]" if self.best_model else "[dim]—[/]"
        lines.append(f"   [green]✅ {self.tests_successful}[/] [red]❌ {self.tests_failed}[/] │ [yellow]🏆 Best:[/] {best_info}")
        
        # === OLLAMA STATUS ===
        if self.ollama_ports:
            lines.append(f"   [green]🔌 Ollama: {self.ollama_status}[/] on ports [cyan]{self.ollama_ports}[/]")
        else:
            lines.append(f"   [yellow]🔌 Ollama: {self.ollama_status}[/]")
        
        # === CURRENT TEST ===
        if self.current_model:
            lines.append("")
            lines.append(f"[bold magenta]📌 TEST {self.current_test}/{self.total_tests}[/] │ [cyan]🤖 {self.current_model}[/] ([yellow]{self.current_mode}[/])")
            
            # Building progress
            test_elapsed = time.time() - self.test_start
            if self.buildings_completed > 0:
                bld_avg = test_elapsed / self.buildings_completed
                bld_remaining = bld_avg * (self.total_buildings - self.buildings_completed)
                bld_eta = self._format_time(bld_remaining)
            else:
                bld_eta = "--:--"
            
            bld_bar = self._create_progress_bar(self.buildings_completed, self.total_buildings, 25, "blue")
            bld_pct = (self.buildings_completed / self.total_buildings * 100) if self.total_buildings > 0 else 0
            lines.append(f"   [blue]🏢[/] [{bld_bar}] [bold]{self.buildings_completed}/{self.total_buildings}[/] ({bld_pct:.0f}%) [green]✓{self.buildings_successful}[/] [red]✗{self.buildings_failed}[/] │ [dim]{self._format_time(test_elapsed)}→{bld_eta}[/]")
            
            # Windows progress
            total_win = self.total_buildings * self.windows_per_building
            win_bar = self._create_progress_bar(self.windows_processed, total_win, 25, "green")
            win_success = (self.windows_successful / self.windows_processed * 100) if self.windows_processed > 0 else 0
            win_color = "green" if win_success > 80 else "yellow"
            lines.append(f"   [green]📊[/] [{win_bar}] {self.windows_processed:,}/{total_win:,} │ Success: [{win_color}]{win_success:.0f}%[/]")
            
            # Metrics
            rate = self.buildings_completed / (test_elapsed / 60) if test_elapsed > 0 else 0
            f1_color = "green" if self.current_f1 > 0.7 else ("yellow" if self.current_f1 > 0.5 else "red")
            lines.append(f"   [yellow]📈[/] F1: [{f1_color}][bold]{self.current_f1:.4f}[/][/] │ P: {self.current_precision:.4f} │ R: {self.current_recall:.4f} │ [dim]{rate:.1f} bld/min[/]")
        
        content = "\n".join(lines)
        return Panel(content, border_style="cyan", box=box.ROUNDED, padding=(0, 1))
    
    def start(self):
        """Start the live display"""
        if RICH_AVAILABLE and not self._started:
            self.live = Live(self._build_display(), console=self.console, refresh_per_second=4, transient=False)
            self.live.start()
            self._started = True
    
    def stop(self):
        """Stop the live display"""
        if self.live and self._started:
            self.live.stop()
            self._started = False
    
    def start_test(self, test_num: int, model_name: str, feature_mode: str):
        """Start a new test"""
        self.current_test = test_num
        self.current_model = model_name
        self.current_mode = feature_mode
        self.buildings_completed = 0
        self.buildings_successful = 0
        self.buildings_failed = 0
        self.windows_processed = 0
        self.windows_successful = 0
        self.current_f1 = 0.0
        self.current_precision = 0.0
        self.current_recall = 0.0
        self.test_start = time.time()
        self.render()
    
    def update_building(self, success: bool, f1: float, precision: float, recall: float, 
                       num_windows: int, successful_windows: int):
        """Update progress after a building is processed"""
        self.buildings_completed += 1
        if success:
            self.buildings_successful += 1
        else:
            self.buildings_failed += 1
        
        self.windows_processed += num_windows
        self.windows_successful += successful_windows
        
        # Update running averages
        if self.buildings_successful > 0 and success:
            weight = 1 / self.buildings_successful
            self.current_f1 = self.current_f1 * (1 - weight) + f1 * weight
            self.current_precision = self.current_precision * (1 - weight) + precision * weight
            self.current_recall = self.current_recall * (1 - weight) + recall * weight
        self.render()
    
    def complete_test(self, success: bool, final_f1: float):
        """Mark test as complete"""
        if success:
            self.tests_successful += 1
            if final_f1 > self.best_f1:
                self.best_f1 = final_f1
                self.best_model = f"{self.current_model} ({self.current_mode})"
        else:
            self.tests_failed += 1
        self.render()
    
    def set_ollama_status(self, ports: List[int], status: str = "Running"):
        """Set Ollama status for display"""
        self.ollama_ports = ports
        self.ollama_status = status
        self.render()
    
    def render(self):
        """Update the Rich live display"""
        if self.live and self._started:
            self.live.update(self._build_display())
    
    def finalize(self):
        """Final cleanup - stop live display"""
        self.stop()


# Alias for backward compatibility
SimpleProgressTracker = RichProgressTracker


sys.path.insert(0, str(project_root))

from energy_anomaly_detection.data.data_loader import DataLoader
from energy_anomaly_detection.models.ollama_models import OllamaModel
from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder


# ============================================================================
# MODEL CONFIGURATIONS - Size Categories and Memory Requirements
# ============================================================================

@dataclass
class ModelConfig:
    """Configuration for a model including memory and parallelism settings"""
    name: str
    size_gb: float
    size_category: str  # 'tiny', 'small', 'medium', 'large', 'xlarge'
    is_reasoning: bool
    recommended_instances: int
    workers_per_instance: int
    
    @property
    def total_workers(self) -> int:
        return self.recommended_instances * self.workers_per_instance


# Model configurations sorted by size (for ablation analysis)
# Only Medium, Large, XLarge text-only models (no tiny/small, no VLMs)
# Dynamic instance scaling: medium models get 2 instances, large/xlarge get 1
MODEL_CONFIGS: Dict[str, ModelConfig] = {
    # Medium models (4-8GB) - 2 instances, 8 workers each
    # 'llama3:8b': ModelConfig('llama3:8b', 4.7, 'medium', False, 2, 8),
    # 'llama3:latest': ModelConfig('llama3:latest', 4.7, 'medium', False, 2, 8),
    # 'llama3.1:latest': ModelConfig('llama3.1:latest', 4.9, 'medium', False, 2, 8),
    # 'llama3.1:8b': ModelConfig('llama3.1:8b', 4.9, 'medium', False, 2, 8),
    # 'deepseek-r1:8b': ModelConfig('deepseek-r1:8b', 5.2, 'medium', True, 2, 8),
    
    # Large models (8-15GB) - 1 instance, 8 workers
    # 'gemma3:12b': ModelConfig('gemma3:12b', 8.1, 'large', False, 1, 8),
    'phi4-reasoning:14b': ModelConfig('phi4-reasoning:14b', 11.0, 'large', True, 1, 8),
    'mistral-small:latest': ModelConfig('mistral-small:latest', 14.0, 'large', False, 1, 8),
    
    # XLarge models (15-40GB) - 1 instance, 4 workers
    # 'gemma3:27b': ModelConfig('gemma3:27b', 17.0, 'xlarge', False, 1, 4),
    # 'deepseek-r1:32b': ModelConfig('deepseek-r1:32b', 19.0, 'xlarge', True, 1, 4),
    'qwen2.5:32b': ModelConfig('qwen2.5:32b', 19.0, 'xlarge', False, 1, 4),
    'deepseek-r1:32b': ModelConfig('deepseek-r1:32b', 19.0, 'xlarge', True, 1, 4)
}

# Default list of ALL available models from ollama (text-only, excluding tiny/small)
# Sorted by size for consistent ordering - Medium and above only
ALL_MODELS = [
    # Medium (4-8GB)
    # 'llama3:8b', 'llama3:latest', 'llama3.1:latest', 
    # 'llama3.1:8b', # 'deepseek-r1:8b',
    # Large (8-15GB)
    'phi4-reasoning:14b', 'mistral-small:latest',
    # XLarge (15GB+)
    'qwen2.5:32b', 'deepseek-r1:32b'
]

# Ollama ports for multiple instances
OLLAMA_PORTS = [11434, 11435, 11436, 11437, 11438, 11439]


# ============================================================================
# FEATURE CATEGORIES (from existing codebase)
# ============================================================================

FEATURE_CATEGORIES = {
    'building_characteristics': [
        'building_id', 'primary_use', 'square_feet', 'year_built', 
        'floor_count', 'site_id', 'building_meter', 'building_meter_mean'
    ],
    'temporal_features': [
        'hour', 'weekday', 'month', 'year', 'weekday_hour',
        'hour_x', 'hour_y', 'month_x', 'month_y', 'weekday_x', 'weekday_y',
        'building_weekday_hour', 'building_weekday', 'building_month', 'building_hour',
        'is_holiday',
        'air_temperature_mean_lag7', 'air_temperature_max_lag7', 
        'air_temperature_min_lag7', 'air_temperature_std_lag7',
        'air_temperature_mean_lag73', 'air_temperature_max_lag73', 
        'air_temperature_min_lag73', 'air_temperature_std_lag73'
    ],
    'environmental_conditions': [
        'air_temperature', 'wind_speed', 'cloud_coverage', 'dew_temperature',
        'precip_depth_1_hr', 'sea_level_pressure', 'wind_direction'
    ],
    'advanced_engineered_features': [
        'gte_hour', 'gte_weekday', 'gte_month', 'gte_building_id', 'gte_primary_use', 'gte_site_id',
        'gte_meter', 'gte_meter_hour', 'gte_meter_weekday', 'gte_meter_month',
        'gte_meter_building_id', 'gte_meter_primary_use', 'gte_meter_site_id',
        'gte_meter_building_id_hour', 'gte_meter_building_id_weekday', 'gte_meter_building_id_month',
        'gte_meter_building_id_primary_use', 'gte_meter_building_id_site_id', 'gte_meter_building_id_meter',
        'gte_meter_primary_use_site_id_meter', 'gte_meter_building_id_primary_use_site_id',
        'gte_meter_building_id_primary_use_meter', 'gte_meter_building_id_site_id_meter'
    ]
}

def get_all_features() -> List[str]:
    """Get all features combined"""
    all_features = []
    for features in FEATURE_CATEGORIES.values():
        all_features.extend(features)
    return all_features


# ============================================================================
# DATA CLASSES FOR RESULTS
# ============================================================================

@dataclass
class WindowResult:
    """Result for a single window prediction"""
    building_id: int
    window_index: int
    true_labels: List[int]
    predictions: List[int]
    inference_time: float
    success: bool
    error_message: Optional[str] = None
    
    @property
    def f1(self) -> float:
        if not self.success:
            return 0.0
        return f1_score(self.true_labels, self.predictions, zero_division=0)


@dataclass
class BuildingResult:
    """Aggregated result for a building"""
    building_id: int
    model_name: str
    feature_mode: str
    num_windows: int
    successful_windows: int
    failed_windows: int
    all_true_labels: List[int]
    all_predictions: List[int]
    total_inference_time: float
    window_results: List[Dict] = field(default_factory=list)
    
    @property
    def f1(self) -> float:
        if not self.all_predictions:
            return 0.0
        return f1_score(self.all_true_labels, self.all_predictions, zero_division=0)
    
    @property
    def precision(self) -> float:
        if not self.all_predictions:
            return 0.0
        return precision_score(self.all_true_labels, self.all_predictions, zero_division=0)
    
    @property
    def recall(self) -> float:
        if not self.all_predictions:
            return 0.0
        return recall_score(self.all_true_labels, self.all_predictions, zero_division=0)
    
    @property
    def accuracy(self) -> float:
        if not self.all_predictions:
            return 0.0
        return accuracy_score(self.all_true_labels, self.all_predictions)


@dataclass
class ModelResult:
    """Complete result for a model"""
    model_name: str
    model_config: Dict
    feature_mode: str
    timestamp: str
    building_results: List[Dict]
    
    # Aggregate metrics
    total_buildings: int = 0
    successful_buildings: int = 0
    total_windows: int = 0
    successful_windows: int = 0
    total_inference_time: float = 0
    
    # Performance metrics
    mean_f1: float = 0.0
    std_f1: float = 0.0
    median_f1: float = 0.0
    min_f1: float = 0.0
    max_f1: float = 0.0
    mean_precision: float = 0.0
    mean_recall: float = 0.0
    mean_accuracy: float = 0.0
    
    # Confusion matrix totals
    total_tp: int = 0
    total_fp: int = 0
    total_tn: int = 0
    total_fn: int = 0


# ============================================================================
# LOGGING SETUP
# ============================================================================

class AblationLogger:
    """Comprehensive logging for ablation study"""
    
    def __init__(self, output_dir: Path, experiment_name: str):
        self.output_dir = output_dir
        self.experiment_name = experiment_name
        self.log_file = output_dir / f'{experiment_name}.log'
        
        # Setup root logger
        self.logger = logging.getLogger('ablation_study')
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers = []
        
        # File handler - DEBUG level (everything)
        file_handler = logging.FileHandler(self.log_file, mode='w')
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        self.logger.addHandler(file_handler)
        
        # Console handler - INFO level
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter('%(message)s')
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # Metrics tracking
        self.metrics_log = []
        self.errors_log = []
        
    def header(self, text: str, char: str = '=', width: int = 100):
        """Log a header line"""
        self.logger.info(char * width)
        self.logger.info(f" {text}")
        self.logger.info(char * width)
    
    def section(self, text: str):
        """Log a section header"""
        self.logger.info(f"\n{'─' * 80}")
        self.logger.info(f"│ {text}")
        self.logger.info(f"{'─' * 80}")
    
    def model_start(self, model_name: str, config: ModelConfig, feature_mode: str):
        """Log model test start"""
        reasoning_emoji = "🧠" if config.is_reasoning else "📝"
        self.logger.info(f"\n{'═' * 100}")
        self.logger.info(f"{reasoning_emoji} MODEL: {model_name}")
        self.logger.info(f"   Size: {config.size_gb}GB ({config.size_category})")
        self.logger.info(f"   Feature Mode: {feature_mode}")
        self.logger.info(f"   Instances: {config.recommended_instances} | Workers/Instance: {config.workers_per_instance}")
        self.logger.info(f"   Total Workers: {config.total_workers}")
        self.logger.info(f"{'═' * 100}")
    
    def model_complete(self, result: ModelResult, elapsed: float):
        """Log model test completion"""
        self.logger.info(f"\n{'─' * 80}")
        self.logger.info(f"✅ MODEL COMPLETE: {result.model_name} ({result.feature_mode})")
        self.logger.info(f"   Buildings: {result.successful_buildings}/{result.total_buildings}")
        self.logger.info(f"   Windows: {result.successful_windows}/{result.total_windows}")
        self.logger.info(f"   Time: {elapsed:.2f}s ({elapsed/result.total_buildings:.2f}s/building)")
        self.logger.info(f"   Mean F1: {result.mean_f1:.4f} ± {result.std_f1:.4f}")
        self.logger.info(f"   Precision: {result.mean_precision:.4f} | Recall: {result.mean_recall:.4f}")
        self.logger.info(f"   Confusion: TP={result.total_tp}, FP={result.total_fp}, TN={result.total_tn}, FN={result.total_fn}")
        self.logger.info(f"{'─' * 80}")
        
        # Add to metrics log
        self.metrics_log.append({
            'model': result.model_name,
            'feature_mode': result.feature_mode,
            'size_category': result.model_config.get('size_category', 'unknown'),
            'size_gb': result.model_config.get('size_gb', 0),
            'is_reasoning': result.model_config.get('is_reasoning', False),
            'buildings_tested': result.total_buildings,
            'buildings_success': result.successful_buildings,
            'windows_tested': result.total_windows,
            'windows_success': result.successful_windows,
            'elapsed_seconds': elapsed,
            'mean_f1': result.mean_f1,
            'std_f1': result.std_f1,
            'median_f1': result.median_f1,
            'min_f1': result.min_f1,
            'max_f1': result.max_f1,
            'mean_precision': result.mean_precision,
            'mean_recall': result.mean_recall,
            'mean_accuracy': result.mean_accuracy,
            'total_tp': result.total_tp,
            'total_fp': result.total_fp,
            'total_tn': result.total_tn,
            'total_fn': result.total_fn,
        })
    
    def building_progress(self, building_id: int, success: bool, f1: float, time_s: float):
        """Log building progress (debug level)"""
        status = "✓" if success else "✗"
        self.logger.debug(f"   {status} Building {building_id}: F1={f1:.4f}, Time={time_s:.2f}s")
    
    def error(self, message: str, exception: Optional[Exception] = None):
        """Log an error"""
        self.logger.error(f"❌ ERROR: {message}")
        if exception:
            self.logger.error(f"   Exception: {str(exception)}")
            self.logger.debug(f"   Traceback:\n{traceback.format_exc()}")
        self.errors_log.append({
            'timestamp': datetime.now().isoformat(),
            'message': message,
            'exception': str(exception) if exception else None
        })
    
    def save_metrics(self):
        """Save metrics to CSV and JSON"""
        if self.metrics_log:
            df = pd.DataFrame(self.metrics_log)
            df.to_csv(self.output_dir / f'{self.experiment_name}_metrics.csv', index=False)
            
        with open(self.output_dir / f'{self.experiment_name}_metrics.json', 'w') as f:
            json.dump(self.metrics_log, f, indent=2)
            
        if self.errors_log:
            with open(self.output_dir / f'{self.experiment_name}_errors.json', 'w') as f:
                json.dump(self.errors_log, f, indent=2)


# ============================================================================
# WORKER FUNCTIONS
# ============================================================================

# Global shared data
_shared_train_data = None
_shared_building_windows = None


def init_worker(train_data, building_windows):
    """Initialize worker with shared data"""
    global _shared_train_data, _shared_building_windows
    _shared_train_data = train_data
    _shared_building_windows = building_windows


def process_building(args: Tuple) -> Optional[Dict]:
    """Process a single building - called by worker"""
    building_id, model_name, feature_mode, selected_features, window_size, port, prompt_technique, num_few_shot, reasoning_variant = args
    
    global _shared_train_data, _shared_building_windows
    
    try:
        # Get building data
        if _shared_building_windows is None or building_id not in _shared_building_windows:
            return None
        
        building_info = _shared_building_windows[building_id]
        windows = building_info['windows']
        building_data = building_info['data']
        
        if not windows:
            return None
        
        # Initialize model with ERROR-only logging (suppress warnings to keep progress bar clean)
        logger = logging.getLogger(f'worker_{building_id}')
        logger.setLevel(logging.ERROR)  # Only show errors, not warnings
        
        base_url = f"http://localhost:{port}/api/generate"
        model = OllamaModel(model_name=model_name, logger=logger, base_url=base_url)
        prompt_builder = PromptBuilder(logger=logger)
        
        # Process windows
        all_predictions = []
        all_true_labels = []
        total_inference_time = 0
        successful_windows = 0
        window_results = []
        
        for w_idx, window in enumerate(windows):
            meter_readings = window['readings']
            true_labels = window['labels']
            
            # Build feature data
            feature_data = prompt_builder.extract_feature_data(
                window.get('data', pd.DataFrame()), 
                selected_features
            ) if selected_features else {}
            
            # Flatten features
            flat_features = {}
            for k, v in feature_data.items():
                if isinstance(v, dict):
                    numeric = [x for x in v.values() if isinstance(x, (int, float))]
                    flat_features[k] = numeric[0] if numeric else 0
                elif isinstance(v, (list, tuple)) and v:
                    numeric = [x for x in v if isinstance(x, (int, float))]
                    flat_features[k] = numeric[0] if numeric else 0
                else:
                    flat_features[k] = v
            
            # Build prompt
            building_anomaly_ratio = building_data['anomaly'].mean()
            prompt = prompt_builder.build_prompt(
                building_id=building_id,
                meter_readings=meter_readings,
                selected_categories=selected_features,
                window_size=len(meter_readings),
                feature_data=flat_features,
                building_anomaly_ratio=building_anomaly_ratio,
                prompt_technique=prompt_technique,
                num_few_shot=num_few_shot,  # Few-shot examples from YAML
                reasoning_variant=reasoning_variant  # Reasoning prompt variant
            )
            
            # Generate response
            start_time = time.time()
            response = model.generate_response_with_retry(prompt, len(meter_readings), 0.2)  # Small variability
            inference_time = time.time() - start_time
            
            # Parse response
            parsing_result = model.parse_response_robust(
                response.get('content', ''), 
                building_id, 
                len(meter_readings)
            )
            
            if parsing_result.success and len(parsing_result.predictions) == len(true_labels):
                all_predictions.extend(parsing_result.predictions)
                all_true_labels.extend(true_labels)
                total_inference_time += inference_time
                successful_windows += 1
                
                window_results.append({
                    'window_index': w_idx,
                    'success': True,
                    'f1': f1_score(true_labels, parsing_result.predictions, zero_division=0),
                    'inference_time': inference_time
                })
            else:
                window_results.append({
                    'window_index': w_idx,
                    'success': False,
                    'error': parsing_result.error_message,
                    'inference_time': inference_time
                })
        
        if not all_predictions:
            return None
        
        # Calculate confusion matrix
        cm = confusion_matrix(all_true_labels, all_predictions, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        
        return {
            'building_id': building_id,
            'model_name': model_name,
            'feature_mode': feature_mode,
            'num_windows': len(windows),
            'successful_windows': successful_windows,
            'failed_windows': len(windows) - successful_windows,
            'all_true_labels': all_true_labels,
            'all_predictions': all_predictions,
            'total_inference_time': total_inference_time,
            'f1': f1_score(all_true_labels, all_predictions, zero_division=0),
            'precision': precision_score(all_true_labels, all_predictions, zero_division=0),
            'recall': recall_score(all_true_labels, all_predictions, zero_division=0),
            'accuracy': accuracy_score(all_true_labels, all_predictions),
            'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
            'window_results': window_results
        }
        
    except Exception as e:
        return None


# ============================================================================
# MAIN EXPERIMENT RUNNER
# ============================================================================

def run_model_test(
    model_name: str,
    model_config: ModelConfig,
    feature_mode: str,
    building_ids: List[int],
    shared_data: Dict,
    window_size: int,
    logger: AblationLogger,
    progress_tracker: 'SimpleProgressTracker' = None,
    live_display = None,  # Not used anymore but kept for compatibility
    prompt_technique: str = 'base',
    num_few_shot: int = 0,
    reasoning_variant: str = 'universal'
) -> Optional[ModelResult]:
    """Run test for a single model with specific feature mode"""
    
    # Determine feature categories (not individual features)
    # These map to CATEGORY_TEMPLATES in prompt_builder
    if feature_mode == 'no_features':
        # Just meter readings - no context
        selected_features = []
    elif feature_mode == 'all_features':
        # All available categories
        selected_features = ['building_meta', 'temporal', 'environmental_conditions', 
                            'cyclical', 'building_temporal', 'statistical', 'calendar']
    else:
        # Specific categories
        selected_features = FEATURE_CATEGORIES.get(feature_mode, [])
    
    # Log start
    logger.model_start(model_name, model_config, feature_mode)
    
    # Setup ports based on instances - dynamically ensure instances are running
    num_instances = model_config.recommended_instances
    logger.logger.info(f"   🔧 Setting up {num_instances} instance(s) with {model_config.workers_per_instance} workers each")
    
    # Ensure Ollama instances are running with model pre-loaded
    ports = ensure_ollama_instances(num_instances, model_name)
    if not ports:
        logger.error(f"No Ollama instances available for {model_name}")
        return None
    
    max_workers = len(ports) * model_config.workers_per_instance
    logger.logger.info(f"   ✅ Using ports {ports} with {max_workers} total workers")
    
    # Create tasks - distribute buildings across ports
    tasks = [
        (bid, model_name, feature_mode, selected_features, window_size, ports[i % len(ports)],
         prompt_technique, num_few_shot, reasoning_variant)
        for i, bid in enumerate(building_ids)
    ]
    
    # Run parallel processing
    start_time = time.time()
    results = []
    successful = 0
    failed = 0
    running_f1_sum = 0.0
    running_precision_sum = 0.0
    running_recall_sum = 0.0
    total_windows_processed = 0
    total_windows_success = 0
    
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=init_worker,
        initargs=(shared_data.get('train_data'), shared_data.get('building_windows'))
    ) as executor:
        futures = {executor.submit(process_building, task): task for task in tasks}
        
        for future in as_completed(futures):
            result = future.result()
            
            if result is not None:
                results.append(result)
                successful += 1
                running_f1_sum += result['f1']
                running_precision_sum += result['precision']
                running_recall_sum += result['recall']
                total_windows_processed += result['num_windows']
                total_windows_success += result['successful_windows']
                
                avg_f1 = running_f1_sum / successful
                avg_precision = running_precision_sum / successful
                avg_recall = running_recall_sum / successful
                
                # Update progress tracker if provided
                if progress_tracker:
                    progress_tracker.update_building(
                        success=True,
                        f1=result['f1'],
                        precision=result['precision'],
                        recall=result['recall'],
                        num_windows=result['num_windows'],
                        successful_windows=result['successful_windows']
                    )
                    progress_tracker.current_f1 = avg_f1
                    progress_tracker.current_precision = avg_precision
                    progress_tracker.current_recall = avg_recall
                    progress_tracker.render()
                
                logger.building_progress(
                    result['building_id'], 
                    True, 
                    result['f1'], 
                    result['total_inference_time']
                )
            else:
                failed += 1
                if progress_tracker:
                    progress_tracker.update_building(
                        success=False,
                        f1=0, precision=0, recall=0,
                        num_windows=0, successful_windows=0
                    )
                    progress_tracker.render()
    
    elapsed = time.time() - start_time
    
    if not results:
        logger.error(f"No successful results for {model_name} ({feature_mode})")
        return None
    
    # Aggregate results
    f1_scores = [r['f1'] for r in results]
    
    model_result = ModelResult(
        model_name=model_name,
        model_config=asdict(model_config),
        feature_mode=feature_mode,
        timestamp=datetime.now().isoformat(),
        building_results=results,
        total_buildings=len(building_ids),
        successful_buildings=len(results),
        total_windows=sum(r['num_windows'] for r in results),
        successful_windows=sum(r['successful_windows'] for r in results),
        total_inference_time=sum(r['total_inference_time'] for r in results),
        mean_f1=np.mean(f1_scores),
        std_f1=np.std(f1_scores),
        median_f1=np.median(f1_scores),
        min_f1=np.min(f1_scores),
        max_f1=np.max(f1_scores),
        mean_precision=np.mean([r['precision'] for r in results]),
        mean_recall=np.mean([r['recall'] for r in results]),
        mean_accuracy=np.mean([r['accuracy'] for r in results]),
        total_tp=sum(r['tp'] for r in results),
        total_fp=sum(r['fp'] for r in results),
        total_tn=sum(r['tn'] for r in results),
        total_fn=sum(r['fn'] for r in results),
    )
    
    logger.model_complete(model_result, elapsed)
    
    return model_result


def create_stats_panel(completed_tests: int, total_tests: int, current_model: str, 
                       current_f1: float, best_f1: float, best_model: str,
                       elapsed_time: float, successful: int, failed: int) -> Panel:
    """Create a live stats panel for the experiment"""
    if not RICH_AVAILABLE:
        return None
    
    stats_table = Table(show_header=False, box=None, padding=(0, 2))
    stats_table.add_column("Key", style="cyan")
    stats_table.add_column("Value", style="white")
    stats_table.add_column("Key2", style="cyan")
    stats_table.add_column("Value2", style="white")
    
    hours = int(elapsed_time // 3600)
    mins = int((elapsed_time % 3600) // 60)
    secs = int(elapsed_time % 60)
    time_str = f"{hours:02d}:{mins:02d}:{secs:02d}"
    
    stats_table.add_row(
        "📊 Progress", f"{completed_tests}/{total_tests} tests",
        "⏱️ Elapsed", time_str
    )
    stats_table.add_row(
        "🤖 Current", current_model[:25] if current_model else "—",
        "📈 Current F1", f"{current_f1:.4f}" if current_f1 > 0 else "—"
    )
    stats_table.add_row(
        "🏆 Best Model", best_model[:25] if best_model else "—",
        "⭐ Best F1", f"{best_f1:.4f}" if best_f1 > 0 else "—"
    )
    stats_table.add_row(
        "✅ Successful", str(successful),
        "❌ Failed", str(failed)
    )
    
    return Panel(stats_table, title="[bold white]📈 Live Statistics[/]", border_style="green", box=box.ROUNDED)


def preload_model(model_name: str, port: int = 11434) -> bool:
    """Pre-load a model into Ollama"""
    try:
        import requests
        response = requests.post(
            f"http://localhost:{port}/api/generate",
            json={"model": model_name, "prompt": "test", "stream": False},
            timeout=120
        )
        return response.status_code == 200
    except Exception:
        return False


def get_model_size_from_ollama(model_name: str) -> float:
    """Get model size in GB from ollama list"""
    try:
        import subprocess
        result = subprocess.run(['ollama', 'list'], capture_output=True, text=True)
        for line in result.stdout.split('\n'):
            if model_name in line:
                # Parse size like "4.7 GB" or "397 MB"
                parts = line.split()
                for i, part in enumerate(parts):
                    if part in ['GB', 'MB']:
                        size = float(parts[i-1])
                        return size if part == 'GB' else size / 1024
        return 5.0  # Default
    except:
        return 5.0


def create_dynamic_model_config(model_name: str) -> ModelConfig:
    """Create a ModelConfig dynamically based on model size"""
    size_gb = get_model_size_from_ollama(model_name)
    
    # Detect if reasoning model
    is_reasoning = 'reasoning' in model_name.lower() or 'r1' in model_name.lower()
    
    # Determine category and instance/worker settings based on size
    if size_gb < 1:
        category = 'tiny'
        instances = 2
        workers = 12
    elif size_gb < 4:
        category = 'small'
        instances = 2
        workers = 12
    elif size_gb < 8:
        category = 'medium'
        instances = 2
        workers = 8
    elif size_gb < 15:
        category = 'large'
        instances = 1
        workers = 8
    else:
        category = 'xlarge'
        instances = 1
        workers = 4
    
    return ModelConfig(model_name, size_gb, category, is_reasoning, instances, workers)


def check_ollama_ports() -> List[int]:
    """Check which Ollama ports are available"""
    import requests
    available = []
    for port in [11434, 11435]:
        try:
            response = requests.get(f"http://localhost:{port}/api/tags", timeout=2)
            if response.status_code == 200:
                available.append(port)
        except:
            pass
    return available


def preload_model_on_port(model_name: str, port: int, timeout: int = 300) -> bool:
    """Pull/load a model on a specific Ollama instance using CLI"""
    import subprocess
    import os
    
    print(f"   📥 Pulling {model_name} on port {port}...", end=' ', flush=True)
    
    try:
        env = os.environ.copy()
        env['OLLAMA_HOST'] = f'localhost:{port}'
        
        # Run ollama pull with the OLLAMA_HOST set
        result = subprocess.run(
            ['ollama', 'pull', model_name],
            env=env,
            capture_output=True,
            text=True,
            timeout=600  # 10 min timeout for large models
        )
        
        if result.returncode == 0:
            print("✅")
            return True
        else:
            print(f"❌ ({result.stderr.strip()[:50]})")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ (timeout)")
        return False
    except Exception as e:
        print(f"❌ ({e})")
        return False


def warm_up_model_on_port(model_name: str, port: int) -> bool:
    """Warm up the model by running a simple inference"""
    import requests
    
    print(f"   🔥 Warming up {model_name} on port {port}...", end=' ', flush=True)
    
    try:
        response = requests.post(
            f"http://localhost:{port}/api/generate",
            json={
                "model": model_name,
                "prompt": "Say OK",
                "stream": False,
                "options": {"num_predict": 5}
            },
            timeout=120
        )
        
        if response.status_code == 200:
            print("✅")
            return True
        else:
            print(f"❌ (status {response.status_code})")
            return False
            
    except Exception as e:
        print(f"❌ ({e})")
        return False


def ensure_ollama_instances(num_instances: int, model_name: str = None) -> List[int]:
    """Check available Ollama instances and preload model (assumes instances already running)"""
    import subprocess
    import os
    
    # Check available ports
    available_ports = check_ollama_ports()
    
    if not available_ports:
        print("\n❌ No Ollama instances running!")
        print("   Start with: OLLAMA_HOST=0.0.0.0:11434 OLLAMA_KEEP_ALIVE=48h OLLAMA_NUM_PARALLEL=8 ollama serve &")
        return []
    
    # Pull and warm up model on each instance (silently)
    if model_name:
        for port in available_ports:
            env = os.environ.copy()
            env['OLLAMA_HOST'] = f'localhost:{port}'
            # Pull model silently
            subprocess.run(['ollama', 'pull', model_name], env=env, 
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    
    return available_ports


def start_ollama_instances(ports: List[int] = [11434, 11435]) -> List[int]:
    """Start Ollama instances on the specified ports with keep-alive settings"""
    import subprocess
    import os
    import time as time_module
    
    started_ports = []
    
    for port in ports:
        # Check if already running
        try:
            import requests
            response = requests.get(f"http://localhost:{port}/api/tags", timeout=2)
            if response.status_code == 200:
                print(f"   ✅ Ollama already running on port {port}")
                started_ports.append(port)
                continue
        except:
            pass
        
        # Start new instance
        print(f"   🚀 Starting Ollama on port {port}...", end=' ', flush=True)
        
        env = os.environ.copy()
        env['OLLAMA_HOST'] = f'0.0.0.0:{port}'
        env['OLLAMA_KEEP_ALIVE'] = '48h'  # Keep models in memory for 48 hours
        env['OLLAMA_NUM_PARALLEL'] = '8'  # 8 parallel requests
        
        try:
            # Start ollama serve in background
            process = subprocess.Popen(
                ['ollama', 'serve'],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True  # Detach from parent
            )
            
            # Wait for it to start
            for _ in range(30):  # Wait up to 30 seconds
                time_module.sleep(1)
                try:
                    import requests
                    response = requests.get(f"http://localhost:{port}/api/tags", timeout=2)
                    if response.status_code == 200:
                        print("✅")
                        started_ports.append(port)
                        break
                except:
                    pass
            else:
                print("❌ (timeout)")
        except Exception as e:
            print(f"❌ ({e})")
    
    return started_ports


def stop_all_ollama():
    """Stop all Ollama instances and free GPU memory"""
    import subprocess
    import time as t
    
    print("\n🛑 Stopping all Ollama instances...")
    
    try:
        # Kill all ollama processes
        result = subprocess.run(['pkill', '-9', '-f', 'ollama'], capture_output=True, text=True)
        t.sleep(2)
        
        # Verify all stopped
        check = subprocess.run(['pgrep', '-f', 'ollama'], capture_output=True)
        if check.returncode == 0:
            print("   ⚠️  Some Ollama processes still running")
            # Force kill again
            subprocess.run(['pkill', '-9', 'ollama'], capture_output=True)
            t.sleep(2)
        
        print("   ✅ All Ollama instances stopped")
        print("   💾 GPU memory freed")
        return True
        
    except Exception as e:
        print(f"   ❌ Error stopping Ollama: {e}")
        return False


def unload_all_models():
    """Unload all models from all Ollama instances"""
    import requests
    
    print("   🗑️  Unloading models from memory...", end=' ', flush=True)
    
    try:
        for port in [11434, 11435]:
            try:
                # Try to unload by setting keep_alive to 0
                requests.post(
                    f"http://localhost:{port}/api/generate",
                    json={"model": "dummy", "prompt": "", "keep_alive": 0},
                    timeout=2
                )
            except:
                pass
        
        print("✅")
        return True
    except Exception as e:
        print(f"❌ ({e})")
        return False


def clear_gpu_memory():
    """Clear GPU memory by restarting Ollama completely"""
    import time as t
    
    # Stop all instances
    stop_all_ollama()
    
    # Wait for GPU to clear
    print("   ⏳ Waiting for GPU to clear...", end=' ', flush=True)
    t.sleep(3)
    print("✅")
    
    return True


def setup_ollama_for_experiment() -> List[int]:
    """Setup Ollama instances for the experiment - start if needed, ensure they stay alive"""
    import subprocess
    import os
    
    print("\n🔌 Setting up Ollama instances...")
    
    # First check what's already running
    available = check_ollama_ports()
    
    if len(available) >= 2:
        print(f"   ✅ Found {len(available)} instances already running: {available}")
        return available
    
    # Need to start instances
    ports_to_start = [11434, 11435]
    
    # Kill any existing ollama processes to get a clean start
    print("   🔄 Ensuring clean Ollama state...")
    subprocess.run(['pkill', '-f', 'ollama serve'], capture_output=True)
    import time as t
    t.sleep(2)
    
    # Start instances
    started = start_ollama_instances(ports_to_start)
    
    if not started:
        print("\n❌ Failed to start Ollama instances!")
        print("   Please start manually:")
        print("   Terminal 1: OLLAMA_HOST=0.0.0.0:11434 OLLAMA_KEEP_ALIVE=48h OLLAMA_NUM_PARALLEL=8 ollama serve")
        print("   Terminal 2: OLLAMA_HOST=0.0.0.0:11435 OLLAMA_KEEP_ALIVE=48h OLLAMA_NUM_PARALLEL=8 ollama serve")
        return []
    
    print(f"   ✅ Ollama ready on ports: {started}")
    return started


def setup_model_for_test(model_name: str, model_config: ModelConfig) -> List[int]:
    """Setup Ollama with specific model - clear previous, start fresh instances"""
    import time as t
    
    print(f"\n🔄 Setting up {model_name}...")
    
    # Step 1: Stop all Ollama and clear GPU
    clear_gpu_memory()
    
    # Step 2: Determine number of instances needed
    num_instances = model_config.recommended_instances
    ports_needed = [11434, 11435][:num_instances]
    
    print(f"   📊 Model config: {model_config.size_gb:.1f}GB, {num_instances} instance(s), {model_config.total_workers} workers")
    
    # Step 3: Start required Ollama instances
    print(f"   🚀 Starting {num_instances} Ollama instance(s)...")
    started_ports = start_ollama_instances(ports_needed)
    
    if not started_ports:
        print("   ❌ Failed to start Ollama instances!")
        return []
    
    # Step 4: Pull/load the model on each instance
    print(f"   📥 Loading {model_name} on all instances...")
    for port in started_ports:
        if not preload_model_on_port(model_name, port):
            print(f"   ⚠️  Failed to load on port {port}")
    
    # Step 5: Warm up each instance
    print(f"   🔥 Warming up instances...")
    for port in started_ports:
        warm_up_model_on_port(model_name, port)
    
    print(f"   ✅ {model_name} ready on {len(started_ports)} instance(s): {started_ports}")
    return started_ports


def main():
    parser = argparse.ArgumentParser(description='Comprehensive Ablation Study for LLM Anomaly Detection')
    parser.add_argument('--models', type=str, nargs='+', default=None,
                        help='Specific models to test (default: all 15 models)')
    parser.add_argument('--num_buildings', type=int, default=96,
                        help='Number of random buildings to test (default: 96)')
    parser.add_argument('--window_size', type=int, default=24,
                        help='Window size in hours (default: 24)')
    parser.add_argument('--max_windows', type=int, default=10,
                        help='Maximum windows per building (default: 10, use -1 for all windows)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for building selection (default: 42)')
    parser.add_argument('--output_dir', type=str, default='results/ablation_study',
                        help='Output directory for results')
    parser.add_argument('--quick', action='store_true',
                        help='Quick test mode (24 buildings, 3 models)')
    parser.add_argument('--skip_preload', action='store_true',
                        help='Skip model preloading')
    
    # NEW: Few-shot and reasoning parameters (from modular YAML prompts)
    parser.add_argument('--num-few-shot', type=int, default=0,
                        help='Number of few-shot examples to include (0=zero-shot, 1-5 recommended)')
    parser.add_argument('--reasoning-variant', type=str, default='universal',
                        choices=['universal', 'compact', 'structured'],
                        help='Reasoning prompt variant (default: universal)')
    parser.add_argument('--prompt-technique', type=str, default='base',
                        choices=['base', 'chain_of_thought', 'reasoning', 'few_shot'],
                        help='Prompt technique to use (default: base)')
    
    args = parser.parse_args()
    
    # Check if Ollama is installed
    import subprocess
    try:
        result = subprocess.run(['ollama', '--version'], capture_output=True, text=True)
        print(f"✅ Ollama found: {result.stdout.strip()}")
    except FileNotFoundError:
        print("❌ Ollama not found! Please install Ollama first:")
        print("   curl -fsSL https://ollama.com/install.sh | sh")
        return
    
    # Quick mode settings
    if args.quick:
        args.num_buildings = 24
        if args.models is None:
            args.models = ['llama3:8b', 'mistral:latest', 'deepseek-r1:8b']
    
    # Select models
    models_to_test = args.models if args.models else ALL_MODELS
    
    # Validate models and create dynamic configs for unknown ones
    valid_models = []
    for model in models_to_test:
        if model in MODEL_CONFIGS:
            valid_models.append(model)
        else:
            print(f"🔍 Creating dynamic config for: {model}")
            MODEL_CONFIGS[model] = create_dynamic_model_config(model)
            valid_models.append(model)
    
    # Setup output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(args.output_dir) / f'ablation_{timestamp}'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logger
    logger = AblationLogger(output_dir, f'ablation_{timestamp}')
    
    # Create console for rich output
    console = Console() if RICH_AVAILABLE else None
    
    # Display beautiful intro banner
    if RICH_AVAILABLE:
        display_intro_banner(console, len(valid_models), args.num_buildings, args.window_size)
        
        # Check and display system status
        available_ports = check_ollama_ports()
        display_system_status(console, available_ports)
    
    # Header for log file
    logger.header("COMPREHENSIVE ABLATION STUDY - LLM ANOMALY DETECTION")
    logger.logger.info(f"📊 Models to test: {len(valid_models)}")
    logger.logger.info(f"🏢 Buildings: {args.num_buildings}")
    logger.logger.info(f"⏱️ Window size: {args.window_size}h")
    logger.logger.info(f"🎲 Random seed: {args.seed}")
    logger.logger.info(f"📁 Output: {output_dir}")
    logger.logger.info(f"")
    
    # List models with rich table
    if RICH_AVAILABLE:
        console.print(Rule("[bold cyan]🤖 Models to Test[/]", style="cyan"))
        console.print()
    logger.section("MODELS TO TEST")
    for model in valid_models:
        config = MODEL_CONFIGS[model]
        emoji = "🧠" if config.is_reasoning else "📝"
        logger.logger.info(f"   {emoji} {model:25s} | {config.size_gb:5.1f}GB | {config.size_category:8s} | {config.total_workers} workers")
    
    # Load data with progress
    if RICH_AVAILABLE:
        console.print()
        console.print(Rule("[bold green]📂 Loading Data[/]", style="green"))
        console.print()
        with Progress(
            SpinnerColumn(spinner_name="dots"),
            TextColumn("[bold blue]Loading dataset...[/]"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task("Loading", total=None)
            data_path = project_root / 'data' / 'final'
            data_loader = DataLoader(data_path, logger.logger)
            if not data_loader.load_data():
                logger.error("Failed to load data!")
                return
        console.print(f"[green]✅ Data loaded:[/] {len(data_loader.train_data):,} records")
    else:
        logger.section("LOADING DATA")
        data_path = project_root / 'data' / 'final'
        data_loader = DataLoader(data_path, logger.logger)
        if not data_loader.load_data():
            logger.error("Failed to load data!")
            return
        logger.logger.info(f"✅ Data loaded: {len(data_loader.train_data)} records")
    
    # Select random buildings
    all_building_ids = data_loader.train_data['building_id'].unique().tolist()
    random.seed(args.seed)
    selected_buildings = random.sample(all_building_ids, min(args.num_buildings, len(all_building_ids)))
    selected_buildings.sort()
    
    if RICH_AVAILABLE:
        console.print(f"[green]✅ Selected buildings:[/] {len(selected_buildings)} (seed={args.seed})")
    logger.logger.info(f"✅ Selected {len(selected_buildings)} buildings (seed={args.seed})")
    logger.logger.info(f"   Buildings: {selected_buildings[:10]}{'...' if len(selected_buildings) > 10 else ''}")
    
    # Pre-load building windows with progress
    if RICH_AVAILABLE:
        console.print()
        console.print(Rule("[bold yellow]🏗️ Pre-loading Building Windows[/]", style="yellow"))
        console.print()
    logger.section("PRE-LOADING BUILDING WINDOWS")
    building_windows = {}
    
    # Determine max windows: quick=3, specified value, or all (-1)
    if args.quick:
        max_windows_per_building = 3
    elif args.max_windows == -1:
        max_windows_per_building = None  # Use all windows
    else:
        max_windows_per_building = args.max_windows
    
    if RICH_AVAILABLE:
        console.print(f"[dim]Max windows per building: {'ALL' if max_windows_per_building is None else max_windows_per_building}[/]")
    logger.logger.info(f"   Max windows per building: {'ALL' if max_windows_per_building is None else max_windows_per_building}")
    
    # Suppress DataLoader verbose output during progress bars
    data_loader.logger.setLevel(logging.WARNING)
    
    total_windows_loaded = 0
    
    if RICH_AVAILABLE:
        with Progress(
            SpinnerColumn(spinner_name="dots"),
            TextColumn("[bold cyan]🏗️ Loading buildings"),
            BarColumn(bar_width=50, complete_style="cyan", finished_style="green"),
            MofNCompleteColumn(),
            TextColumn("•"),
            TextColumn("[dim]{task.fields[windows]} windows[/]"),
            TextColumn("•"),
            TimeElapsedColumn(),
            console=console,
            transient=False,
        ) as progress:
            task = progress.add_task("Loading", total=len(selected_buildings), windows=0)
            for bid in selected_buildings:
                bdata = data_loader.get_building_data(bid)
                if bdata is not None and len(bdata) >= args.window_size:
                    windows = data_loader.create_windowed_data(bdata, args.window_size)
                    if windows:
                        if max_windows_per_building is not None:
                            windows_limited = windows[:max_windows_per_building]
                        else:
                            windows_limited = windows
                        building_windows[bid] = {
                            'windows': windows_limited,
                            'data': bdata
                        }
                        total_windows_loaded += len(windows_limited)
                progress.update(task, advance=1, windows=total_windows_loaded)
        console.print(f"[green]✅ Pre-loaded {len(building_windows)} buildings with {total_windows_loaded:,} total windows[/]")
    else:
        for i, bid in enumerate(selected_buildings, 1):
            bdata = data_loader.get_building_data(bid)
            if bdata is not None and len(bdata) >= args.window_size:
                windows = data_loader.create_windowed_data(bdata, args.window_size)
                if windows:
                    if max_windows_per_building is not None:
                        windows_limited = windows[:max_windows_per_building]
                    else:
                        windows_limited = windows
                    building_windows[bid] = {
                        'windows': windows_limited,
                        'data': bdata
                    }
                    total_windows_loaded += len(windows_limited)
            pct = (i / len(selected_buildings)) * 100
            print(f"\r  Pre-loading: {i}/{len(selected_buildings)} ({pct:.0f}%)", end='', flush=True)
        print()
    
    logger.logger.info(f"✅ Pre-loaded {len(building_windows)} buildings with {total_windows_loaded:,} windows")
    
    # Prepare shared data
    shared_data = {
        'train_data': data_loader.train_data,
        'building_windows': building_windows
    }
    
    # Feature modes to test
    feature_modes = ['no_features', 'all_features']
    total_tests = len(valid_models) * len(feature_modes)
    
    logger.section(f"STARTING ABLATION STUDY ({total_tests} tests)")
    logger.logger.info(f"   Models: {len(valid_models)} × Feature Modes: {len(feature_modes)} = {total_tests} tests")
    logger.logger.info("")
    
    # Display initial overview table if rich is available
    if RICH_AVAILABLE:
        console.print()
        console.print(Rule("[bold magenta]🚀 Starting Ablation Study[/]", style="magenta"))
        console.print()
        
        # Overview table
        overview_table = Table(title="📊 Experiment Overview", box=box.ROUNDED, border_style="cyan")
        overview_table.add_column("Setting", style="cyan", no_wrap=True)
        overview_table.add_column("Value", style="green")
        overview_table.add_row("Models", str(len(valid_models)))
        overview_table.add_row("Feature Modes", "no_features, all_features")
        overview_table.add_row("Total Tests", f"[bold]{total_tests}[/bold]")
        overview_table.add_row("Buildings", str(len(building_windows)))
        overview_table.add_row("Total Windows", f"{total_windows_loaded:,}")
        overview_table.add_row("Max Windows/Building", str(args.max_windows))
        overview_table.add_row("Output Dir", str(output_dir.name))
        console.print(overview_table)
        console.print()
        
        # Model details table
        model_table = Table(title="🤖 Models to Test", box=box.ROUNDED, border_style="blue")
        model_table.add_column("#", style="dim", width=3)
        model_table.add_column("Model", style="cyan")
        model_table.add_column("Size", justify="right", style="yellow")
        model_table.add_column("Category", style="magenta")
        model_table.add_column("Type", style="green")
        model_table.add_column("Workers", justify="right", style="blue")
        
        for idx, model in enumerate(valid_models, 1):
            config = MODEL_CONFIGS[model]
            model_type = "🧠 Reasoning" if config.is_reasoning else "📝 Standard"
            model_table.add_row(
                str(idx),
                model,
                f"{config.size_gb:.1f}GB",
                config.size_category.upper(),
                model_type,
                str(config.total_workers)
            )
        console.print(model_table)
        console.print()
    
    # Run tests - track best results for live stats
    all_results = []
    experiment_start = time.time()
    test_idx = 0
    best_f1 = 0.0
    best_model = ""
    total_successful_tests = 0
    total_failed_tests = 0
    
    # Calculate windows per building (average)
    windows_per_building = args.max_windows if args.max_windows > 0 else 100
    
    # Setup Ollama instances before running experiments
    ollama_ports = setup_ollama_for_experiment()
    if not ollama_ports:
        logger.error("Cannot proceed without Ollama instances!")
        return
    
    # Show experiment start
    if RICH_AVAILABLE:
        console.print(Rule("[bold green]🔬 Running Experiments[/]", style="green"))
        console.print()
    
    # Create Rich progress tracker
    progress_tracker = SimpleProgressTracker(
        total_tests=total_tests,
        total_buildings=len(building_windows),
        windows_per_building=windows_per_building
    )
    progress_tracker.set_ollama_status(ollama_ports, "Running")
    
    # Start the live display
    print()  # Add space before progress
    progress_tracker.start()
    
    try:
        current_model_name = None
        
        for model_idx, model_name in enumerate(valid_models, 1):
            model_config = MODEL_CONFIGS[model_name]
            
            # Setup model ONCE per model (before all feature modes)
            if current_model_name != model_name:
                # Clear previous model and setup new one
                ollama_ports = setup_model_for_test(model_name, model_config)
                
                if not ollama_ports:
                    logger.error(f"Failed to setup {model_name}, skipping...")
                    # Skip all feature modes for this model
                    for _ in feature_modes:
                        test_idx += 1
                        total_failed_tests += 1
                    continue
                
                # Update progress tracker with new Ollama status
                progress_tracker.set_ollama_status(ollama_ports, "Running")
                current_model_name = model_name
            
            for feature_mode in feature_modes:
                test_idx += 1
                
                # Start test in tracker
                progress_tracker.start_test(test_idx, model_name, feature_mode)
                progress_tracker.render()
                
                test_start = time.time()
                result = run_model_test(
                    model_name=model_name,
                    model_config=model_config,
                    feature_mode=feature_mode,
                    building_ids=list(building_windows.keys()),
                    shared_data=shared_data,
                    window_size=args.window_size,
                    logger=logger,
                    progress_tracker=progress_tracker,
                    live_display=None,  # Using simple tracker now
                    prompt_technique=args.prompt_technique,  # From CLI
                    num_few_shot=args.num_few_shot,  # From CLI
                    reasoning_variant=args.reasoning_variant  # From CLI
                )
                test_duration = time.time() - test_start
                
                if result:
                    all_results.append(asdict(result))
                    total_successful_tests += 1
                    
                    # Track best result
                    if result.mean_f1 > best_f1:
                        best_f1 = result.mean_f1
                        best_model = f"{model_name} ({feature_mode})"
                    
                    progress_tracker.complete_test(True, result.mean_f1)
                    
                    # Save intermediate results
                    with open(output_dir / 'results_intermediate.json', 'w') as f:
                        json.dump(all_results, f, indent=2, default=str)
                else:
                    total_failed_tests += 1
                    progress_tracker.complete_test(False, 0.0)
                
                progress_tracker.render()
    
    finally:
        # Ensure cursor is visible
        progress_tracker.finalize()
    
    # Print final results
    print()
    print("=" * 70)
    print("🎉 ABLATION STUDY COMPLETE")
    print("=" * 70)
    
    total_time = time.time() - experiment_start
    
    # Final summary with beautiful display
    if RICH_AVAILABLE:
        # Final stats panel
        final_stats = Table(show_header=False, box=box.ROUNDED, border_style="green", padding=(0, 2))
        final_stats.add_column("", style="cyan")
        final_stats.add_column("", style="white")
        
        hours = int(total_time // 3600)
        mins = int((total_time % 3600) // 60)
        secs = int(total_time % 60)
        
        final_stats.add_row("⏱️ Total Duration", f"{hours:02d}:{mins:02d}:{secs:02d} ({total_time:.1f}s)")
        final_stats.add_row("✅ Successful Tests", f"[bold green]{total_successful_tests}[/]/{total_tests}")
        final_stats.add_row("❌ Failed Tests", f"[bold red]{total_failed_tests}[/]" if total_failed_tests > 0 else "0")
        final_stats.add_row("🏆 Best Model", f"[bold cyan]{best_model}[/]")
        final_stats.add_row("⭐ Best F1 Score", f"[bold yellow]{best_f1:.4f}[/]")
        final_stats.add_row("📁 Results Saved", str(output_dir))
        
        console.print(Panel(final_stats, title="[bold]📊 Final Results[/]", border_style="green"))
        console.print()
    
    logger.header("ABLATION STUDY COMPLETE")
    logger.logger.info(f"⏱️ Total time: {total_time/3600:.2f} hours ({total_time:.1f}s)")
    logger.logger.info(f"✅ Successful tests: {len(all_results)}/{total_tests}")
    logger.logger.info(f"🏆 Best: {best_model} with F1={best_f1:.4f}")
    logger.logger.info("")
    
    # Save final results
    logger.save_metrics()
    
    with open(output_dir / 'results_final.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    # Generate summary tables
    if all_results:
        generate_summary_tables(all_results, output_dir, logger)
    
    logger.logger.info(f"\n📁 Results saved to: {output_dir}/")
    logger.logger.info(f"   • results_final.json")
    logger.logger.info(f"   • ablation_{timestamp}_metrics.csv")
    logger.logger.info(f"   • summary_by_model.csv")
    logger.logger.info(f"   • summary_by_size.csv")
    logger.logger.info(f"   • feature_impact.csv")


def generate_summary_tables(results: List[Dict], output_dir: Path, logger: AblationLogger):
    """Generate comprehensive summary tables"""
    
    logger.section("GENERATING SUMMARY TABLES")
    
    # Convert to DataFrame
    summary_data = []
    for r in results:
        summary_data.append({
            'model': r['model_name'],
            'feature_mode': r['feature_mode'],
            'size_category': r['model_config'].get('size_category', 'unknown'),
            'size_gb': r['model_config'].get('size_gb', 0),
            'is_reasoning': r['model_config'].get('is_reasoning', False),
            'buildings_tested': r['total_buildings'],
            'buildings_success': r['successful_buildings'],
            'success_rate': r['successful_buildings'] / r['total_buildings'] if r['total_buildings'] > 0 else 0,
            'mean_f1': r['mean_f1'],
            'std_f1': r['std_f1'],
            'median_f1': r['median_f1'],
            'mean_precision': r['mean_precision'],
            'mean_recall': r['mean_recall'],
            'mean_accuracy': r['mean_accuracy'],
            'total_tp': r['total_tp'],
            'total_fp': r['total_fp'],
            'total_tn': r['total_tn'],
            'total_fn': r['total_fn'],
        })
    
    df = pd.DataFrame(summary_data)
    
    # 1. Summary by model (comparing no_features vs all_features)
    logger.logger.info("\n📊 TABLE 1: Summary by Model")
    pivot_df = df.pivot_table(
        index=['model', 'size_category', 'size_gb', 'is_reasoning'],
        columns='feature_mode',
        values='mean_f1',
        aggfunc='first'
    ).reset_index()
    
    if 'no_features' in pivot_df.columns and 'all_features' in pivot_df.columns:
        pivot_df['improvement'] = pivot_df['all_features'] - pivot_df['no_features']
        pivot_df['improvement_pct'] = (pivot_df['improvement'] / pivot_df['no_features'] * 100).round(2)
    
    pivot_df = pivot_df.sort_values('size_gb')
    pivot_df.to_csv(output_dir / 'summary_by_model.csv', index=False)
    logger.logger.info(pivot_df.to_string(index=False))
    
    # 2. Summary by model size category
    logger.logger.info("\n📊 TABLE 2: Summary by Model Size Category")
    size_summary = df.groupby(['size_category', 'feature_mode']).agg({
        'mean_f1': ['mean', 'std'],
        'mean_precision': 'mean',
        'mean_recall': 'mean',
        'success_rate': 'mean'
    }).round(4)
    size_summary.columns = ['_'.join(col).strip() for col in size_summary.columns.values]
    size_summary = size_summary.reset_index()
    size_summary.to_csv(output_dir / 'summary_by_size.csv', index=False)
    logger.logger.info(size_summary.to_string(index=False))
    
    # 3. Feature impact analysis
    logger.logger.info("\n📊 TABLE 3: Feature Impact Analysis")
    no_feat = df[df['feature_mode'] == 'no_features'].set_index('model')
    all_feat = df[df['feature_mode'] == 'all_features'].set_index('model')
    
    feature_impact = pd.DataFrame({
        'model': no_feat.index,
        'size_gb': no_feat['size_gb'],
        'is_reasoning': no_feat['is_reasoning'],
        'f1_no_features': no_feat['mean_f1'],
        'f1_all_features': all_feat['mean_f1'],
        'f1_improvement': all_feat['mean_f1'] - no_feat['mean_f1'],
        'precision_improvement': all_feat['mean_precision'] - no_feat['mean_precision'],
        'recall_improvement': all_feat['mean_recall'] - no_feat['mean_recall'],
    }).reset_index(drop=True)
    
    feature_impact = feature_impact.sort_values('f1_improvement', ascending=False)
    feature_impact.to_csv(output_dir / 'feature_impact.csv', index=False)
    logger.logger.info(feature_impact.to_string(index=False))
    
    # 4. Best models summary
    logger.logger.info("\n🏆 TOP 5 MODELS (by mean F1 with all_features):")
    top_models = df[df['feature_mode'] == 'all_features'].nlargest(5, 'mean_f1')
    for _, row in top_models.iterrows():
        emoji = "🧠" if row['is_reasoning'] else "📝"
        logger.logger.info(f"   {emoji} {row['model']:25s} | F1={row['mean_f1']:.4f} | {row['size_category']}")
    
    # 5. Reasoning vs Standard comparison
    logger.logger.info("\n🔬 REASONING vs STANDARD MODELS:")
    reasoning_df = df[df['is_reasoning'] == True]
    standard_df = df[df['is_reasoning'] == False]
    
    if len(reasoning_df) > 0 and len(standard_df) > 0:
        for mode in ['no_features', 'all_features']:
            r_f1 = reasoning_df[reasoning_df['feature_mode'] == mode]['mean_f1'].mean()
            s_f1 = standard_df[standard_df['feature_mode'] == mode]['mean_f1'].mean()
            logger.logger.info(f"   {mode:15s}: Reasoning={r_f1:.4f}, Standard={s_f1:.4f}, Δ={r_f1-s_f1:+.4f}")
    
    # Note: Ollama instances are kept alive for future use
    print("\n✅ Experiment complete! Ollama instances remain running for future experiments.")


if __name__ == '__main__':
    main()

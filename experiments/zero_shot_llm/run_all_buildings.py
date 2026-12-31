#!/usr/bin/env python3
"""
All Buildings LLM Anomaly Detection Test - FULL PRECISION, NO LIMITS
────────────────────────────────────────────────────────────────────────

Processes ALL buildings with comprehensive logging:
- Building-wise F1 scores, precision, recall, accuracy (full precision - no limits)
- Window-level predictions with timestamps (all data preserved)
- LLM prompt/response logging (complete - no truncation)
- Smart window selection (always ON - skip non-anomalous windows)
- Building-specific log directories (like run_single_building.py)
- CSV exports with building-wise metrics and timestamp-level predictions
- Complete folder structure for organized outputs

NO LIMITS:
- No character truncation
- No formatting precision limits (no .4f)
- No maximum record counts
- Full data preservation throughout

Automatic Ollama management:
- Starts Ollama if not running
- Pulls model if not available
- Warms up model before processing
- Keeps model alive for entire experiment

Usage:
    python run_all_buildings.py --model llama3:8b
    python run_all_buildings.py --model llama3:8b --max-buildings 10
    python run_all_buildings.py --model mistral:latest --window-size 48
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import sys
import gc
import random
import fcntl
import argparse
import time
import logging
import json
import csv
from pathlib import Path
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Any, Tuple
from contextlib import nullcontext
from dataclasses import dataclass, asdict, field
import warnings
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score, 
    confusion_matrix, roc_auc_score, average_precision_score
)
from tqdm import tqdm
from rich import box
from rich.console import Console
from rich.table import Table
from rich.live import Live
from rich.logging import RichHandler
from rich.panel import Panel
from rich.layout import Layout
import subprocess
import requests
import os

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from energy_anomaly_detection.data.data_loader import DataLoader
from energy_anomaly_detection.data.temporal_filter import TemporalFilter
from energy_anomaly_detection.models.ollama_models import (
    SMALLEST_CONTEXT, OllamaModel, get_ollama_base_url, get_thinking_modes, model_context, model_is_available
)
from energy_anomaly_detection.models import model_names
from energy_anomaly_detection.models.api_models import APIModel
from energy_anomaly_detection import parallel
from energy_anomaly_detection.models import ollama_version
from energy_anomaly_detection.prompts.prompt_builder import METER_PROFILES, PromptBuilder
from energy_anomaly_detection.schemas.response_schemas import anomaly_indices_schema
from energy_anomaly_detection.utils.enhanced_experiment_logger import (
    EnhancedExperimentLogger, WindowLog, BuildingLog, LLMInteractionLog
)
from energy_anomaly_detection.data.feature_registry import (
    FeatureRegistry, PromptRegistry, print_available_options
)
# Import advanced metrics
from energy_anomaly_detection import about, palette
from energy_anomaly_detection.utils import cpu_guard, notify
from energy_anomaly_detection.utils.busy import working
from energy_anomaly_detection.utils.run_screen import RunScreen
from energy_anomaly_detection.utils.time_left import TimeLeft, anomalous_windows, normal_sample_size
from energy_anomaly_detection.evaluation import recalculate
from energy_anomaly_detection.evaluation.advanced_metrics import (
    EXTRA_SCORES, METRICS_VERSION, compute_extra_scores, compute_auc_pr, compute_auc_roc, compute_vus_pr, compute_vus_roc,
    compute_range_f_score, compute_all_advanced_metrics, compute_avg_windowed_f1
)
# Import temperature configuration
from config import PromptTechnique, first_temperature


# METRIC FORMATTING UTILITIES
# Evaluation metrics use 4 decimal places for display
# Other numerical values keep full precision

METRIC_PRECISION = 4  # Decimal places for evaluation metrics

EVALUATION_METRIC_FIELDS = {
    'f1_score', 'precision', 'recall', 'accuracy',
    'auc_pr', 'auc_roc', 'vus_pr', 'vus_roc',
    'range_precision', 'range_recall', 'range_f_score',
    'window_f1_score', 'window_precision', 'window_recall', 'window_accuracy',
    'window_auc_pr', 'window_auc_roc', 'window_vus_pr', 'window_vus_roc',
    'window_range_precision', 'window_range_recall', 'window_range_f_score',
    'overall_f1', 'overall_precision', 'overall_recall', 'overall_accuracy',
    'overall_auc_pr', 'overall_auc_roc', 'overall_vus_pr', 'overall_vus_roc',
    'overall_range_precision', 'overall_range_recall', 'overall_range_f_score',
    'avg_windowed_f1', 'avg_windowed_f1_weighted',
    # LLM-processed only metrics (FAIR COMPARISON - excludes skipped no-anomaly windows)
    'llm_processed_f1', 'llm_processed_precision', 'llm_processed_recall', 'llm_processed_accuracy',
    'llm_processed_auc_pr', 'llm_processed_auc_roc',
    'llm_processed_vus_pr', 'llm_processed_vus_roc',
    'llm_processed_range_precision', 'llm_processed_range_recall', 'llm_processed_range_f_score',
    'avg_window_f1_processed', 'avg_window_f1_all',
    'avg_window_precision', 'avg_window_recall', 'avg_window_accuracy',
    'false_alarm_rate', 'estimated_precision', 'estimated_f1',
    'specificity', 'false_positive_rate', 'false_negative_rate',
    'roc_auc', 'avg_precision',
    *(f'{prefix}{name}' for prefix in ('', 'overall_', 'llm_processed_') for name in EXTRA_SCORES),
}


def format_metric_value(value: Any, field_name: str = '') -> Any:
    """
    Format a metric value with appropriate precision.
    
    - Evaluation metrics: 4 decimal places
    - Other numeric values: full precision
    - Non-numeric values: unchanged
    
    Args:
        value: The value to format
        field_name: Name of the field (used to determine if it's an evaluation metric)
    
    Returns:
        Formatted value
    """
    if value is None:
        return value
    
    # Check if this is an evaluation metric field
    is_eval_metric = field_name in EVALUATION_METRIC_FIELDS
    
    # For evaluation metrics, round to 4 decimal places
    if is_eval_metric and isinstance(value, (int, float)):
        return round(float(value), METRIC_PRECISION)
    
    return value


def format_row_metrics(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Format all metrics in a row dictionary with appropriate precision.
    
    Evaluation metrics get 4 decimal places, other values unchanged.
    """
    return {k: format_metric_value(v, k) for k, v in row.items()}


# OLLAMA MANAGEMENT FUNCTIONS (AUTOMATIC - NO ARGUMENTS NEEDED)

# Support custom Ollama port via OLLAMA_HOST environment variable
# Example: OLLAMA_HOST=localhost:11435 python run_all_buildings.py ...
def get_ollama_port() -> int:
    """Get Ollama port from OLLAMA_HOST env var or default to 11434"""
    ollama_host = os.environ.get('OLLAMA_HOST', 'localhost:11434')
    if ':' in ollama_host:
        try:
            return int(ollama_host.split(':')[-1])
        except ValueError:
            pass
    return 11434

OLLAMA_PORT = get_ollama_port()
OLLAMA_KEEP_ALIVE = '48h'
OLLAMA_NUM_PARALLEL = 8

# Supported providers
SUPPORTED_PROVIDERS = ['ollama', 'openrouter', 'gemini', 'deepseek']


def create_model(model_name: str, provider: str, api_key: str = None, logger=None,
                 thinking: str = 'default', seed: Optional[int] = None):
    """
    Create appropriate model instance based on provider.
    
    Args:
        model_name: Name of the model
        provider: Provider type ('ollama', 'openrouter', 'gemini')
        api_key: API key for cloud providers (optional, can use env vars)
        logger: Logger instance
        thinking: Ollama thinking mode (default/on/off)
        seed: Ollama random seed, or None for a new one each time
    
    Returns:
        Model instance (OllamaModel or APIModel)
    """
    provider = provider.lower()
    
    if provider == 'ollama':
        return OllamaModel(model_name, logger=logger, thinking=thinking, seed=seed)
    elif provider in ['openrouter', 'gemini', 'deepseek']:
        return APIModel(model_name, provider=provider, api_key=api_key, logger=logger)
    else:
        raise ValueError(f"Unsupported provider: {provider}. Supported: {SUPPORTED_PROVIDERS}")


def check_ollama_running(port: Optional[int] = None, timeout: int = 5) -> bool:
    """Check if Ollama is running on the specified port, or on the one that this run uses"""
    port = port or get_ollama_port()
    try:
        response = requests.get(f"http://localhost:{port}/api/tags", timeout=timeout)
        return response.status_code == 200
    except:
        return False


def get_available_models(port: int = OLLAMA_PORT) -> List[str]:
    """Get list of models available in Ollama"""
    try:
        response = requests.get(f"http://localhost:{port}/api/tags", timeout=5)
        if response.status_code == 200:
            models_data = response.json()
            return [m['name'] for m in models_data.get('models', [])]
        return []
    except:
        return []


def stop_ollama() -> bool:
    """Stop all Ollama instances and free GPU memory"""
    print(" Stopping existing Ollama instances...", end=' ', flush=True)
    try:
        subprocess.run(['pkill', '-9', '-f', 'ollama'], capture_output=True, timeout=10)
        time.sleep(2)
        check = subprocess.run(['pgrep', '-f', 'ollama'], capture_output=True)
        if check.returncode == 0:
            subprocess.run(['pkill', '-9', 'ollama'], capture_output=True)
            time.sleep(2)
        print("")
        return True
    except Exception as e:
        print(f" ({e})")
        return False


def start_ollama(port: int = OLLAMA_PORT) -> bool:
    """Start Ollama server with optimized settings"""
    if check_ollama_running(port):
        return True

    env = os.environ.copy()
    env['OLLAMA_HOST'] = f'0.0.0.0:{port}'
    env['OLLAMA_KEEP_ALIVE'] = OLLAMA_KEEP_ALIVE
    env['OLLAMA_NUM_PARALLEL'] = str(OLLAMA_NUM_PARALLEL)
    try:
        subprocess.Popen(
            ['ollama', 'serve'],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True
        )
    except OSError:
        return False
    for _ in range(30):
        time.sleep(1)
        if check_ollama_running(port):
            return True
    return False


def pull_model(model_name: str, port: int = OLLAMA_PORT) -> bool:
    """Download a model, showing Ollama's own progress, unless it is already installed"""
    if model_is_available(model_name, get_available_models(port)):
        return True

    env = os.environ.copy()
    env['OLLAMA_HOST'] = f'localhost:{port}'
    try:
        # No time limit: large models can take hours on a slow connection
        return subprocess.run(['ollama', 'pull', model_name], env=env).returncode == 0
    except OSError:
        return False


def warm_up_model(model_name: str, port: int = OLLAMA_PORT) -> bool:
    """Load the model by sending a simple request"""
    try:
        response = requests.post(
            f"http://localhost:{port}/api/generate",
            json={
                "model": model_name,
                "prompt": "Hello",
                "stream": False,
                "options": {"num_predict": 5}
            },
            timeout=120
        )
        return response.status_code == 200
    except requests.RequestException:
        return False


def ensure_ollama_ready(model_name: str) -> bool:
    """Start Ollama if needed, download the model if needed, and load it"""
    console = palette.Console()
    if not check_ollama_running(OLLAMA_PORT):
        with working(f"Starting Ollama on port {OLLAMA_PORT}", console):
            started = start_ollama(OLLAMA_PORT)
        if not started:
            console.print(f"[red]Could not start Ollama on port {OLLAMA_PORT}.[/red] Start it with: ollama serve")
            return False

    if not ollama_version.update_if_too_old(model_name, f"http://localhost:{OLLAMA_PORT}/api"):
        console.print(f"[red]Ollama is too old for {model_name} and was not updated.[/red] Run: ./start.sh setup --update")
        return False
    if not model_is_available(model_name, get_available_models(OLLAMA_PORT)):
        console.print(f"Downloading [bold]{model_name}[/bold]")
    if not pull_model(model_name, OLLAMA_PORT):
        console.print(f"[red]Could not download {model_name}.[/red] Check the model name and connection.")
        if model_names.exists(model_name) is False:
            similar = model_names.suggest(model_name, get_available_models(OLLAMA_PORT))
            console.print("Ollama has no model with this name." + (f" Did you mean: {', '.join(similar)}" if similar else ""))
        return False

    with working(f"Loading {model_name}", console):
        loaded = warm_up_model(model_name, OLLAMA_PORT)
    if loaded:
        console.print(f"[green]✓[/green] Ollama ready with [bold]{model_name}[/bold]")
    else:
        console.print(f"[yellow]{model_name} did not answer the warm-up request; continuing.[/yellow]")
    return True


# WINDOW SIZE CONFIGURATIONS

WINDOW_SIZES = {
    '1day': 24,
    '2day': 48,
    '3day': 72,
    '1week': 168
}


# BUILDING-SPECIFIC LOGGER CLASS (Like run_single_building.py)

def describe_answer(window: Optional[WindowLog]) -> Optional[Dict[str, Any]]:
    """Return what the screens show of the last answer."""
    if window is None:
        return None
    correct = sum(1 for truth, guess in zip(window.true_labels, window.predictions or []) if truth and guess)
    return {'building': int(window.building_id), 'failed': not window.success, 'hours': window.total_points,
            'flagged': window.predicted_anomaly_count, 'correct': correct, 'true': window.true_anomaly_count}


def window_status(window: WindowLog) -> str:
    """Return skipped (no anomaly labels, so not asked), answered or failed."""
    return 'skipped' if window.was_skipped else 'answered' if window.success else 'failed'


class BuildingSpecificLogger:
    """
    Creates separate log directories and files for each building.
    Mirrors the structure of run_single_building.py
    """
    
    def __init__(self, building_id: int, base_experiment_dir: Path, 
                 model_name: str, window_size: int, logger: logging.Logger):
        """
        Initialize building-specific logger
        
        Args:
            building_id: Building ID
            base_experiment_dir: Base experiment directory
            model_name: LLM model name
            window_size: Window size in hours
            logger: Main Python logger
        """
        self.building_id = building_id
        self.model_name = model_name
        self.window_size = window_size
        self.main_logger = logger
        
        # Create building-specific directory
        self.building_dir = base_experiment_dir / f"building_{building_id}"
        self.building_dir.mkdir(parents=True, exist_ok=True)
        
        # Define log file paths (same structure as run_single_building.py)
        self.window_log_path = self.building_dir / "window_predictions.jsonl"
        self.building_log_path = self.building_dir / "building_summary.json"
        self.llm_log_path = self.building_dir / "llm_interactions.jsonl"
        self.config_path = self.building_dir / "building_config.json"
        self.predictions_csv_path = self.building_dir / "predictions_detailed.csv"
        self.windows_csv_path = self.building_dir / "windows.csv"
        self.failures_path = self.building_dir / "failed_windows.txt"
        self.readings: Dict[int, List[float]] = {}  # Meter readings by window, for the CSV
        self.rejected: Dict[int, List[Dict[str, Any]]] = {}  # Attempts without a usable answer, by window
        
        # Initialize log files
        self._initialize_log_files()
        
        # Stats tracking
        self.stats = {
            'windows_logged': 0,
            'llm_interactions_logged': 0
        }
        
        # Store all window logs for CSV export
        self.window_logs: List[WindowLog] = []
        self._writing = threading.Lock()  # Long answers of several windows must not mix in one file
    
    def _initialize_log_files(self):
        """Create/clear all log files"""
        for path in [self.window_log_path, self.llm_log_path]:
            path.write_text("")
        self.failures_path.unlink(missing_ok=True)  # Written again only if windows still fail
    
    def save_config(self, config: Dict[str, Any]):
        """Save building configuration"""
        with open(self.config_path, 'w') as f:
            json.dump(config, f, indent=2, default=str)
    
    def log_window(self, window_log: WindowLog):
        """Log a single window's predictions"""
        # Store for later CSV export
        self.window_logs.append(window_log)
        
        # Write to JSONL (full precision - no formatting limits)
        with open(self.window_log_path, 'a') as f:
            f.write(json.dumps(window_log.to_dict(), default=str) + '\n')
        
        self.stats['windows_logged'] += 1
    
    def log_llm_interaction(self, llm_log: LLMInteractionLog):
        """Log LLM prompt and response - COMPLETE, NO TRUNCATION"""
        with self._writing, open(self.llm_log_path, 'a') as f:
            f.write(json.dumps(llm_log.to_dict(), default=str) + '\n')
        if llm_log.attempts:
            self.rejected[llm_log.window_index] = llm_log.attempts
        
        self.stats['llm_interactions_logged'] += 1
    
    def log_building_summary(self, building_log: BuildingLog):
        """Save building summary as JSON - FULL PRECISION"""
        # Resume treats this file as proof of completion, so it must never be partial.
        temporary_path = self.building_log_path.with_suffix('.json.tmp')
        with open(temporary_path, 'w') as f:
            json.dump(building_log.to_dict(), f, indent=2, default=str)
        os.replace(temporary_path, self.building_log_path)
    
    def export_predictions_csv(self) -> Path:
        """Write one row for every hour, with everything needed to calculate any other metric later"""
        def rows():
            for window in self.window_logs:
                reasons = {e.get('index'): e.get('reason', '') for e in window.explanations or [] if isinstance(e, dict)}
                readings = self.readings.get(window.window_index, [])
                predictions = window.predictions or []
                for hour, (timestamp, true_label) in enumerate(zip(window.timestamps, window.true_labels)):
                    yield {
                        'timestamp': timestamp,
                        'building_id': self.building_id,
                        'window_index': window.window_index,
                        'hour_in_window': hour,
                        'meter_reading': readings[hour] if hour < len(readings) else '',
                        'true_label': true_label,
                        'predicted_label': predictions[hour] if hour < len(predictions) else 0,
                        'status': window_status(window),
                        'explanation': reasons.get(hour, ''),
                        'normal_sample': window.normal_sample,
                        'window_size_hours': window.window_size_hours,
                        'llm_model': window.llm_model,
                        'prompt_technique': window.prompt_technique,
                        'prompt_profile': window.prompt_profile,
                        'thinking_mode': window.thinking_mode,
                    }
        self._write_csv(self.predictions_csv_path, rows())
        return self.predictions_csv_path

    def export_windows_csv(self) -> None:
        """Write one row for every window: its status, scores, attempts and cost"""
        scores = ('f1_score', 'precision', 'recall', 'accuracy', 'range_precision', 'range_recall', 'range_f_score',
                  'auc_pr', 'auc_roc', 'vus_pr', 'vus_roc')

        def rows():
            for window in self.window_logs:
                status = window_status(window)
                scored = status == 'answered' and window.true_anomaly_count > 0
                rejected = self.rejected.get(window.window_index, [])
                yield {
                    'building_id': self.building_id,
                    'window_index': window.window_index,
                    'start': window.timestamp_start,
                    'end': window.timestamp_end,
                    'hours': window.total_points,
                    'status': status,
                    'true_anomalies': window.true_anomaly_count,
                    'predicted_anomalies': window.predicted_anomaly_count,
                    # Empty, not 0, where the model gave no answer to score
                    **{name: format_metric_value(getattr(window, name), name) if scored else '' for name in scores},
                    'rejected_attempts': len(rejected),
                    'problems': '; '.join(attempt['problem'] for attempt in rejected),
                    'seconds': round(window.processing_time_seconds, 3),
                    'prompt_tokens': window.prompt_tokens,
                    'completion_tokens': window.completion_tokens,
                }
        self._write_csv(self.windows_csv_path, rows())

    def export_failures(self) -> None:
        """Write the failed windows for reading: what was wrong with every attempt, and what the model said"""
        failed = [window for window in self.window_logs if window_status(window) == 'failed']
        if not failed:
            return
        with open(self.failures_path, 'w') as f:
            f.write(f"Building {self.building_id}, {self.model_name}, {self.window_size}h: {len(failed)} failed windows\n"
                    "The scores count a failed window as nothing found.\n")
            for window in failed:
                f.write(f"\n{'=' * 80}\nWindow {window.window_index}, {window.timestamp_start} to {window.timestamp_end}\n"
                        f"Problem: {window.error_message}\n")
                for attempt in self.rejected.get(window.window_index, []):
                    f.write(f"\n--- Attempt {attempt['attempt']}: {attempt['problem']} "
                            f"({attempt['completion_tokens']} tokens, {attempt['seconds']:.1f} s)\n{attempt['raw_response']}\n")

    @staticmethod
    def _write_csv(path: Path, rows) -> None:
        writer = None
        with open(path, 'w', newline='') as f:
            for row in rows:
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    
    def get_stats(self) -> Dict[str, int]:
        """Get current logging statistics"""
        return self.stats.copy()


# LOGGING SETUP

def setup_logging(experiment_name: str, log_dir: Path, console: Optional[Console] = None,
                  verbose: bool = False) -> logging.Logger:
    """Write full details to the log file; show only errors in the terminal unless verbose"""
    logger = logging.getLogger('all_buildings_test')
    logger.setLevel(logging.DEBUG)
    logger.handlers = []
    
    log_file = log_dir / f"{experiment_name}_main.log"
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    logger.addHandler(fh)
    
    # RichHandler prints above the progress bars instead of through them
    ch = RichHandler(console=console, show_path=False, markup=False)
    ch.setLevel(logging.INFO if verbose else logging.ERROR)
    logger.addHandler(ch)

    # How each answer is read, step by step: about 30 lines for every window
    logger.getChild('steps').setLevel(logging.DEBUG if verbose else logging.ERROR)
    
    return logger


def get_building_windows(building_data: pd.DataFrame, window_size: int, 
                        stride: Optional[int] = None,
                        time_range: str = 'all') -> List[pd.DataFrame]:
    """Create sliding windows from building data with optional time-range filtering.

    When windows do not overlap, hours left over at the end form one shorter last
    window, so every hour is tested exactly once.
    
    Args:
        building_data: DataFrame with building data (must have 'timestamp' column)
        window_size: Window size in hours
        stride: Stride between windows (default: same as window_size)
        time_range: Time range filter:
            - 'all': Include all windows (no filtering)
            - 'daytime': Only windows starting between 6 AM and 6 PM (6:00-17:59)
            - 'nighttime': Only windows starting between 6 PM and 6 AM (18:00-5:59)
    
    Returns:
        List of window DataFrames
    """
    if stride is None:
        stride = window_size
    
    windows = []
    # Overlapping or spaced windows keep only full windows
    last_start = len(building_data) - (1 if stride == window_size else window_size)
    for i in range(0, last_start + 1, stride):
        window = building_data.iloc[i:i+window_size].copy()
        
        # Apply time-range filter based on window START hour
        if time_range != 'all' and 'timestamp' in window.columns:
            start_hour = window['timestamp'].iloc[0].hour
            
            if time_range == 'daytime':
                # Daytime: window starts between 6 AM (6) and 6 PM (18) - hours 6-17
                if not (6 <= start_hour < 18):
                    continue
            elif time_range == 'nighttime':
                # Nighttime: window starts between 6 PM (18) and 6 AM (6) - hours 18-23 or 0-5
                if not (start_hour >= 18 or start_hour < 6):
                    continue
        
        windows.append(window)
    
    return windows


# Fixed so every model, prompt, and thinking mode is tested on the same normal windows
NORMAL_WINDOW_SEED = 42


def parse_seed(value: str) -> Optional[int]:
    """Validate a --seed value: a whole number, or none for a new seed each time"""
    if value.lower() == 'none':
        return None
    if not value.isdecimal():
        raise argparse.ArgumentTypeError('use a whole number, or none')
    return int(value)


def parse_normal_windows(value: str) -> str:
    """Validate a --normal-windows value: off, all, a percentage, or a count per building"""
    text = value.strip().lower()
    if text in ('off', '0', '0%'):
        return 'off'
    if text in ('all', '100%'):
        return 'all'
    try:
        if text.endswith('%'):
            percent = float(text[:-1])
            if 0 < percent < 100:
                return f"{percent:g}%"
        elif int(text) > 0:
            return str(int(text))
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(
        f"{value!r} is not valid; use off, a percentage such as 10%, a number per building such as 20, or all"
    )


def select_normal_windows(windows: List[pd.DataFrame], setting: str, building_id: int) -> set:
    """Pick the windows without labeled anomalies to send to the model.

    A larger setting always includes the windows chosen by a smaller one.
    """
    normal = [index for index, window in enumerate(windows) if window['anomaly'].sum() == 0]
    if setting == 'off' or not normal:
        return set()
    if setting == 'all':
        return set(normal)
    if setting.endswith('%'):
        count = max(1, round(len(normal) * float(setting[:-1]) / 100))
    else:
        count = int(setting)
    random.Random(f"{NORMAL_WINDOW_SEED}:{int(building_id)}").shuffle(normal)
    return set(normal[:count])


def plan_calls(df: pd.DataFrame, buildings: List[int], window_size: int, stride: int,
               max_windows: Optional[int], normal_setting: str) -> Dict[int, np.ndarray]:
    """Return, for each building, the expected number of model calls after each window."""
    plan = {}
    for building_id, labels in df[df['building_id'].isin(buildings)].groupby('building_id')['anomaly']:
        anomalous = anomalous_windows(labels.to_numpy(), window_size, stride, max_windows)
        normal = int((~anomalous).sum())
        # Sampled normal windows can be anywhere, so spread them evenly
        share = normal_sample_size(normal, normal_setting) / normal if normal else 0
        plan[int(building_id)] = np.cumsum(np.where(anomalous, 1.0, share))
    return plan


def add_false_alarm_metrics(building_log: BuildingLog, window_logs: List[WindowLog]) -> None:
    """Summarize sampled normal windows and estimate scores as if all had been tested"""
    building_log.normal_windows_total = sum(1 for wl in window_logs if wl.true_anomaly_count == 0)
    tested = [wl for wl in window_logs if wl.normal_sample and wl.success]
    building_log.normal_windows_tested = len(tested)
    if not tested:
        return

    flagged_points = [sum(wl.predictions) for wl in tested]
    building_log.normal_windows_flagged = sum(1 for points in flagged_points if points)
    building_log.normal_false_positives = sum(flagged_points)
    building_log.false_alarm_rate = building_log.normal_windows_flagged / len(tested)

    true_positives = building_log.true_positives
    estimated_false_positives = (
        building_log.false_positives
        + building_log.normal_false_positives * building_log.normal_windows_total / len(tested)
    )
    flagged = true_positives + estimated_false_positives
    building_log.estimated_precision = true_positives / flagged if flagged else 0.0
    denominator = 2 * true_positives + estimated_false_positives + building_log.false_negatives
    building_log.estimated_f1 = 2 * true_positives / denominator if denominator else 0.0


def has_anomalies(window: pd.DataFrame) -> bool:
    """Check if window contains any anomalies"""
    return window['anomaly'].sum() > 0


def clean_previous_results(output_dir: Path, console: Console):
    """Clean all previous logs and results for fresh start"""
    
    if output_dir.exists():
        shutil.rmtree(output_dir)
        console.print(f"Removed {output_dir}")
    
    # Also clean any related directories
    project_root = Path(__file__).parent.parent.parent
    
    related_dirs = [
        project_root / "logs" / "all_buildings_llm",
        project_root / "outputs" / "all_buildings_llm",
    ]
    
    for d in related_dirs:
        if d.exists():
            shutil.rmtree(d)
            console.print(f"Removed {d}")


# WINDOW PROCESSING

def process_window(window: pd.DataFrame, window_index: int, building_id: int,
                   model: OllamaModel, prompt_builder: PromptBuilder,
                   feature_categories: List[str], 
                   prompt_technique: str,
                   window_size: int,
                   building_logger: BuildingSpecificLogger,
                   logger: logging.Logger,
                   explanation_needed: bool = True,
                   num_few_shot: int = 0,
                   reasoning_variant: str = 'universal',
                   prompt_profile: str = 'standard',
                   test_normal: bool = False,
                   saved: Optional[Dict[str, Any]] = None) -> tuple:
    """Process a single window - SMART SELECTION ALWAYS ON, FULL DATA
    
    Args:
        window: DataFrame containing window data
        window_index: Index of current window
        building_id: Building identifier
        model: OllamaModel instance
        prompt_builder: PromptBuilder instance
        feature_categories: List of feature categories to include
        prompt_technique: Prompt technique to use
        window_size: Size of the window
        building_logger: Building-specific logger
        logger: Main logger
        explanation_needed: If True, use explanation prompt and extract explanations
        num_few_shot: Number of few-shot examples to include (0=zero-shot)
        reasoning_variant: Reasoning variant for reasoning models (universal/compact/structured)
        prompt_profile: Versioned prompt profile (standard or one of METER_PROFILES)
        test_normal: Send the window to the model even if it has no labeled anomalies
        saved: An earlier good answer to reuse instead of asking the model, from ``load_saved_answers``
    """
    start_time = time.time()
    
    true_labels = window['anomaly'].values.tolist()
    true_anomaly_count = sum(true_labels)
    true_anomaly_ratio = true_anomaly_count / len(true_labels)
    
    timestamp_start = pd.Timestamp(window['timestamp'].iloc[0]).isoformat()
    timestamp_end = pd.Timestamp(window['timestamp'].iloc[-1]).isoformat()
    timestamps = [pd.Timestamp(ts).isoformat() for ts in window['timestamp'].values]
    
    window_log = WindowLog(
        building_id=building_id,
        window_index=window_index,
        timestamp_start=timestamp_start,
        timestamp_end=timestamp_end,
        window_size_hours=window_size,
        total_points=len(window),
        timestamps=timestamps,
        true_labels=true_labels,
        true_anomaly_count=true_anomaly_count,
        true_anomaly_ratio=true_anomaly_ratio,
        llm_model=model.model_name,
        prompt_profile=prompt_profile,
        thinking_mode=getattr(model, 'thinking', 'default'),
        explanation_needed=explanation_needed
    )
    
    # Store experiment configuration in window log for CSV export
    window_log.prompt_technique = prompt_technique
    window_log.num_few_shot = num_few_shot
    window_log.feature_categories = feature_categories if feature_categories else []
    
    window_log.normal_sample = test_normal and true_anomaly_count == 0

    # Smart selection: skip windows without anomalies unless sampled for false alarms
    if true_anomaly_count == 0 and not test_normal:
        window_log.was_skipped = True
        window_log.skip_reason = "no_anomalies"
        window_log.predictions = [0] * len(true_labels)
        window_log.predicted_anomaly_count = 0
        window_log.predicted_anomaly_ratio = 0.0
        window_log.processing_time_seconds = time.time() - start_time
        
        return window_log, False
    
    is_misaligned = False
    rejected: List[Dict[str, Any]] = []
    
    # Process with LLM
    try:
        meter_readings = window['meter_reading'].values.tolist()
        
        # ALWAYS extract feature data to get basic temporal info (weekday, hour, etc.)
        # even when feature_categories is empty, the temporal header needs this info
        feature_data = prompt_builder.extract_feature_data(
            window, feature_categories if feature_categories else []
        )
        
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
        
        prompt = prompt_builder.build_prompt(
            building_id=building_id,
            meter_readings=meter_readings,
            selected_categories=feature_categories,
            window_size=len(window),
            feature_data=flat_features,
            prompt_technique=prompt_technique,
            num_few_shot=num_few_shot,
            include_explanation=explanation_needed,
            reasoning_variant=reasoning_variant,
            prompt_profile=prompt_profile,
            start_hour=pd.Timestamp(window['timestamp'].iloc[0]).hour
        )
        
        # The second prompt version has its rules in a system prompt and makes Ollama return valid JSON
        system = prompt_builder.build_system_prompt(prompt_profile, explanation_needed)
        options = {'system': system, 'answer_schema': anomaly_indices_schema(len(window), explanation_needed)} if system else {}
        full_prompt = f"{system}\n\n{prompt}" if system else prompt

        # Set for the whole run in main, so that a continued run keeps its temperature
        current_temperature = getattr(model, 'first_temperature', None) or first_temperature(prompt_technique)
        
        if saved:
            if saved['full_prompt'] != full_prompt:
                # Not an Exception, so that it ends the run instead of counting as one more failed window
                palette.Console(stderr=True).print("[red]The prompt or the data has changed since this experiment ran, so its "
                                           "failed windows cannot be redone.[/red] The saved results are unchanged.")
                sys.exit(2)
            response = {**saved, 'content': saved['raw_response'], 'success': True}
            start_time -= saved['processing_time_seconds']  # Keep the time that the answer really took
        else:
            response = model.generate_response_with_retry(
                prompt=prompt,
                expected_length=len(window),
                base_temperature=current_temperature,
                max_retries=3,
                **options
            )
        
        llm_log = LLMInteractionLog(
            building_id=building_id,
            window_index=window_index,
            model_name=model.model_name,
            timestamp=saved['timestamp'] if saved else datetime.now().isoformat(),
            full_prompt=full_prompt,  # COMPLETE - NO TRUNCATION
            prompt_tokens=response.get('prompt_tokens', 0),
            raw_response=response.get('content', ''),  # COMPLETE - NO TRUNCATION
            completion_tokens=response.get('completion_tokens', 0),
            total_tokens=response.get('total_tokens', 0),
            inference_time=response.get('inference_time', 0),
            parsing_success=response.get('success', False),
            thinking=response.get('thinking', ''),
            temperature=response.get('temperature', current_temperature)
        )
        rejected = saved.get('attempts', []) if saved else [a for a in response.get('all_attempts', []) if a['problem']]
        llm_log.attempts = rejected
        
        window_log.retry_count = response.get('retry_count', 0)

        if response['success']:
            parsing_result = model.parse_response_robust(
                response_content=response['content'],
                building_id=building_id,
                expected_length=len(window)
            )
            
            # RETRY LOGIC: If parsing fails due to misalignment, retry with error feedback
            retry_attempted = False
            if not parsing_result.success or (parsing_result.predictions and len(parsing_result.predictions) != len(true_labels)):
                retry_attempted = True
                window_log.retry_count += 1
                if parsing_result.error_feedback:
                    rejected.append({
                        'attempt': len(rejected) + 1, 'temperature': current_temperature,
                        'seconds': round(response.get('inference_time', 0), 3),
                        'completion_tokens': response.get('completion_tokens', 0),
                        'problem': model.describe_problem(response, len(window)), 'raw_response': response['content'],
                    })
                    # Retry with error feedback
                    retry_response = model.generate_response_with_error_feedback(
                        prompt=prompt,
                        expected_length=len(window),
                        base_temperature=current_temperature,
                        error_feedback=parsing_result.error_feedback,
                        max_tokens_override=None,
                        **options
                    )
                    
                    if retry_response['success']:
                        parsing_result = model.parse_response_robust(
                            response_content=retry_response['content'],
                            building_id=building_id,
                            expected_length=len(window)
                        )
                        # Log retry response
                        llm_log.raw_response = retry_response.get('content', '')
                        llm_log.thinking = retry_response.get('thinking', '')
                        llm_log.inference_time += retry_response.get('inference_time', 0)
                        llm_log.prompt_tokens += retry_response.get('prompt_tokens', 0)
                        llm_log.completion_tokens += retry_response.get('completion_tokens', 0)
                        llm_log.total_tokens += retry_response.get('total_tokens', 0)
                    if not parsing_result.success or not retry_response['success']:
                        rejected.append({
                            'attempt': len(rejected) + 1, 'temperature': current_temperature,
                            'seconds': round(retry_response.get('inference_time', 0), 3),
                            'completion_tokens': retry_response.get('completion_tokens', 0),
                            'problem': model.describe_problem(retry_response, len(window)),
                            'raw_response': retry_response.get('content', ''),
                        })
            
            # Track if response was misaligned
            is_misaligned = False
            if parsing_result.success and len(parsing_result.predictions) == len(true_labels):
                predictions = parsing_result.predictions
                # Extract explanations if present (for explanation prompt technique)
                if parsing_result.explanations:
                    window_log.explanations = [e.dict() if hasattr(e, 'dict') else e for e in parsing_result.explanations]
            else:
                # MISALIGNMENT: Keep predictions but mark as misaligned - metrics will be set to 0
                is_misaligned = True
                if parsing_result.predictions:
                    predictions = parsing_result.predictions
                else:
                    predictions = [0] * len(window)  # Fallback only if no predictions at all
                
                window_log.success = False
                window_log.error_message = f"No usable answer, also after a correction request: {parsing_result.error_message}"
                window_log.response_aligned = False
                window_log.expected_length = len(true_labels)
                window_log.received_length = len(predictions) if predictions else 0
                
            llm_log.parsed_predictions = predictions if predictions is not None else []
        else:
            # Request failed - mark as failed
            predictions = [0] * len(window)
            llm_log.error_occurred = True
            llm_log.error_message = response.get('error_message', 'Unknown error')
            window_log.success = False
            window_log.error_message = llm_log.error_message
        
        # Always set predictions (never None) 
        window_log.predictions = predictions
        window_log.predicted_anomaly_count = sum(predictions) if predictions else 0
        window_log.predicted_anomaly_ratio = window_log.predicted_anomaly_count / len(predictions) if predictions else 0.0
        
        window_log.prompt_tokens = llm_log.prompt_tokens
        window_log.completion_tokens = llm_log.completion_tokens
        window_log.total_tokens = llm_log.total_tokens
        window_log.prompt_technique = prompt_technique  # Store prompt technique
        
        # Compute window-level metrics ONLY if not misaligned and window has anomalies
        if not is_misaligned and true_anomaly_count > 0 and len(predictions) == len(true_labels):
            try:
                # Standard metrics
                window_log.f1_score = f1_score(true_labels, predictions, zero_division=0)
                window_log.precision = precision_score(true_labels, predictions, zero_division=0)
                window_log.recall = recall_score(true_labels, predictions, zero_division=0)
                window_log.accuracy = accuracy_score(true_labels, predictions)
                
                # AUC metrics
                window_log.auc_pr = compute_auc_pr(true_labels, predictions)
                window_log.auc_roc = compute_auc_roc(true_labels, predictions)
                
                # Advanced time-series metrics
                window_log.vus_pr = compute_vus_pr(true_labels, predictions)
                window_log.vus_roc = compute_vus_roc(true_labels, predictions)
                
                range_metrics = compute_range_f_score(true_labels, predictions)
                window_log.range_precision = range_metrics['range_precision']
                window_log.range_recall = range_metrics['range_recall']
                window_log.range_f_score = range_metrics['range_f_score']
            except Exception as e:
                logger.warning(f"Window {window_index}: Could not compute metrics: {e}")
        
        building_logger.log_llm_interaction(llm_log)
        
    except Exception as e:
        logger.exception(f"Building {building_id}, window {window_index}: error in the program")
        window_log.success = False
        window_log.error_message = str(e)
        window_log.predictions = [0] * len(window)
        
    window_log.processing_time_seconds = time.time() - start_time
    problems = [f"attempt {attempt['attempt']} {attempt['problem']}" for attempt in rejected]
    logger.log(logging.INFO if window_log.success else logging.WARNING, ', '.join([
        f"Building {building_id}, window {window_index}: {'reused' if saved else window_status(window_log)}",
        f"{window_log.predicted_anomaly_count} of {len(window)} hours flagged",
        f"{window_log.processing_time_seconds:.1f} s", *problems]))
    return window_log, is_misaligned


# PARALLEL WINDOW PROCESSING (for DeepSeek API)

# Thread-local storage for per-thread model instances (needed for parallel API calls)
_thread_local = threading.local()


def process_window_parallel(args: Tuple) -> Tuple:
    """
    Process a single window for parallel execution.
    This is a wrapper for process_window that unpacks arguments from a tuple.
    
    Returns:
        Tuple of (window_index, window_log, is_misaligned)
    """
    (window, window_index, building_id, model, prompt_builder, 
     feature_categories, prompt_technique, window_size, building_logger,
     logger, explanation_needed, num_few_shot, reasoning_variant,
     prompt_profile, test_normal) = args
    
    window_log, is_misaligned = process_window(
        window=window,
        window_index=window_index,
        building_id=building_id,
        model=model,
        prompt_builder=prompt_builder,
        feature_categories=feature_categories,
        prompt_technique=prompt_technique,
        window_size=window_size,
        building_logger=building_logger,
        logger=logger,
        explanation_needed=explanation_needed,
        num_few_shot=num_few_shot,
        reasoning_variant=reasoning_variant,
        prompt_profile=prompt_profile,
        test_normal=test_normal
    )
    
    return (window_index, window_log, is_misaligned)


def process_windows_parallel(
    windows: List[pd.DataFrame],
    building_id: int,
    model,  # OllamaModel or APIModel
    prompt_builder: PromptBuilder,
    feature_categories: List[str],
    prompt_technique: str,
    window_size: int,
    building_logger,  # BuildingSpecificLogger
    logger: logging.Logger,
    explanation_needed: bool = True,
    num_few_shot: int = 0,
    reasoning_variant: str = 'universal',
    prompt_profile: str = 'standard',
    normal_windows: Optional[set] = None,
    max_parallel: int = 6,
    max_retries: int = 3,
    retry_delay: float = 2.0,
    console: Optional[Console] = None,
    answered: Optional[Callable[[int, Optional[WindowLog]], None]] = None,
    queue: Optional[parallel.WindowQueue] = None
) -> List[Tuple]:
    """
    Process multiple windows in parallel using ThreadPoolExecutor.
    
    Implements:
    - Parallel API calls (up to max_parallel concurrent)
    - Automatic retry with exponential backoff for failed windows
    - Rich progress display
    
    Args:
        windows: List of window DataFrames to process
        building_id: Building ID
        model: LLM model instance
        prompt_builder: PromptBuilder instance
        feature_categories: Feature categories to include
        prompt_technique: Prompt technique to use
        window_size: Window size in hours
        building_logger: Building-specific logger
        logger: Main logger
        explanation_needed: Whether to include explanations
        num_few_shot: Number of few-shot examples
        reasoning_variant: Reasoning variant
        prompt_profile: Versioned prompt profile
        normal_windows: Indices of windows without anomalies to test anyway
        max_parallel: Maximum parallel requests (default: 6)
        max_retries: Maximum retries for failed windows (default: 3)
        retry_delay: Base delay for retries in seconds (default: 2.0)
        console: Rich console for output
        answered: Called after each answer with the number of windows answered so far and this window
        queue: Shares its places with other buildings; without it, this building has its own
        
    Returns:
        List of (window_index, window_log, is_misaligned) tuples
    """
    if console is None:
        console = palette.Console()
    
    total_windows = len(windows)
    normal_windows = normal_windows or set()
    results = [None] * total_windows  # Pre-allocate results list
    failed_indices = []
    
    # Build arguments for each window
    window_args = []
    for idx, window in enumerate(windows):
        # Skip windows with no anomalies (smart selection)
        if window['anomaly'].sum() == 0 and idx not in normal_windows:
            # Create a skipped window log directly
            window_log = WindowLog(
                building_id=building_id,
                window_index=idx,
                timestamp_start=pd.Timestamp(window['timestamp'].iloc[0]).isoformat(),
                timestamp_end=pd.Timestamp(window['timestamp'].iloc[-1]).isoformat(),
                window_size_hours=window_size,
                total_points=len(window),
                timestamps=[pd.Timestamp(ts).isoformat() for ts in window['timestamp'].values],
                true_labels=window['anomaly'].values.tolist(),
                true_anomaly_count=0,
                true_anomaly_ratio=0.0,
                llm_model=model.model_name,
                prompt_profile=prompt_profile,
                thinking_mode=getattr(model, 'thinking', 'default'),
                explanation_needed=explanation_needed,
                was_skipped=True,
                skip_reason="no_anomalies",
                predictions=[0] * len(window),
                predicted_anomaly_count=0,
                predicted_anomaly_ratio=0.0,
                processing_time_seconds=0.0
            )
            window_log.prompt_technique = prompt_technique
            window_log.num_few_shot = num_few_shot
            window_log.feature_categories = feature_categories if feature_categories else []
            results[idx] = (idx, window_log, False)
        else:
            window_args.append((
                window, idx, building_id, model, prompt_builder,
                feature_categories, prompt_technique, window_size, building_logger,
                logger, explanation_needed, num_few_shot, reasoning_variant,
                prompt_profile, idx in normal_windows
            ))
    
    windows_to_process = len(window_args)
    windows_skipped = total_windows - windows_to_process
    
    if windows_to_process == 0:
        logger.info(f"All {total_windows} windows skipped (no anomalies)")
        return results
    
    logger.info(f"Processing {windows_to_process} windows, {max_parallel} at once; {windows_skipped} skipped")
    
    # Process windows in parallel with retry logic
    completed = 0
    retry_count = 0
    
    def process_batch(batch_args: List[Tuple], attempt: int = 0) -> List[Tuple]:
        """Process a batch of windows in parallel"""
        batch_results = []
        batch_failed = []
        
        executor = None if queue else ThreadPoolExecutor(max_workers=min(max_parallel, len(batch_args)))
        try:
            futures = queue.submit(building_id, process_window_parallel, batch_args) if queue else [
                executor.submit(process_window_parallel, args) for args in batch_args]
            future_to_idx = {future: args[1] for future, args in zip(futures, batch_args)}  # args[1] is window_index
            
            for number, future in enumerate(as_completed(future_to_idx), 1):
                window_idx = future_to_idx[future]
                if answered and not attempt:
                    answered(number, None if future.exception() else future.result()[1])
                try:
                    result = future.result()
                    window_log = result[1]
                    
                    # Check if processing was successful
                    if window_log.success or window_log.was_skipped:
                        batch_results.append(result)
                    else:
                        # Mark for retry
                        batch_failed.append(window_idx)
                        batch_results.append(result)  # Keep the result anyway
                        
                except Exception as e:
                    logger.error(f"Window {window_idx} failed with exception: {e}")
                    batch_failed.append(window_idx)
                    # Create error result
                    failed_window = windows[window_idx]
                    error_log = WindowLog(
                        building_id=building_id,
                        window_index=window_idx,
                        timestamp_start=pd.Timestamp(failed_window['timestamp'].iloc[0]).isoformat(),
                        timestamp_end=pd.Timestamp(failed_window['timestamp'].iloc[-1]).isoformat(),
                        window_size_hours=window_size,
                        total_points=len(failed_window),
                        timestamps=[pd.Timestamp(ts).isoformat() for ts in failed_window['timestamp']],
                        true_labels=failed_window['anomaly'].tolist(),
                        true_anomaly_count=int(failed_window['anomaly'].sum()),
                        true_anomaly_ratio=float(failed_window['anomaly'].mean()),
                        predictions=[0] * len(failed_window),
                        llm_model=model.model_name,
                        prompt_technique=prompt_technique,
                        prompt_profile=prompt_profile,
                        thinking_mode=getattr(model, 'thinking', 'default'),
                        normal_sample=window_idx in normal_windows,
                        success=False,
                        error_message=str(e)
                    )
                    batch_results.append((window_idx, error_log, False))
        except BaseException:  # Ctrl+C: leave the waiting windows and do not wait for the current answers
            if executor:
                executor.shutdown(wait=False, cancel_futures=True)
            raise
        if executor:
            executor.shutdown()
        
        return batch_results, batch_failed
    
    # Initial processing
    batch_results, batch_failed = process_batch(window_args)
    
    # Store results
    for result in batch_results:
        idx = result[0]
        results[idx] = result
        completed += 1
    
    # Retry failed windows with exponential backoff
    current_retry = 0
    while batch_failed and current_retry < max_retries:
        current_retry += 1
        retry_count += len(batch_failed)
        wait_time = retry_delay * (2 ** (current_retry - 1))
        
        logger.warning(f"{len(batch_failed)} windows failed. Retry {current_retry}/{max_retries} after {wait_time:.1f}s")
        time.sleep(wait_time)
        
        # Build retry args
        retry_args = [args for args in window_args if args[1] in batch_failed]
        
        # Retry
        retry_results, batch_failed = process_batch(retry_args, attempt=current_retry)
        
        # Update results
        for result in retry_results:
            idx = result[0]
            if results[idx] is None or not results[idx][1].success:
                results[idx] = result
    
    # Final status
    success_count = sum(1 for r in results if r is not None and (r[1].success or r[1].was_skipped))
    fail_count = sum(1 for r in results if r is not None and not r[1].success and not r[1].was_skipped)
    
    logger.info(f"Completed: {success_count} answered, {windows_skipped} skipped, {fail_count} failed, {retry_count} retries")
    
    return results


# BUILDING PROCESSING

def process_building(building_id: int, building_data: pd.DataFrame,
                    model: OllamaModel, prompt_builder: PromptBuilder,
                    window_size: int, feature_categories: List[str],
                    prompt_technique: str,
                    base_experiment_dir: Path,
                    logger: logging.Logger,
                    max_windows: Optional[int] = None,
                    stride: Optional[int] = None,
                    explanation_needed: bool = True,
                    num_few_shot: int = 0,
                    reasoning_variant: str = 'universal',
                    prompt_profile: str = 'standard',
                    window_progress_callback: Optional[callable] = None,
                    api_sleep: float = 0.0,
                    time_range: str = 'all',
                    parallel_windows: int = 1,
                    normal_windows: str = 'off',
                    console: Optional[Console] = None,
                    saved_answers: Optional[Dict[int, Dict[str, Any]]] = None,
                    answered: Optional[Callable[[int, Optional[WindowLog]], None]] = None,
                    queue: Optional[parallel.WindowQueue] = None) -> BuildingLog:
    """Process entire building with building-specific logging - NO LIMITS
    
    Args:
        building_id: Building identifier
        building_data: DataFrame with building data
        model: OllamaModel instance
        prompt_builder: PromptBuilder instance
        window_size: Window size in hours
        feature_categories: List of feature categories
        prompt_technique: Prompt technique to use
        base_experiment_dir: Base experiment directory
        logger: Main logger
        max_windows: Maximum windows to process (None = all)
        stride: Stride between windows (None = window_size)
        explanation_needed: If True, use explanation prompt and extract explanations
        num_few_shot: Number of few-shot examples to include (0=zero-shot)
        reasoning_variant: Reasoning variant for reasoning models
        window_progress_callback: Optional callback(idx, total, status) for window progress
        api_sleep: Sleep time (seconds) between API requests to avoid rate limiting
        time_range: Time range filter ('all', 'daytime', 'nighttime')
        parallel_windows: Number of parallel API calls (default: 1 = sequential)
        console: Rich console for output
        saved_answers: Good answers to reuse, by window index (sequential mode only)
        answered: Called after each answer with the number of windows answered so far and this window (parallel mode only)
        queue: Places shared with the buildings before and after this one (parallel mode only)
    """
    if console is None:
        console = palette.Console()
    
    # Create building-specific logger
    building_logger = BuildingSpecificLogger(
        building_id=building_id,
        base_experiment_dir=base_experiment_dir,
        model_name=model.model_name,
        window_size=window_size,
        logger=logger
    )
    
    windows = get_building_windows(building_data, window_size, stride=stride, time_range=time_range)
    actual_stride = stride if stride else window_size
    
    if max_windows and max_windows < len(windows):
        windows = windows[:max_windows]
    
    total_windows = len(windows)
    normal_sample = select_normal_windows(windows, normal_windows, building_id)
    building_logger.readings = {index: window['meter_reading'].tolist() for index, window in enumerate(windows)}
    
    # Save building config
    building_config = {
        'building_id': building_id,
        'model_name': model.model_name,
        'window_size': window_size,
        'stride': actual_stride,
        'total_windows': total_windows,
        'features': feature_categories,
        'prompt_technique': prompt_technique,
        'prompt_profile': prompt_profile,
        'thinking_mode': getattr(model, 'thinking', 'default'),
        'explanation_needed': explanation_needed,  # Track explanation mode
        'smart_selection': True,  # ALWAYS ON
        'normal_windows': normal_windows,
        'normal_windows_selected': sorted(normal_sample),
        'no_limits': True,  # NO TRUNCATION, NO PRECISION LIMITS
        'time_range': time_range,  # NEW: Time range filter
        'total_records': len(building_data),
        'anomaly_count': int(building_data['anomaly'].sum()),
        'anomaly_ratio': building_data['anomaly'].mean(),
        'date_range_start': str(building_data['timestamp'].min()),
        'date_range_end': str(building_data['timestamp'].max())
    }
    building_logger.save_config(building_config)
    
    feature_mode_str = ','.join(feature_categories) if feature_categories else 'none'
    building_log = BuildingLog(
        building_id=building_id,
        model_name=model.model_name,
        feature_mode=feature_mode_str,
        window_size_hours=window_size,
        total_windows=total_windows,
        windows_processed=0,
        windows_skipped=0,
        skip_reason_counts={},
        # Experiment configuration (NEW v2.2)
        prompt_technique=prompt_technique,
        prompt_profile=prompt_profile,
        thinking_mode=getattr(model, 'thinking', 'default'),
        num_few_shot=num_few_shot,
        reasoning_variant=reasoning_variant,
        feature_categories=feature_categories if feature_categories else []
    )
    
    all_true_labels = []
    all_predictions = []
    
    # PARALLEL vs SEQUENTIAL PROCESSING
    if parallel_windows > 1:
        # PARALLEL PROCESSING MODE (for DeepSeek API)
        parallel_results = process_windows_parallel(
            windows=windows,
            building_id=building_id,
            model=model,
            prompt_builder=prompt_builder,
            feature_categories=feature_categories,
            prompt_technique=prompt_technique,
            window_size=window_size,
            building_logger=building_logger,
            logger=logger,
            explanation_needed=explanation_needed,
            num_few_shot=num_few_shot,
            reasoning_variant=reasoning_variant,
            prompt_profile=prompt_profile,
            normal_windows=normal_sample,
            max_parallel=parallel_windows,
            # Every window already has its own retries; a local model gets no more than with one window at a time
            max_retries=0 if isinstance(model, OllamaModel) else 3,
            retry_delay=2.0,
            console=console,
            answered=answered,
            queue=queue
        )
        if queue:
            queue.check()  # Windows without an answer because the run ends must not count as failed
        
        # Process results from parallel execution
        for result in parallel_results:
            if result is None:
                continue
            
            window_idx, window_log, is_misaligned = result
            
            building_logger.log_window(window_log)
            
            # Track misaligned windows
            if is_misaligned:
                building_log.windows_misaligned += 1
            
            if window_log.was_skipped:
                building_log.windows_skipped += 1
                reason = window_log.skip_reason or "unknown"
                building_log.skip_reason_counts[reason] = building_log.skip_reason_counts.get(reason, 0) + 1
            else:
                building_log.windows_processed += 1
            
            # Sampled normal windows are scored separately, so the main metrics do not depend on the sample
            all_true_labels.extend(window_log.true_labels or [])
            if window_log.normal_sample:
                all_predictions.extend([0] * len(window_log.true_labels or []))
            else:
                all_predictions.extend(window_log.predictions or [0] * (window_log.total_points or 0))
            
            building_log.total_prompt_tokens += window_log.prompt_tokens or 0
            building_log.total_completion_tokens += window_log.completion_tokens or 0
            building_log.total_tokens += window_log.total_tokens or 0
            building_log.total_processing_time += window_log.processing_time_seconds or 0
            
            if not window_log.success and not window_log.was_skipped:
                building_log.total_errors += 1
            building_log.total_retries += window_log.retry_count or 0
    else:
        # SEQUENTIAL PROCESSING MODE (original behavior)
        for idx, window in enumerate(windows):
            # Update window progress callback if provided
            if window_progress_callback:
                status = f"Window {idx+1}/{total_windows}"
                window_progress_callback(idx, total_windows, status)
            
            window_log, is_misaligned = process_window(
                window=window,
                window_index=idx,
                building_id=building_id,
                model=model,
                prompt_builder=prompt_builder,
                feature_categories=feature_categories,
                prompt_technique=prompt_technique,
                window_size=window_size,
                building_logger=building_logger,
                logger=logger,
                explanation_needed=explanation_needed,
                num_few_shot=num_few_shot,
                reasoning_variant=reasoning_variant,
                prompt_profile=prompt_profile,
                test_normal=idx in normal_sample,
                saved=(saved_answers or {}).get(idx)
            )
            
            # Sleep between API requests to avoid rate limiting (only if not skipped)
            if api_sleep > 0 and not window_log.was_skipped:
                time.sleep(api_sleep)
            
            building_logger.log_window(window_log)
            
            # Track misaligned windows
            if is_misaligned:
                building_log.windows_misaligned += 1
            
            if window_log.was_skipped:
                building_log.windows_skipped += 1
                reason = window_log.skip_reason
                building_log.skip_reason_counts[reason] = building_log.skip_reason_counts.get(reason, 0) + 1
                # Update with skip status
                if window_progress_callback:
                    window_progress_callback(idx + 1, total_windows, f"Skipped: {reason[:20]}")
            else:
                building_log.windows_processed += 1
                # Update with success status
                if window_progress_callback:
                    f1_so_far = "N/A"
                    if len(all_true_labels) > 10 and len(set(all_true_labels)) > 1:
                        try:
                            f1_so_far = f"{f1_score(all_true_labels, all_predictions, zero_division=0):.3f}"
                        except:
                            pass
                    window_progress_callback(idx + 1, total_windows, f"F1={f1_so_far}", window_log)
            
            # Sampled normal windows are scored separately, so the main metrics do not depend on the sample
            all_true_labels.extend(window_log.true_labels)
            if window_log.normal_sample:
                all_predictions.extend([0] * window_log.total_points)
            else:
                all_predictions.extend(window_log.predictions or [0] * window_log.total_points)
            
            building_log.total_prompt_tokens += window_log.prompt_tokens
            building_log.total_completion_tokens += window_log.completion_tokens
            building_log.total_tokens += window_log.total_tokens
            building_log.total_processing_time += window_log.processing_time_seconds
            
            if not window_log.success:
                building_log.total_errors += 1
            building_log.total_retries += window_log.retry_count
    
    # Calculate building-level metrics - FULL PRECISION (no .4f formatting in data)
    if len(all_true_labels) > 0 and len(set(all_true_labels)) > 1:
        # Standard metrics
        building_log.overall_f1 = f1_score(all_true_labels, all_predictions, zero_division=0)
        building_log.overall_precision = precision_score(all_true_labels, all_predictions, zero_division=0)
        building_log.overall_recall = recall_score(all_true_labels, all_predictions, zero_division=0)
        building_log.overall_accuracy = accuracy_score(all_true_labels, all_predictions)
        
        # AUC metrics
        try:
            building_log.overall_auc_roc = compute_auc_roc(all_true_labels, all_predictions)
            building_log.overall_auc_pr = compute_auc_pr(all_true_labels, all_predictions)
        except Exception:
            building_log.overall_auc_roc = 0.5
            building_log.overall_auc_pr = 0.0
        
        # Advanced time-series metrics
        try:
            building_log.overall_vus_pr = compute_vus_pr(all_true_labels, all_predictions)
            building_log.overall_vus_roc = compute_vus_roc(all_true_labels, all_predictions)
            
            range_metrics = compute_range_f_score(all_true_labels, all_predictions)
            building_log.overall_range_precision = range_metrics['range_precision']
            building_log.overall_range_recall = range_metrics['range_recall']
            building_log.overall_range_f_score = range_metrics['range_f_score']
        except Exception as e:
            logger.warning(f"Building {building_id}: Could not compute advanced metrics: {e}")
            building_log.overall_vus_pr = 0.0
            building_log.overall_vus_roc = 0.5
            building_log.overall_range_precision = 0.0
            building_log.overall_range_recall = 0.0
            building_log.overall_range_f_score = 0.0
        
        for name, value in compute_extra_scores(all_true_labels, all_predictions).items():
            setattr(building_log, f'overall_{name}', value)

        # Compute windowed F1 averages
        window_results = [
            {
                'f1_score': wl.f1_score,
                'was_skipped': wl.was_skipped,
                'true_anomaly_count': wl.true_anomaly_count
            }
            for wl in building_logger.window_logs
        ]
        windowed_stats = compute_avg_windowed_f1(window_results)
        building_log.avg_windowed_f1 = windowed_stats['avg_windowed_f1']
        building_log.avg_windowed_f1_weighted = windowed_stats['avg_windowed_f1_weighted']
        
        # NEW v2.1: Compute LLM-only metrics from processed windows only
        llm_true_labels = []
        llm_predictions = []
        processed_window_f1s = []
        processed_window_precisions = []
        processed_window_recalls = []
        processed_window_accuracies = []
        
        for wl in building_logger.window_logs:
            if not wl.was_skipped and not wl.normal_sample and wl.predictions:
                # Accumulate labels only from LLM-processed windows
                llm_true_labels.extend(wl.true_labels)
                llm_predictions.extend(wl.predictions)
                # Collect per-window metrics for averaging
                if wl.f1_score > 0 or wl.true_anomaly_count > 0:
                    processed_window_f1s.append(wl.f1_score)
                    processed_window_precisions.append(wl.precision)
                    processed_window_recalls.append(wl.recall)
                    processed_window_accuracies.append(wl.accuracy)
        
        # Calculate LLM-only metrics (FAIR COMPARISON - excludes skipped no-anomaly windows)
        if llm_true_labels and len(set(llm_true_labels)) > 1:
            building_log.llm_processed_f1 = f1_score(llm_true_labels, llm_predictions, zero_division=0)
            building_log.llm_processed_precision = precision_score(llm_true_labels, llm_predictions, zero_division=0)
            building_log.llm_processed_recall = recall_score(llm_true_labels, llm_predictions, zero_division=0)
            building_log.llm_processed_accuracy = accuracy_score(llm_true_labels, llm_predictions)
            
            # LLM-processed AUC metrics
            try:
                building_log.llm_processed_auc_roc = compute_auc_roc(llm_true_labels, llm_predictions)
                building_log.llm_processed_auc_pr = compute_auc_pr(llm_true_labels, llm_predictions)
            except Exception:
                building_log.llm_processed_auc_roc = 0.5
                building_log.llm_processed_auc_pr = 0.0
            
            # LLM-processed VUS and Range metrics (FAIR COMPARISON)
            try:
                building_log.llm_processed_vus_pr = compute_vus_pr(llm_true_labels, llm_predictions)
                building_log.llm_processed_vus_roc = compute_vus_roc(llm_true_labels, llm_predictions)
                
                llm_range_metrics = compute_range_f_score(llm_true_labels, llm_predictions)
                building_log.llm_processed_range_precision = llm_range_metrics['range_precision']
                building_log.llm_processed_range_recall = llm_range_metrics['range_recall']
                building_log.llm_processed_range_f_score = llm_range_metrics['range_f_score']
            except Exception as e:
                logger.warning(f"Building {building_id}: Could not compute LLM-processed advanced metrics: {e}")
                building_log.llm_processed_vus_pr = 0.0
                building_log.llm_processed_vus_roc = 0.5
                building_log.llm_processed_range_precision = 0.0
                building_log.llm_processed_range_recall = 0.0
                building_log.llm_processed_range_f_score = 0.0
            for name, value in compute_extra_scores(llm_true_labels, llm_predictions).items():
                setattr(building_log, f'llm_processed_{name}', value)
        
        # Calculate per-window average metrics (processed only)
        if processed_window_f1s:
            building_log.avg_window_f1_processed = np.mean(processed_window_f1s)
            building_log.avg_window_precision = np.mean(processed_window_precisions)
            building_log.avg_window_recall = np.mean(processed_window_recalls)
            building_log.avg_window_accuracy = np.mean(processed_window_accuracies)
        
        # Calculate weighted average F1 across ALL windows (including skipped)
        all_window_f1s = [1.0 if wl.was_skipped or wl.normal_sample else wl.f1_score for wl in building_logger.window_logs]
        # For skipped windows, F1=1.0 (perfect match since true=pred=all zeros)
        building_log.avg_window_f1_all = np.mean(all_window_f1s) if all_window_f1s else 0.0
        
        # Track total LLM calls
        building_log.total_llm_calls = building_log.windows_processed
        
        # Confusion matrix
        cm = confusion_matrix(all_true_labels, all_predictions)
        if cm.shape == (2, 2):
            building_log.true_negatives = int(cm[0, 0])
            building_log.false_positives = int(cm[0, 1])
            building_log.false_negatives = int(cm[1, 0])
            building_log.true_positives = int(cm[1, 1])
    
    add_false_alarm_metrics(building_log, building_logger.window_logs)

    building_log.avg_time_per_window = (
        building_log.total_processing_time / building_log.windows_processed 
        if building_log.windows_processed > 0 else 0
    )
    building_log.completed_at = datetime.now().isoformat()
    
    # The summary marks the building as complete, so write it last
    building_logger.export_predictions_csv()
    building_logger.export_windows_csv()
    building_logger.export_failures()
    with queue.saving() if queue else nullcontext():
        building_logger.log_building_summary(building_log)
    
    return building_log


# CSV EXPORT FUNCTIONS - FULL PRECISION, NO LIMITS

def export_building_metrics_csv(building_results: List[BuildingLog], output_path: Path) -> Path:
    """Export building-wise metrics to CSV with 4 decimal precision for evaluation metrics
    
    NEW v2.1: Added LLM-only metrics and per-window average metrics
    NEW v2.2: Added experiment configuration columns (prompt_technique, num_few_shot, reasoning_variant, feature_categories)
    """
    csv_path = output_path / "all_buildings_metrics.csv"
    
    rows = []
    for bldg in building_results:
        rows.append({
            'building_id': bldg.building_id,
            'model_name': bldg.model_name,
            'feature_mode': bldg.feature_mode,
            'window_size_hours': bldg.window_size_hours,
            # NEW v2.2: Experiment configuration columns
            'prompt_technique': bldg.prompt_technique,
            'prompt_profile': bldg.prompt_profile,
            'thinking_mode': bldg.thinking_mode,
            'num_few_shot': bldg.num_few_shot,
            'reasoning_variant': bldg.reasoning_variant,
            'feature_categories': ','.join(bldg.feature_categories) if bldg.feature_categories else '',
            'total_windows': bldg.total_windows,
            'windows_processed': bldg.windows_processed,
            'windows_skipped': bldg.windows_skipped,
            'total_llm_calls': bldg.total_llm_calls,  # NEW v2.1
            # False alarms on sampled normal windows (blank when none were tested)
            'normal_windows_total': bldg.normal_windows_total,
            'normal_windows_tested': bldg.normal_windows_tested,
            'normal_windows_flagged': bldg.normal_windows_flagged,
            'normal_false_positives': bldg.normal_false_positives,
            'false_alarm_rate': format_metric_value(bldg.false_alarm_rate, 'false_alarm_rate'),
            'estimated_precision': format_metric_value(bldg.estimated_precision, 'estimated_precision'),
            'estimated_f1': format_metric_value(bldg.estimated_f1, 'estimated_f1'),
            # Standard metrics (all predictions including passthrough)
            'f1_score': format_metric_value(bldg.overall_f1, 'f1_score'),
            'precision': format_metric_value(bldg.overall_precision, 'precision'),
            'recall': format_metric_value(bldg.overall_recall, 'recall'),
            'accuracy': format_metric_value(bldg.overall_accuracy, 'accuracy'),
            # NEW v2.1: LLM-only metrics (from processed windows only)
            'llm_processed_f1': format_metric_value(bldg.llm_processed_f1, 'llm_processed_f1'),
            'llm_processed_precision': format_metric_value(bldg.llm_processed_precision, 'llm_processed_precision'),
            'llm_processed_recall': format_metric_value(bldg.llm_processed_recall, 'llm_processed_recall'),
            'llm_processed_accuracy': format_metric_value(bldg.llm_processed_accuracy, 'llm_processed_accuracy'),
            # AUC metrics - OVERALL (inflated due to skipped windows)
            'auc_pr': format_metric_value(bldg.overall_auc_pr, 'auc_pr'),
            'auc_roc': format_metric_value(bldg.overall_auc_roc, 'auc_roc'),
            # Advanced time-series metrics - OVERALL (inflated due to skipped windows)
            'vus_pr': format_metric_value(bldg.overall_vus_pr, 'vus_pr'),
            'vus_roc': format_metric_value(bldg.overall_vus_roc, 'vus_roc'),
            'range_precision': format_metric_value(bldg.overall_range_precision, 'range_precision'),
            'range_recall': format_metric_value(bldg.overall_range_recall, 'range_recall'),
            'range_f_score': format_metric_value(bldg.overall_range_f_score, 'range_f_score'),
            **{name: format_metric_value(getattr(bldg, f'overall_{name}'), name) for name in EXTRA_SCORES},
            # LLM-processed advanced metrics (FAIR COMPARISON - excludes skipped windows)
            'llm_processed_auc_pr': format_metric_value(bldg.llm_processed_auc_pr, 'llm_processed_auc_pr'),
            'llm_processed_auc_roc': format_metric_value(bldg.llm_processed_auc_roc, 'llm_processed_auc_roc'),
            'llm_processed_vus_pr': format_metric_value(bldg.llm_processed_vus_pr, 'llm_processed_vus_pr'),
            'llm_processed_vus_roc': format_metric_value(bldg.llm_processed_vus_roc, 'llm_processed_vus_roc'),
            'llm_processed_range_precision': format_metric_value(bldg.llm_processed_range_precision, 'llm_processed_range_precision'),
            'llm_processed_range_recall': format_metric_value(bldg.llm_processed_range_recall, 'llm_processed_range_recall'),
            'llm_processed_range_f_score': format_metric_value(bldg.llm_processed_range_f_score, 'llm_processed_range_f_score'),
            **{f'llm_processed_{name}': format_metric_value(getattr(bldg, f'llm_processed_{name}'), f'llm_processed_{name}') for name in EXTRA_SCORES},
            # Windowed F1 averages (4 decimal precision)
            'avg_windowed_f1': format_metric_value(bldg.avg_windowed_f1, 'avg_windowed_f1'),
            'avg_windowed_f1_weighted': format_metric_value(bldg.avg_windowed_f1_weighted, 'avg_windowed_f1_weighted'),
            # NEW v2.1: Per-window average metrics
            'avg_window_f1_processed': format_metric_value(bldg.avg_window_f1_processed, 'avg_window_f1_processed'),
            'avg_window_f1_all': format_metric_value(bldg.avg_window_f1_all, 'avg_window_f1_all'),
            'avg_window_precision': format_metric_value(bldg.avg_window_precision, 'avg_window_precision'),
            'avg_window_recall': format_metric_value(bldg.avg_window_recall, 'avg_window_recall'),
            'avg_window_accuracy': format_metric_value(bldg.avg_window_accuracy, 'avg_window_accuracy'),
            # Confusion matrix (full precision - counts)
            'true_positives': bldg.true_positives,
            'false_positives': bldg.false_positives,
            'true_negatives': bldg.true_negatives,
            'false_negatives': bldg.false_negatives,
            # Resource usage (full precision)
            'total_prompt_tokens': bldg.total_prompt_tokens,
            'total_completion_tokens': bldg.total_completion_tokens,
            'total_tokens': bldg.total_tokens,
            'total_processing_time': bldg.total_processing_time,
            'avg_time_per_window': bldg.avg_time_per_window,
            'total_errors': bldg.total_errors,
            'total_retries': bldg.total_retries,
            'completed_at': bldg.completed_at
        })
    
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    
    return csv_path


def statistics_of(scores: List[float]) -> Dict[str, float]:
    return {'mean': np.mean(scores), 'std': np.std(scores), 'min': np.min(scores), 'max': np.max(scores)}


def f1_over_buildings(buildings: List[BuildingLog]) -> Dict[str, Any]:
    """Return the F1 of all hours together, and how far the mean F1 may move with other buildings (95%, bootstrap)."""
    found, wrong, missed = (sum(getattr(b, name) for b in buildings) for name in ('true_positives', 'false_positives', 'false_negatives'))
    scores = np.array([b.overall_f1 for b in buildings])
    means = np.random.default_rng(42).choice(scores, (2000, len(scores))).mean(axis=1)
    return {'pooled': 2 * found / max(2 * found + wrong + missed, 1), 'mean_ci95': np.percentile(means, [2.5, 97.5]).tolist()}


def export_experiment_summary_json(building_results: List[BuildingLog], output_path: Path, 
                                   config: Dict[str, Any], start_time: datetime) -> Path:
    """Export comprehensive experiment summary with all metrics - FULL DATA"""
    json_path = output_path / "experiment_summary.json"
    
    successful = [b for b in building_results if b.overall_f1 > 0 or b.windows_processed > 0]
    
    if successful:
        # Standard metrics
        f1_scores = [b.overall_f1 for b in successful]
        precision_scores = [b.overall_precision for b in successful]
        recall_scores = [b.overall_recall for b in successful]
        accuracy_scores = [b.overall_accuracy for b in successful]
        
        # AUC metrics
        auc_pr_scores = [b.overall_auc_pr for b in successful]
        auc_roc_scores = [b.overall_auc_roc for b in successful]
        
        # Advanced metrics
        vus_pr_scores = [b.overall_vus_pr for b in successful]
        vus_roc_scores = [b.overall_vus_roc for b in successful]
        range_f_scores = [b.overall_range_f_score for b in successful]
        
        # Windowed F1 averages
        windowed_f1_scores = [b.avg_windowed_f1 for b in successful if b.avg_windowed_f1 > 0]
        windowed_f1_weighted = [b.avg_windowed_f1_weighted for b in successful if b.avg_windowed_f1_weighted > 0]
        
        summary = {
            'experiment_config': config,
            'experiment_timestamp': start_time.isoformat(),
            'completed_at': datetime.now().isoformat(),
            'total_duration_seconds': (datetime.now() - start_time).total_seconds(),
            'building_statistics': {
                'total_buildings': len(building_results),
                'successful_buildings': len(successful),
                'failed_buildings': len(building_results) - len(successful)
            },
            # Standard metrics statistics
            'f1_statistics': {
                'mean': np.mean(f1_scores),
                'std': np.std(f1_scores),
                'min': np.min(f1_scores),
                'max': np.max(f1_scores),
                'median': np.median(f1_scores),
                'q25': np.percentile(f1_scores, 25),
                'q75': np.percentile(f1_scores, 75),
                **f1_over_buildings(successful)
            },
            'precision_statistics': {
                'mean': np.mean(precision_scores),
                'std': np.std(precision_scores),
                'min': np.min(precision_scores),
                'max': np.max(precision_scores)
            },
            'recall_statistics': {
                'mean': np.mean(recall_scores),
                'std': np.std(recall_scores),
                'min': np.min(recall_scores),
                'max': np.max(recall_scores)
            },
            'accuracy_statistics': {
                'mean': np.mean(accuracy_scores),
                'std': np.std(accuracy_scores),
                'min': np.min(accuracy_scores),
                'max': np.max(accuracy_scores)
            },
            # AUC metrics statistics
            'auc_pr_statistics': {
                'mean': np.mean(auc_pr_scores),
                'std': np.std(auc_pr_scores),
                'min': np.min(auc_pr_scores),
                'max': np.max(auc_pr_scores)
            },
            'auc_roc_statistics': {
                'mean': np.mean(auc_roc_scores),
                'std': np.std(auc_roc_scores),
                'min': np.min(auc_roc_scores),
                'max': np.max(auc_roc_scores)
            },
            # Advanced time-series metrics statistics
            'vus_pr_statistics': {
                'mean': np.mean(vus_pr_scores),
                'std': np.std(vus_pr_scores),
                'min': np.min(vus_pr_scores),
                'max': np.max(vus_pr_scores)
            },
            'vus_roc_statistics': {
                'mean': np.mean(vus_roc_scores),
                'std': np.std(vus_roc_scores),
                'min': np.min(vus_roc_scores),
                'max': np.max(vus_roc_scores)
            },
            'range_f_score_statistics': {
                'mean': np.mean(range_f_scores),
                'std': np.std(range_f_scores),
                'min': np.min(range_f_scores),
                'max': np.max(range_f_scores)
            },
            **{f'{name}_statistics': statistics_of([getattr(b, f'overall_{name}') for b in successful]) for name in EXTRA_SCORES},
            # Windowed F1 statistics
            'windowed_f1_statistics': {
                'mean': np.mean(windowed_f1_scores) if windowed_f1_scores else 0.0,
                'mean_weighted': np.mean(windowed_f1_weighted) if windowed_f1_weighted else 0.0,
                'buildings_with_data': len(windowed_f1_scores)
            },
            # Resource usage
            'resource_usage': {
                'total_processing_time': sum(b.total_processing_time for b in building_results),
                'total_tokens': sum(b.total_tokens for b in building_results),
                'total_prompt_tokens': sum(b.total_prompt_tokens for b in building_results),
                'total_completion_tokens': sum(b.total_completion_tokens for b in building_results)
            },
            'top_5_buildings_by_f1': [
                {
                    'building_id': b.building_id, 
                    'f1': b.overall_f1, 
                    'precision': b.overall_precision, 
                    'recall': b.overall_recall,
                    'auc_pr': b.overall_auc_pr,
                    'range_f': b.overall_range_f_score
                }
                for b in sorted(successful, key=lambda x: x.overall_f1, reverse=True)[:5]
            ],
            'bottom_5_buildings_by_f1': [
                {
                    'building_id': b.building_id, 
                    'f1': b.overall_f1, 
                    'precision': b.overall_precision, 
                    'recall': b.overall_recall,
                    'auc_pr': b.overall_auc_pr,
                    'range_f': b.overall_range_f_score
                }
                for b in sorted(successful, key=lambda x: x.overall_f1)[:5]
            ],
            'per_building_results': [b.to_dict() for b in building_results]
        }
        
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
    
    return json_path


def export_window_summary_csv(building_results: List[BuildingLog], output_path: Path, 
                              window_logs_by_building: Dict[int, List[WindowLog]]) -> Path:
    """
    Export window-level summary CSV with new v2.1 format.
    
    NEW v2.1 CSV Structure:
    - window_id: Formatted as "window_1", "window_2", etc.
    - building_id: Building identifier
    - from_timestamp: Window start timestamp
    - to_timestamp: Window end timestamp
    - hour_range_description: "0 to 24 hours", "24 to 48 hours", etc.
    - window_f1_score: "NA" if LLM not called, numeric if processed
    - llm_called: Boolean (True/False)
    - skip_reason: Reason for skipping if applicable
    - window_precision, window_recall, window_accuracy: Metrics or "NA"
    
    Returns:
        Path to the generated CSV file
    """
    csv_path = output_path / "window_summary.csv"
    
    rows = []
    for building_id, window_logs in window_logs_by_building.items():
        for wl in window_logs:
            rows.append({
                'window_id': wl.window_id_formatted if hasattr(wl, 'window_id_formatted') else f"window_{wl.window_index + 1}",
                'building_id': building_id,
                'from_timestamp': wl.timestamp_start,
                'to_timestamp': wl.timestamp_end,
                'hour_range_description': wl.hour_range_description if hasattr(wl, 'hour_range_description') else f"{wl.window_index * wl.window_size_hours} to {(wl.window_index + 1) * wl.window_size_hours} hours",
                'window_f1_score': wl.f1_score_display if hasattr(wl, 'f1_score_display') else ("NA" if wl.was_skipped else f"{wl.f1_score:.4f}"),
                'window_precision': wl.precision_display if hasattr(wl, 'precision_display') else ("NA" if wl.was_skipped else f"{wl.precision:.4f}"),
                'window_recall': wl.recall_display if hasattr(wl, 'recall_display') else ("NA" if wl.was_skipped else f"{wl.recall:.4f}"),
                'window_accuracy': wl.accuracy_display if hasattr(wl, 'accuracy_display') else ("NA" if wl.was_skipped else f"{wl.accuracy:.4f}"),
                'llm_called': not wl.was_skipped,
                'skip_reason': wl.skip_reason,
                'true_anomaly_count': wl.true_anomaly_count,
                'predicted_anomaly_count': wl.predicted_anomaly_count,
                'window_size_hours': wl.window_size_hours,
                'processing_time_seconds': wl.processing_time_seconds,
                'prompt_tokens': wl.prompt_tokens,
                'completion_tokens': wl.completion_tokens,
                'total_tokens': wl.total_tokens,
                # NEW v2.2: Experiment configuration columns
                'prompt_technique': wl.prompt_technique,
                'prompt_profile': wl.prompt_profile,
                'thinking_mode': wl.thinking_mode,
                'num_few_shot': wl.num_few_shot,
                'feature_categories': ','.join(wl.feature_categories) if wl.feature_categories else '',
                'llm_model': wl.llm_model
            })
    
    if rows:
        fieldnames = [
            'window_id', 'building_id', 'from_timestamp', 'to_timestamp',
            'hour_range_description', 'window_f1_score', 'window_precision',
            'window_recall', 'window_accuracy', 'llm_called', 'skip_reason',
            'true_anomaly_count', 'predicted_anomaly_count', 'window_size_hours',
            'processing_time_seconds', 'prompt_tokens', 'completion_tokens', 'total_tokens',
            'prompt_technique', 'prompt_profile', 'thinking_mode', 'num_few_shot', 'feature_categories', 'llm_model'
        ]
        
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    
    return csv_path


def generate_robustness_recommendations_json(building_results: List[BuildingLog], output_path: Path) -> Path:
    """
    Generate JSON file with system robustness improvement recommendations.
    
    NEW v2.1: Analyzes experiment results and provides actionable recommendations
    for improving system robustness based on observed patterns.
    
    Returns:
        Path to the generated JSON file
    """
    json_path = output_path / "robustness_recommendations.json"
    
    # Analyze results for patterns
    total_buildings = len(building_results)
    successful = [b for b in building_results if b.overall_f1 > 0 or b.windows_processed > 0]
    failed = [b for b in building_results if b.total_errors > 0]
    
    # Calculate various statistics
    avg_f1 = np.mean([b.overall_f1 for b in successful]) if successful else 0
    avg_llm_f1 = np.mean([b.llm_processed_f1 for b in successful if b.llm_processed_f1 > 0]) if successful else 0
    total_errors = sum(b.total_errors for b in building_results)
    total_retries = sum(b.total_retries for b in building_results)
    total_skipped = sum(b.windows_skipped for b in building_results)
    total_processed = sum(b.windows_processed for b in building_results)
    
    recommendations = {
        'generated_at': datetime.now().isoformat(),
        'experiment_summary': {
            'total_buildings': total_buildings,
            'successful_buildings': len(successful),
            'buildings_with_errors': len(failed),
            'overall_success_rate': len(successful) / total_buildings if total_buildings > 0 else 0,
            'total_windows_processed': total_processed,
            'total_windows_skipped': total_skipped,
            'llm_call_rate': total_processed / (total_processed + total_skipped) if (total_processed + total_skipped) > 0 else 0
        },
        'performance_analysis': {
            'avg_overall_f1': avg_f1,
            'avg_llm_only_f1': avg_llm_f1,
            'f1_improvement_from_llm_only': avg_llm_f1 - avg_f1 if avg_llm_f1 > 0 else 0,
            'error_rate': total_errors / total_processed if total_processed > 0 else 0,
            'retry_rate': total_retries / total_processed if total_processed > 0 else 0
        },
        'recommendations': [],
        'suggested_log_entries': [],
        'metric_tracking_suggestions': []
    }
    
    # Generate recommendations based on analysis
    if avg_f1 < 0.5:
        recommendations['recommendations'].append({
            'priority': 'HIGH',
            'category': 'Model Performance',
            'issue': f'Low average F1 score ({avg_f1:.4f})',
            'suggestion': 'Consider using larger models or different prompt techniques. Try chain_of_thought or explanation modes.',
            'affected_metric': 'f1_score'
        })
    
    if total_errors / total_processed > 0.05 if total_processed > 0 else False:
        recommendations['recommendations'].append({
            'priority': 'HIGH',
            'category': 'Error Handling',
            'issue': f'High error rate ({total_errors / total_processed:.2%})',
            'suggestion': 'Increase retry limits, add more robust parsing fallbacks, or reduce prompt complexity.',
            'affected_metric': 'total_errors'
        })
    
    if avg_llm_f1 > avg_f1 + 0.1:
        recommendations['recommendations'].append({
            'priority': 'MEDIUM',
            'category': 'Metric Interpretation',
            'issue': f'LLM-only F1 ({avg_llm_f1:.4f}) significantly higher than overall F1 ({avg_f1:.4f})',
            'suggestion': 'Report LLM-only metrics separately for fair comparison. Consider the impact of passthrough windows on overall metrics.',
            'affected_metric': 'llm_processed_f1'
        })
    
    if total_skipped / (total_processed + total_skipped) > 0.8 if (total_processed + total_skipped) > 0 else False:
        recommendations['recommendations'].append({
            'priority': 'LOW',
            'category': 'Resource Efficiency',
            'issue': f'High skip rate ({total_skipped / (total_processed + total_skipped):.2%})',
            'suggestion': 'Smart selection is working well. Consider reducing LLM complexity for skipped windows or pre-filtering data.',
            'affected_metric': 'windows_skipped'
        })
    
    # Suggested log entries for LLM call results
    recommendations['suggested_log_entries'] = [
        {
            'log_type': 'LLM_CALL_START',
            'fields': ['building_id', 'window_index', 'timestamp', 'model_name', 'prompt_technique'],
            'description': 'Log entry when LLM call is initiated'
        },
        {
            'log_type': 'LLM_CALL_SUCCESS',
            'fields': ['building_id', 'window_index', 'inference_time', 'tokens_used', 'prediction_count'],
            'description': 'Log entry when LLM call completes successfully'
        },
        {
            'log_type': 'LLM_CALL_FAILURE',
            'fields': ['building_id', 'window_index', 'error_type', 'error_message', 'retry_count'],
            'description': 'Log entry when LLM call fails'
        },
        {
            'log_type': 'WINDOW_SKIPPED',
            'fields': ['building_id', 'window_index', 'skip_reason', 'true_anomaly_count'],
            'description': 'Log entry when window is skipped (no LLM call)'
        }
    ]
    
    # Metric tracking suggestions
    recommendations['metric_tracking_suggestions'] = [
        {
            'metric': 'llm_processed_f1',
            'csv_column': 'llm_processed_f1',
            'description': 'F1 score calculated only from LLM-processed windows',
            'interpretation': 'Shows true LLM performance excluding passthrough windows'
        },
        {
            'metric': 'window_f1_score_display',
            'csv_column': 'window_f1_score',
            'description': 'Window F1 with "NA" for skipped windows',
            'interpretation': 'Use for window-level analysis; filter out "NA" for averaging'
        },
        {
            'metric': 'avg_window_f1_processed',
            'csv_column': 'avg_window_f1_processed',
            'description': 'Mean F1 across LLM-processed windows only',
            'interpretation': 'Per-window average excluding skipped windows'
        },
        {
            'metric': 'avg_window_f1_all',
            'csv_column': 'avg_window_f1_all',
            'description': 'Weighted mean F1 across all windows',
            'interpretation': 'Includes passthrough windows (F1=1.0 for perfect match)'
        }
    ]
    
    with open(json_path, 'w') as f:
        json.dump(recommendations, f, indent=2, default=str)
    
    return json_path


# MAIN FUNCTION

# RESUME SUPPORT

# Settings that change results; an experiment is resumed only when all of them match.
RESUME_KEYS = (
    'provider', 'model', 'window_size', 'stride', 'features', 'prompt_technique',
    'prompt_profile', 'thinking_mode', 'explanation_needed', 'num_few_shot',
    'reasoning_variant', 'include_explanation', 'max_windows', 'data_path', 'time_range',
    'normal_windows', 'metrics_version', 'seed',
)


def find_resumable_experiment(output_dir: Path, config: Dict[str, Any]) -> Optional[Path]:
    """Return the newest experiment folder whose settings match ``config``."""
    matches = []
    for config_path in output_dir.glob('*/experiment_config.json'):
        try:
            # Experiments saved before these options existed used no seed and did not test normal windows
            saved = {'normal_windows': 'off', 'seed': None, **json.loads(config_path.read_text())}
        except (OSError, json.JSONDecodeError):
            continue
        saved_filter = saved.get('temporal_filter', {})
        same_filter = all(
            saved_filter.get(key) == config['temporal_filter'][key]
            for key in ('last_months', 'last_percent')
        )
        if saved.get('metrics_version') in recalculate.UPDATABLE:  # Its scores are updated before the run goes on
            saved['metrics_version'] = METRICS_VERSION
        if same_filter and all(key in saved and saved[key] == config[key] for key in RESUME_KEYS):
            matches.append((saved.get('timestamp', ''), config_path.parent))
    return max(matches)[1] if matches else None


def load_completed_buildings(experiment_dir: Path) -> Dict[int, BuildingLog]:
    """Load every building in the folder that finished and saved its summary."""
    completed = {}
    for summary_path in experiment_dir.glob('building_*/building_summary.json'):
        saved = json.loads(summary_path.read_text())
        saved['building_id'] = int(saved['building_id'])
        completed[saved['building_id']] = BuildingLog(**saved)
    return completed


def set_aside_unfinished_building(experiment_dir: Path, building_id: int) -> None:
    """Keep partial output from an interrupted building outside the result folders."""
    building_dir = experiment_dir / f"building_{building_id}"
    if building_dir.exists():
        interrupted_dir = experiment_dir / 'interrupted'
        interrupted_dir.mkdir(exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        building_dir.rename(interrupted_dir / f"building_{building_id}_{stamp}")


def load_saved_answers(building_dir: Path) -> Tuple[Dict[int, Dict[str, Any]], List[int]]:
    """Return the good answers of a finished building by window index, and the windows that failed."""
    def read(name: str) -> List[Dict[str, Any]]:
        path = building_dir / name
        return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []

    answers = {answer['window_index']: answer for answer in read('llm_interactions.jsonl')}
    good, failed = {}, []
    for window in read('window_predictions.jsonl'):
        index = window['window_index']
        if window['was_skipped']:
            continue
        if window['success'] and index in answers:
            good[index] = {**answers[index], 'retry_count': window['retry_count'],
                           'processing_time_seconds': window['processing_time_seconds']}
        else:
            failed.append(index)
    return good, failed


def resolve_thinking_mode(model_name: str, requested: str) -> str:
    """Return the requested mode, or the only mode the model has when it lacks that one."""
    if requested == "default":
        return requested
    supported = get_thinking_modes(model_name)
    if requested in supported:
        return requested
    palette.Console().print(f"[yellow]{model_name} has no thinking {requested} mode; "
                    f"running with thinking {supported[0]}.[/yellow]")
    return supported[0]


def run_thinking_modes(model_name: str, cli_args: List[str]) -> int:
    """Run each supported thinking mode as its own experiment and return an exit code."""
    console = palette.Console()
    if not ensure_ollama_ready(model_name):
        return 1
    modes = get_thinking_modes(model_name)
    if len(modes) == 1:
        console.print(f"{model_name} supports only thinking {modes[0]}, so it runs once.")

    failed = {}
    for number, mode in enumerate(modes, 1):
        console.print()
        console.rule(f"[bold]Run {number} of {len(modes)}: thinking {mode}[/bold]", align="left", style="dim")
        # The last --thinking value wins, so this overrides "both" for the child run.
        command = [sys.executable, str(Path(__file__).resolve()), *cli_args, '--thinking', mode]
        if code := cpu_guard.run_watched(command):
            failed[mode] = code
    if failed:
        console.print(f"[red]Failed thinking modes: {', '.join(failed)}[/red]")
    if failed and set(failed.values()) == {parallel.NOT_ON_GPU}:
        return parallel.NOT_ON_GPU
    return 1 if failed else 0


run_server: Optional[parallel.RunServer] = None  # Of this run only, for several windows at the same time


def context_without_thinking(args: argparse.Namespace, model: OllamaModel, window_size: int, supported: int) -> int:
    if args.prompt_profile in METER_PROFILES:
        return min(supported, parallel.answer_context(window_size, model.calculate_dynamic_max_tokens(window_size)))
    return min(supported, SMALLEST_CONTEXT)  # Prompts with features can be long


def fit_parallel(args: argparse.Namespace, model: OllamaModel, window_size: int, console: Console) -> Optional[parallel.Fit]:
    """Start a server that answers several windows at once, if wanted and possible, and let ``model`` use it."""
    if args.parallel_windows == 1:
        return None
    most = parallel.MOST if args.parallel_windows == 'auto' else args.parallel_windows
    with working("Finding how many windows fit on the GPU at the same time", console):
        supported = model_context(args.model, model.base_url)
        if args.thinking != 'off':
            fitted = parallel.fit_thinking(args.model, min(supported, parallel.THINKING_CONTEXT), most)
        else:
            context = context_without_thinking(args, model, window_size, supported)
            fitted = parallel.fit(args.model, context, most)
    if not fitted:
        console.print("[yellow]Several answers at a time do not fit on the GPU, so one is tried.[/yellow]")
        return None
    use_run_server(fitted, model, more_room_later=fitted.context < supported)
    console.print(f"[green]✓[/green] {fitted.answers} windows at the same time, each with a context of {fitted.context:,} tokens")
    return fitted


def use_run_server(fitted: parallel.Fit, model: OllamaModel, more_room_later: bool) -> None:
    global run_server
    run_server = fitted.server
    os.environ['OLLAMA_HOST'] = fitted.server.environment['OLLAMA_HOST']
    model.use_server(get_ollama_base_url(), fitted.context, more_room_later, fitted.server)


def answer_alone(args: argparse.Namespace, model: OllamaModel, window_size: int, console: Console) -> parallel.Fit:
    """Let one answer at a time use a server of this run, or end the run when the model is too large for the GPU.

    The normal server would move a part of the model to the CPU. It can also get stuck with thinking models,
    and only a server of this run may be restarted.
    """
    with working("Starting an Ollama server for this run", console):
        if model.thinking != 'off':
            context = model.context_length
        else:
            context = context_without_thinking(args, model, window_size, model_context(args.model, model.base_url))
        thinks = args.thinking != 'off'
        fitted = parallel.fit_alone(args.model, context, SMALLEST_CONTEXT, choose_on_gpu=thinks)
        if not fitted and thinks:  # A future model may not support it, which must not look like a lack of memory
            fitted = parallel.fit_alone(args.model, context, SMALLEST_CONTEXT)
    if not fitted:
        console.print(f"[red]✗ {args.model} does not fit completely on the GPU, so it is skipped.[/red] "
                      "Models never run on the CPU. If another program uses the GPU, free it and start again.")
        sys.exit(parallel.NOT_ON_GPU)
    use_run_server(fitted, model, more_room_later=False)
    return fitted


def redo_with_more_room() -> int:
    """Ask the windows again whose thinking did not fit, one at a time with the largest context that fits."""
    console = palette.Console()
    console.print("\nSome answers needed more room for thinking. Asking these windows again, one at a time.")
    options = [option for option in sys.argv[1:] if option != '--clean']  # The results so far are needed
    command = [sys.executable, str(Path(__file__).resolve()), *options, '--parallel-windows', '1', '--redo-failed']
    return cpu_guard.run_watched(command)


def main():
    """Main execution - process all buildings. Returns whether answers need more room for thinking."""
    cpu_guard.mark_started()
    parser = argparse.ArgumentParser(
        description='Run LLM Anomaly Detection on ALL Buildings - NO LIMITS',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--model', type=str, default='llama3:8b',
                       help='LLM model name (default: llama3:8b)')
    
    # Provider selection (multi-provider support)
    parser.add_argument('--provider', type=str, default='ollama',
                       choices=SUPPORTED_PROVIDERS,
                       help='Model provider: ollama (local), openrouter (free API), gemini (Google). '
                            'Default: ollama')
    parser.add_argument('--api-key', type=str, default=None,
                       help='API key for openrouter/gemini. Can also use env vars: '
                            'OPENROUTER_API_KEY, GEMINI_API_KEY')
    
    # List available models
    parser.add_argument('--list-models', action='store_true',
                       help='List all available models by provider')
    
    parser.add_argument('--window-size', type=str, default='24',
                       help='Window size: 24, 48, 72, 168 or 1day, 2day, 3day, 1week')
    parser.add_argument('--stride', type=int, default=None,
                       help='Stride in hours (default: same as window_size)')
    parser.add_argument('--max-windows', type=int, default=None,
                       help='Max windows per building (default: all - NO LIMIT)')
    parser.add_argument('--max-buildings', type=int, default=None,
                       help='Max buildings to process (default: all - NO LIMIT)')
    parser.add_argument('--buildings', type=str, default=None,
                       help='Specific building IDs to process (comma-separated, e.g., "1189,1110,1319"). '
                            'Overrides --max-buildings if specified.')
    
    available_features = FeatureRegistry.get_category_names()
    parser.add_argument('--features', type=str, default='none',
                       help=f'Features: comma-separated, "all", or "none". Available: {available_features}')
    
    available_techniques = PromptRegistry.get_technique_names()
    parser.add_argument('--prompt-technique', type=str, default='base',
                       choices=available_techniques,
                       help=f'Prompt technique (default: base)')
    
    parser.add_argument('--prompt-profile', choices=['standard', *METER_PROFILES],
                       default='standard',
                       help='Versioned prompt profile. The meter_indices profiles use meter readings only and ask for the anomalous hours.')

    parser.add_argument('--thinking', choices=['default', 'on', 'off', 'both'], default='default',
                       help='Ollama thinking mode. both runs off then on as separate experiments, or only '
                            'the mode the model supports. default leaves the choice to Ollama.')

    parser.add_argument('--explanation-needed', action='store_true',
                       help='Enable explanation mode - LLM will provide reasons for detected anomalies')
    
    # NEW v3.0: Enhanced prompt engineering arguments
    parser.add_argument('--num-few-shot', type=int, default=0,
                       help='Number of few-shot examples to include (0=zero-shot, 1-5 recommended)')
    parser.add_argument('--reasoning-variant', type=str, default='universal',
                       choices=['universal', 'compact', 'structured'],
                       help='Reasoning prompt variant for reasoning models (default: universal)')
    parser.add_argument('--include-explanation', action='store_true',
                       help='Request explanations in output (for logging reasoning)')
    
    # Temporal filtering arguments (NEW v2.1)
    parser.add_argument('--last-months', type=int, default=None,
                       help='Filter data to last N months (e.g., --last-months 4 for last 4 months). '
                            'Default: None (use full data)')
    parser.add_argument('--last-percent', type=float, default=None,
                       help='Filter data to last N percent (e.g., --last-percent 30 for last 30%% of data). '
                            'Default: None (use full data = 100%%)')
    
    # Time-range filtering (NEW v3.1) - for daytime/nighttime window selection
    parser.add_argument('--time-range', type=str, default='all',
                       choices=['all', 'daytime', 'nighttime'],
                       help='Filter windows by start time: '
                            '"all" = all windows (default), '
                            '"daytime" = windows starting 6AM-6PM (6:00-17:59), '
                            '"nighttime" = windows starting 6PM-6AM (18:00-5:59)')
    
    # API rate limiting
    parser.add_argument('--api-sleep', type=float, default=1.0,
                       help='Sleep time (seconds) between API requests to avoid rate limiting. '
                            'Default: 1.0. Set to 0 for no delay (not recommended for cloud APIs).')
    
    # Parallel processing (NEW v3.2) - for DeepSeek and other API providers
    parser.add_argument('--parallel-windows', type=parallel.parse_parallel, default=1,
                       help='Windows to answer at the same time (default: 1). With Ollama, auto uses as many as fit '
                            f'on the GPU with the whole model, up to {parallel.MOST}; a number is the most to use. '
                            'For DeepSeek: 6-10.')
    
    parser.add_argument('--data-path', type=str, 
                       default='data/final/train_features_cleaned.csv',
                       help='Path to data file')
    parser.add_argument('--output-dir', type=str, default='results/all_buildings_llm',
                       help='Output directory')
    parser.add_argument('--clean', action='store_true',
                       help='Clean previous results before running')
    parser.add_argument('--seed', type=parse_seed, default=42,
                       help='Random seed for Ollama, so repeated runs are closer to each other; none turns it off (default: 42)')
    parser.add_argument('--normal-windows', type=parse_normal_windows, default='off', metavar='AMOUNT',
                       help='Also test windows without labeled anomalies, to measure false alarms: a percentage '
                            'per building (10%%), a number per building (20), or all. Default: off.')
    parser.add_argument('--verbose', action='store_true',
                       help='Show per-window details in the terminal. They are always saved to the log file.')
    parser.add_argument('--resume', action='store_true',
                       help='Continue the newest matching experiment in --output-dir, skipping finished '
                            'buildings. Starts a new experiment when none matches.')
    parser.add_argument('--redo-failed', action='store_true',
                       help='Ask the model again only for the failed windows of the newest matching experiment, with '
                            'the same seed and settings. Good answers are reused and the scores are calculated again.')
    parser.add_argument('--list-options', action='store_true',
                       help='List available options')
    
    args = parser.parse_args()
    
    if args.list_options:
        print_available_options()
        return
    
    # Handle --list-models flag
    if args.list_models:
        console = palette.Console()
        console.print("[bold]Available models by provider[/bold]")
        
        models = APIModel.list_models()
        for provider, model_list in models.items():
            console.print(f"\n[bold yellow]{provider.upper()}[/bold yellow] ({len(model_list)} models):")
            for m in model_list:
                console.print(f"  [green]•[/green] {m}")
        
        console.print("\n[dim]Use with: --provider <provider> --model <model_name>[/dim]")
        return
    
    # Get API key from argument or environment
    api_key = args.api_key
    if args.provider == 'openrouter' and not api_key:
        api_key = os.getenv('OPENROUTER_API_KEY', '').strip().strip('"')
    elif args.provider == 'gemini' and not api_key:
        api_key = os.getenv('GEMINI_API_KEY', '').strip().strip('"')
    
    # Validate API key for cloud providers
    if args.provider in ['openrouter', 'gemini'] and not api_key:
        console = palette.Console()
        console.print(f"[red] API key required for {args.provider}![/red]")
        console.print(f"[yellow]Set {args.provider.upper()}_API_KEY in .env or use --api-key[/yellow]")
        return
    
    # Parse settings
    selected_features = FeatureRegistry.parse_feature_selection(args.features)
    
    if args.prompt_profile in METER_PROFILES:
        if args.prompt_technique != 'base':
            parser.error(f'--prompt-profile {args.prompt_profile} requires --prompt-technique base')
        if selected_features:
            parser.error(f'--prompt-profile {args.prompt_profile} uses meter readings only; set --features none')
        if args.num_few_shot:
            parser.error(f'--prompt-profile {args.prompt_profile} is zero-shot; set --num-few-shot 0')

    if args.redo_failed:
        args.resume = True
    if args.resume and args.clean:
        parser.error('--resume cannot be combined with --clean')
    if args.thinking != 'default' and args.provider != 'ollama':
        parser.error('--thinking is supported only with --provider ollama')
    if args.parallel_windows == 'auto' and args.provider != 'ollama':
        parser.error('--parallel-windows auto is supported only with --provider ollama; use a number')
    if args.thinking == 'both':
        if args.clean:
            parser.error('--thinking both cannot be combined with --clean; the second run would delete the first')
        sys.exit(run_thinking_modes(args.model, sys.argv[1:]))
    if args.provider == 'ollama':
        if not ensure_ollama_ready(args.model):
            sys.exit(1)
        # Resolve the mode before naming the experiment, so results carry the mode that really ran
        args.thinking = resolve_thinking_mode(args.model, args.thinking)

    if args.window_size in WINDOW_SIZES:
        window_size = WINDOW_SIZES[args.window_size]
    else:
        window_size = int(args.window_size)
    
    # Create experiment name (sanitize model name for file paths)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    feature_str = "no_features" if not selected_features else "with_features"
    # Replace problematic characters in model name for directory names
    model_name_safe = args.model.replace(':', '_').replace('/', '_').replace('\\', '_')
    profile_suffix = "" if args.prompt_profile == "standard" else f"_{args.prompt_profile}"
    normal_suffix = "" if args.normal_windows == 'off' else f"_normal_{args.normal_windows.replace('%', 'pct')}"
    thinking_suffix = "" if args.thinking == "default" else f"_thinking_{args.thinking}"
    experiment_name = f"all_buildings_{model_name_safe}_{window_size}h_{feature_str}{profile_suffix}{thinking_suffix}{normal_suffix}_{timestamp}"
    
    # Master config
    config = {
        'experiment_name': experiment_name,
        'provider': args.provider,
        'model': args.model,
        'window_size': window_size,
        'stride': args.stride if args.stride else window_size,
        'features': selected_features,
        'prompt_technique': args.prompt_technique,
        'prompt_profile': args.prompt_profile,
        'thinking_mode': args.thinking,
        'temperature': first_temperature(args.prompt_technique, args.thinking),
        'explanation_needed': args.explanation_needed,  # Track explanation mode
        # NEW v3.0: Enhanced prompt engineering config
        'num_few_shot': args.num_few_shot,
        'reasoning_variant': args.reasoning_variant,
        'include_explanation': args.include_explanation,
        'smart_selection': True,  # Always ON
        'normal_windows': args.normal_windows,
        'normal_window_seed': NORMAL_WINDOW_SEED,
        'metrics_version': METRICS_VERSION,
        'seed': args.seed,
        'gpu': os.environ.get('RUN_GPU'),
        'context_length': os.environ.get('OLLAMA_CONTEXT_LENGTH'),
        'ollama_version': ollama_version.server_version(f"http://localhost:{OLLAMA_PORT}/api") if args.provider == 'ollama' else None,
        'f1_calculation': 'building_wise',
        'max_windows': args.max_windows,
        'max_buildings': args.max_buildings,
        'data_path': args.data_path,
        'timestamp': timestamp,
        'no_limits': True,
        'full_precision': True,
        'no_truncation': True,
        # NEW v3.1: Time-range filtering
        'time_range': args.time_range,
        # NEW v3.2: Parallel processing
        'parallel_windows': args.parallel_windows,
        # NEW v2.1: Temporal filtering
        'temporal_filter': {
            'last_months': args.last_months,
            'last_percent': args.last_percent,
            'filter_type': 'full_data_100_percent'  # Will be updated after filtering
        }
    }

    # Setup directories
    output_dir = project_root / args.output_dir
    resumed_config = None
    if args.resume:
        resumable_dir = find_resumable_experiment(output_dir, config)
        if args.redo_failed and not resumable_dir:
            palette.Console().print(f"[red]No experiment with these settings was found in[/red] {output_dir}")
            sys.exit(2)
        if resumable_dir:
            resumed_config = json.loads((resumable_dir / "experiment_config.json").read_text())
            experiment_name = resumable_dir.name
            config['experiment_name'] = experiment_name
            config['timestamp'] = resumed_config['timestamp']
            config['resumed_at'] = resumed_config.get('resumed_at', []) + [timestamp]
            # Runs from before this setting existed started with the same temperature with and without thinking
            config['temperature'] = resumed_config.get('temperature', first_temperature(args.prompt_technique))
            for key in ('redone', 'parallel_windows_used', 'answer_context', 'tokens_chosen_on_gpu'):
                if key in resumed_config:
                    config[key] = resumed_config[key]
    experiment_dir = output_dir / experiment_name
    
    console = palette.Console()
    
    # Clean previous results if requested
    if args.clean:
        clean_previous_results(output_dir, console)
    
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Two runs writing to one folder would corrupt the results; the lock ends with the process
    run_lock = open(experiment_dir / '.run.lock', 'a')
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        console.print(f"[red]Another run is already using[/red] {experiment_dir}")
        sys.exit(1)
    # The menu needs the process number to stop this run
    run_lock.truncate(0)
    run_lock.write(str(os.getpid()))
    run_lock.flush()
    if resumed_config and resumed_config['metrics_version'] in recalculate.UPDATABLE:
        with working("Updating the scores of the finished buildings", console):
            recalculate.update_experiment(experiment_dir)
    # Setup logging
    logger = setup_logging(experiment_name, experiment_dir, console, args.verbose)
    
    start_time = datetime.now()
    
    # Display settings; options left at their defaults stay out of the way
    if args.resume:
        run_status = 'Redoing failed windows' if args.redo_failed else 'Resuming a saved run' if resumed_config else 'New run (nothing to resume)'
    else:
        run_status = 'New run'
    settings = Table.grid(padding=(0, 3))
    settings.add_column(style="dim")
    settings.add_column()
    settings.add_row("Status", run_status)
    settings.add_row("Model", f"[bold]{args.model}[/bold] ({args.provider})")
    settings.add_row("Window", f"{window_size} hours")
    settings.add_row("Prompt", args.prompt_technique if args.prompt_profile == 'standard' else args.prompt_profile)
    settings.add_row("Features", ', '.join(selected_features) if selected_features else 'meter readings only')
    settings.add_row("Explanations", 'on' if args.explanation_needed else 'off')
    if args.thinking != 'default':
        settings.add_row("Thinking", args.thinking)
    if args.normal_windows != 'off':
        amount = args.normal_windows + (' per building' if args.normal_windows != 'all' else '')
        settings.add_row("Normal windows", f"{amount}, to measure false alarms")
    if args.num_few_shot:
        settings.add_row("Few-shot", f"{args.num_few_shot} examples")
    if args.api_sleep:
        settings.add_row("Request pause", f"{args.api_sleep:g} s")
    if args.parallel_windows != 1 and not args.redo_failed:
        settings.add_row("At once", "as many windows as fit" if args.parallel_windows == 'auto' else f"up to {args.parallel_windows} windows")
    if args.time_range != 'all':
        settings.add_row("Time range", f"{args.time_range} windows only")
    settings.add_row("Results", str(output_dir))
    if console.is_terminal:  # The live view shows the rest
        console.print(f"[bold]{args.model}[/bold], {window_size}h, thinking {args.thinking}: {run_status.lower()}")
    else:
        console.print(Panel(settings, title="[bold]All-building anomaly detection[/bold]", title_align="left",
                            border_style="cyan", padding=(1, 2)))

    logger.info(f"Experiment: {experiment_name} ({run_status})")
    logger.info(f"Settings: {json.dumps(config)}")
    
    if args.provider != 'ollama':
        console.print(f"[green]✓[/green] Using the {args.provider} API")
    
    config_path = experiment_dir / "experiment_config.json"
    # The code that made each part of the results
    config['code_versions'] = list(dict.fromkeys([*(resumed_config or {}).get('code_versions', []), about.version()]))
    if not resumed_config:
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    # Load data
    data_path = project_root / args.data_path
    if not data_path.exists():
        console.print(f"[red]Dataset not found:[/red] {data_path}")
        sys.exit(1)
    with working(f"Loading {data_path.name}", console):
        df = pd.read_csv(data_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values(['building_id', 'timestamp'])
    
    # NEW v2.1: Apply temporal filtering
    original_record_count = len(df)
    df, temporal_metadata = TemporalFilter.apply_temporal_filter(
        df,
        last_months=args.last_months,
        last_percent=args.last_percent,
        timestamp_col='timestamp',
        logger=logger
    )
    
    # Update config with actual filter metadata
    config['temporal_filter'] = temporal_metadata
    config['temporal_filter']['temporal_context'] = TemporalFilter.get_temporal_context_string(temporal_metadata)
    
    if resumed_config:
        saved_count = resumed_config['temporal_filter'].get('original_count')
        if saved_count not in (None, temporal_metadata['original_count']):
            console.print("[red]The dataset has changed since this experiment started; not resuming.[/red]")
            sys.exit(1)

    # Older experiments ignored the hours after the last full window, so their buildings cannot be mixed in
    leftover = bool((df.groupby('building_id').size() % window_size).any()) and config['stride'] == window_size
    if resumed_config and leftover and not resumed_config.get('leftover_window'):
        console.print("[red]This experiment did not test the last hours of the data; not resuming.[/red] "
                      "Choose another --output-dir to start a new one.")
        sys.exit(1)
    config['leftover_window'] = leftover

    # Resave config with updated temporal metadata
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Display temporal filter info
    filter_info = temporal_metadata['filter_type']
    retention = temporal_metadata['retention_percent']
    if retention < 100:
        console.print(f"[green]✓[/green] Using {retention:.1f}% of the data ({filter_info})")
    if temporal_metadata.get('filtered_date_range'):
        date_range = temporal_metadata['filtered_date_range']
        console.print(f"  From {date_range['start']} to {date_range['end']}")
    
    # Get all buildings
    all_buildings = sorted(df['building_id'].unique())
    
    # Handle --buildings argument (specific building selection)
    if args.buildings:
        # Parse comma-separated building IDs
        requested_buildings = [int(b.strip()) for b in args.buildings.split(',')]
        # Filter to only valid buildings that exist in the dataset
        all_buildings = [b for b in requested_buildings if b in all_buildings]
        if not all_buildings:
            console.print(f"[red]None of these buildings are in the dataset:[/red] {requested_buildings}")
            sys.exit(1)
        logger.info(f"Using specific buildings from --buildings: {all_buildings}")
    elif args.max_buildings:
        all_buildings = all_buildings[:args.max_buildings]
    
    total_buildings = len(all_buildings)
    # Saved so that an unfinished run can show its progress and be continued
    config['buildings'] = args.buildings
    config['buildings_selected'] = total_buildings
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    console.print(f"[green]✓[/green] Loaded {len(df):,} readings; buildings selected: {total_buildings}")
    logger.info(f"Processing {total_buildings} buildings")
    
    with working("Reading the finished buildings", console):
        completed_buildings = load_completed_buildings(experiment_dir)
        # Good answers and failed windows of each building that is redone
        redo = {b: load_saved_answers(experiment_dir / f"building_{b}") for b in map(int, all_buildings)
                if args.redo_failed and b in completed_buildings and completed_buildings[b].total_errors}
    if args.redo_failed:
        if not redo:
            console.print("[green]✓[/green] No failed windows; nothing to redo.")
            return
        rounds = config.setdefault('redone', [])
        rounds.append({'at': timestamp, 'windows': {}, 'still_failed': {}})
        all_buildings = list(redo)
        total_buildings = len(redo)
        console.print(f"[green]✓[/green] Redoing {sum(len(failed) for _, failed in redo.values())} failed windows "
                      f"in {total_buildings} buildings; good answers are reused")

    # Initialize model and prompt builder (shared across buildings)
    model = create_model(
        model_name=args.model,
        provider=args.provider,
        api_key=api_key,
        logger=logger.getChild('steps'),
        thinking=args.thinking,
        seed=args.seed
    )
    model.first_temperature = config['temperature']
    prompt_builder = PromptBuilder(logger=logger.getChild('steps'))
    if args.provider == 'ollama':
        fitted = None if redo else fit_parallel(args, model, window_size, console)
        args.parallel_windows = fitted.answers if fitted else 1
        if not fitted and isinstance(model, OllamaModel):
            fitted = answer_alone(args, model, window_size, console)
        context = fitted.context if fitted else None
        # Windows asked again are described by their own entry
        (rounds[-1] if redo else config).update(parallel_windows_used=args.parallel_windows, answer_context=context,
                                                     tokens_chosen_on_gpu=bool(fitted and fitted.server.choose_on_gpu))
        if not redo:  # A redo is saved with its first finished building
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
    
    # Process all buildings
    # Results already in the folder stay in the summaries, whatever is selected now
    building_results: List[BuildingLog] = list(completed_buildings.values())
    if completed_buildings:
        if not redo:
            console.print(f"[green]✓[/green] Buildings already complete: {len(completed_buildings)}")
        logger.info(f"Resuming with {len(completed_buildings)} completed buildings")
    
    warned = False  # Email once per run when a model keeps failing
    remaining = [b for b in all_buildings if int(b) in redo or int(b) not in completed_buildings]
    if redo:  # Only the failed windows take time
        planned = {b: np.cumsum(np.isin(np.arange(completed_buildings[b].total_windows), failed)) for b, (_, failed) in redo.items()}
    else:
        with working("Counting the windows to ask", console):
            planned = plan_calls(df, remaining, window_size, args.stride or window_size, args.max_windows, args.normal_windows)
    time_left = TimeLeft(round(sum(calls[-1] for calls in planned.values() if len(calls))))

    queue = parallel.WindowQueue(args.parallel_windows) if args.parallel_windows > 1 and not redo else None
    answers_now: Dict[int, int] = {}  # Answers so far of the buildings that are asked now, oldest first
    counting = threading.Lock()

    def scores_so_far() -> Dict[str, Any]:
        scored = [b for b in building_results if b.windows_processed]
        return {
            'mean_f1': float(np.mean([b.overall_f1 for b in scored])) if scored else None,
            'mean_range_f1': float(np.mean([b.overall_range_f_score for b in scored])) if scored else None,
            'answers': sum(b.total_llm_calls for b in building_results) + sum(answers_now.values()),
            'failed': sum(b.total_errors for b in building_results),
        }

    notify.start_status_mails(logger)
    with RunScreen(console, experiment_dir, getattr(model, 'speed', None), model=args.model, window_size=window_size, thinking=args.thinking,
                   total=total_buildings, done=total_buildings - len(remaining), parallel=args.parallel_windows, **scores_so_far()) as screen, queue or nullcontext():
        # A redone building replaces the saved one only when it is complete, so a crash cannot lose results
        work_dir = experiment_dir / 'redo' if redo else experiment_dir

        def process(building_id) -> BuildingLog:
            saved_answers = redo.get(int(building_id), ({}, []))[0]
            set_aside_unfinished_building(work_dir, building_id)
            building_data = df[df['building_id'] == building_id].copy()
            calls = planned.get(int(building_id), ())

            def show_progress() -> None:
                """Show the oldest building; the places it does not need already work on the next ones."""
                oldest = next(iter(answers_now), int(building_id))
                screen.update(building=oldest, window_index=answers_now.get(oldest, 0), windows=int(planned[oldest][-1]) if len(planned[oldest]) else 0,
                              time_left=time_left.text(sum(answers_now.values())))

            def answered(done: int, window: Optional[WindowLog]) -> None:
                with counting:
                    answers_now[int(building_id)] = done
                    screen.answered(describe_answer(window))
                    show_progress()

            def window_callback(idx, total, status, window=None):
                """Report progress with one window at a time"""
                done = calls[min(idx, len(calls)) - 1] if idx and len(calls) else 0
                if status.startswith('F1=') and idx - 1 not in saved_answers:  # The model answered it now
                    screen.answered(describe_answer(window))
                screen.update(window_index=int(idx), windows=int(total), time_left=time_left.text(done))

            if queue:
                with counting:
                    answers_now[int(building_id)] = 0
                    show_progress()
            else:
                estimated_windows = max(1, (len(building_data) - window_size) // (args.stride or window_size) + 1)
                screen.update(building=int(building_id), window_index=0, windows=min(estimated_windows, args.max_windows or estimated_windows))

            return process_building(
                building_id=building_id,
                building_data=building_data,
                model=model,
                prompt_builder=prompt_builder,
                window_size=window_size,
                feature_categories=selected_features,
                prompt_technique=args.prompt_technique,
                base_experiment_dir=work_dir,
                logger=logger,
                max_windows=args.max_windows,
                stride=args.stride,
                explanation_needed=args.explanation_needed,
                num_few_shot=args.num_few_shot,
                reasoning_variant=args.reasoning_variant,
                prompt_profile=args.prompt_profile,
                window_progress_callback=None if queue else window_callback,
                api_sleep=args.api_sleep,
                time_range=args.time_range,
                parallel_windows=args.parallel_windows if queue else 1,
                normal_windows=args.normal_windows,
                console=console,
                saved_answers=saved_answers,
                answered=answered,
                queue=queue
            )

        def set_aside_failed_buildings() -> None:
            """End the queue and keep no other building whose answers failed because the server did."""
            if queue:
                queue.stop()
                for other in list(answers_now):
                    summary = work_dir / f"building_{other}" / 'building_summary.json'
                    if summary.is_file() and json.loads(summary.read_text())['total_errors']:
                        set_aside_unfinished_building(work_dir, other)

        for building_id, building_log in queue.finished(remaining, process) if queue else ((b, process(b)) for b in remaining):
            failed = redo.get(int(building_id), ({}, []))[1]
            with counting:
                answers_now.pop(int(building_id), None)
            logger.info(f"Building {building_id} finished: {building_log.windows_processed} windows asked, "
                        f"{building_log.total_errors} failed, F1 {building_log.overall_f1:.4f}, "
                        f"range F1 {building_log.overall_range_f_score:.4f}")

            # Requests to a stopped server fail as all-normal predictions, so do not keep them
            if args.provider == 'ollama' and building_log.total_errors and not check_ollama_running():
                set_aside_unfinished_building(work_dir, building_id)
                set_aside_failed_buildings()
                screen.stop()
                logger.error(f"Ollama stopped during building {building_id}. Run the same command with --resume to continue.")
                sys.exit(1)

            if run_server and not run_server.still_on_gpu():
                if building_log.total_errors:
                    set_aside_unfinished_building(work_dir, building_id)
                set_aside_failed_buildings()
                screen.stop()
                logger.error("A part of the model moved to the CPU, so the run stops. Run the same command with --resume to continue.")
                sys.exit(1)  # Started again, it finds out how much fits now

            if redo:
                time_left.finished += len(failed)
                old = completed_buildings[int(building_id)]
                rounds[-1]['still_failed'][str(building_id)] = building_log.total_errors
                rounds[-1]['windows'][str(building_id)] = failed
                if building_log.total_errors < old.total_errors:
                    set_aside_unfinished_building(experiment_dir, building_id)
                    (work_dir / f"building_{building_id}").rename(experiment_dir / f"building_{building_id}")
                    building_results.remove(old)
                    building_results.append(building_log)
                else:  # No better, so the saved building stays
                    set_aside_unfinished_building(work_dir, building_id)
                    building_log = old
                with open(config_path, 'w') as f:
                    json.dump(config, f, indent=2)
                # The finished experiment already has a summary, which must not keep the old scores
                export_experiment_summary_json(building_results, experiment_dir, config, start_time)
            else:
                time_left.finished += building_log.total_llm_calls
                building_results.append(building_log)
            export_building_metrics_csv(sorted(building_results, key=lambda b: int(b.building_id)), experiment_dir)
            
            errors, calls = (sum(getattr(b, name) for b in building_results) for name in ('total_errors', 'total_llm_calls'))
            if not warned and not redo and errors >= 5 and errors >= 0.2 * calls:
                warned = True
                logger.warning(f"{errors} of {calls} model answers failed so far")
                notify.send(f"{args.model}, {window_size}h: many failed answers",
                            f"{errors} of {calls} answers failed or could not be read. The run is still going.\n"
                            f"Folder: {experiment_dir.resolve()}", status="warning")

            scored = bool(building_log.windows_processed)
            screen.update(
                done=screen.state['done'] + 1,
                latest={'building': int(building_id), 'f1': float(building_log.overall_f1) if scored else None,
                        'range_f1': float(building_log.overall_range_f_score),
                        'precision': float(building_log.overall_precision), 'recall': float(building_log.overall_recall)},
                time_left=time_left.text(),
                **scores_so_far()
            )
            
            # Periodic GC
            gc.collect()
    
    building_results.sort(key=lambda b: int(b.building_id))

    # Export CSVs and summary
    with working("Saving the results", console):
        building_csv = export_building_metrics_csv(building_results, experiment_dir)
        summary_json = export_experiment_summary_json(building_results, experiment_dir, config, start_time)
    
    successful = [b for b in building_results if b.windows_processed > 0]
    failed_windows = sum(b.total_errors for b in building_results)

    console.print()
    results = Table(title=f"Results: {args.model}, {window_size}h", title_justify="left", title_style="bold",
                    box=box.SIMPLE_HEAD, header_style="dim")
    results.add_column("Mean over buildings")
    results.add_column("Score", justify="right")
    if successful:
        for label, metric in (("F1", 'f1'), ("Precision", 'precision'), ("Recall", 'recall'), ("Range F1", 'range_f_score'),
                              ("Range AUC-PR", 'range_auc_pr'), ("VUS-PR", 'vus_pr')):
            results.add_row(
                label,
                f"{np.mean([getattr(b, f'overall_{metric}') for b in successful]):.4f}",
            )
        console.print(results)
        tested_buildings = [b for b in successful if b.normal_windows_tested]
        if tested_buildings:
            tested = sum(b.normal_windows_tested for b in tested_buildings)
            flagged = sum(b.normal_windows_flagged for b in tested_buildings)
            false_alarms = Table(title="False alarms on normal windows", title_justify="left", title_style="bold",
                                 box=box.SIMPLE_HEAD, header_style="dim")
            false_alarms.add_column("Measure")
            false_alarms.add_column("Value", justify="right")
            false_alarms.add_row("Normal windows tested", f"{tested:,}")
            false_alarms.add_row("Windows with a false alarm", f"{flagged:,} ({flagged / tested:.1%})")
            false_alarms.add_row("Estimated precision", f"{np.mean([b.estimated_precision for b in tested_buildings]):.4f}")
            false_alarms.add_row("Estimated F1", f"{np.mean([b.estimated_f1 for b in tested_buildings]):.4f}")
            console.print(false_alarms)
            console.print("[dim]The scores in the first table leave these windows out. The estimates scale the "
                          "sample to every normal window.[/dim]")
        elif args.normal_windows == 'off':
            console.print("[dim]Windows without labeled anomalies are skipped, so false alarms there are not "
                          "measured. Use --normal-windows to test some.[/dim]")
    else:
        console.print("[yellow]No window contained an anomaly, so the model was not called.[/yellow]")

    totals = Table.grid(padding=(0, 3))
    totals.add_column(style="dim")
    totals.add_column()
    totals.add_row("Buildings", f"{len(building_results):,}")
    totals.add_row("LLM windows", f"{sum(b.windows_processed for b in building_results):,}")
    totals.add_row("Failed windows", f"[red]{failed_windows:,}[/red]" if failed_windows else "0")
    if redo:
        tried = sum(len(failed) for _, failed in redo.values())
        totals.add_row("Redone windows", f"{tried:,} tried, {tried - sum(rounds[-1]['still_failed'].values()):,} now answered")
    totals.add_row("Model time", str(timedelta(seconds=round(sum(b.total_processing_time for b in building_results)))))
    totals.add_row("Tokens", f"{sum(b.total_tokens for b in building_results):,}")
    totals.add_row("Metrics", building_csv.name)
    totals.add_row("Summary", summary_json.name)
    console.print()
    console.print(totals)
    # Printed on its own so a long path can still be copied
    console.print(f"[dim]Folder[/dim]\n{experiment_dir}", soft_wrap=True)

    logger.info(f"Experiment completed: {experiment_dir}")
    return bool(args.provider == 'ollama' and getattr(model, 'ran_out_of_room', 0))


if __name__ == "__main__":
    normal_server = os.environ.get('OLLAMA_HOST')
    try:
        try:
            more_room_needed = main()
        finally:
            if run_server:
                with working("Closing the Ollama server of this run"):
                    run_server.stop()
        if more_room_needed:
            os.environ.pop('OLLAMA_HOST', None)
            if normal_server is not None:
                os.environ['OLLAMA_HOST'] = normal_server
            sys.exit(redo_with_more_room())
    except KeyboardInterrupt:
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(130)  # sys.exit would wait for answers that other threads still ask for

#!/usr/bin/env python3
"""
Single Building Test with Comprehensive Logging
================================================

Tests a single building with full logging capabilities:
- Window-level predictions and metrics
- LLM prompt/response logging  
- Building-level aggregated results
- Smart window selection (only process anomalous windows)
- Configurable window sizes
- NO memory or computational constraints - processes all data

Usage:
    python run_single_building.py --building 1 --window-size 24 --model llama3:8b
    python run_single_building.py --building 1 --window-size 48 --smart-selection
    python run_single_building.py --building 1 --window-size 168 --feature-mode all_features
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import sys
import gc
import argparse
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from collections import defaultdict
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score, 
    confusion_matrix, classification_report
)
from tqdm import tqdm  # Progress bars for long operations
from rich.console import Console  # Rich console output
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
import subprocess
import requests
import os

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from energy_anomaly_detection.data.data_loader import DataLoader
from energy_anomaly_detection.data.temporal_filter import TemporalFilter
from energy_anomaly_detection.models.ollama_models import OllamaModel
from energy_anomaly_detection.models.ollama_models import model_is_available
from energy_anomaly_detection.models.api_models import APIModel
from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder
from energy_anomaly_detection.utils.enhanced_experiment_logger import (
    EnhancedExperimentLogger, WindowLog, BuildingLog, LLMInteractionLog
)
from energy_anomaly_detection.data.feature_registry import (
    FeatureRegistry, PromptRegistry, print_available_options
)
from energy_anomaly_detection.evaluation.advanced_metrics import compute_range_f_score


# SUPPORTED PROVIDERS
SUPPORTED_PROVIDERS = ['ollama', 'openrouter', 'gemini', 'deepseek']


# OLLAMA MANAGEMENT FUNCTIONS

def check_ollama_running(port: int = 11434, timeout: int = 5) -> bool:
    """Check if Ollama is running on the specified port"""
    try:
        response = requests.get(f"http://localhost:{port}/api/tags", timeout=timeout)
        return response.status_code == 200
    except:
        return False


def get_available_models(port: int = 11434) -> List[str]:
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
        
        # Verify stopped
        check = subprocess.run(['pgrep', '-f', 'ollama'], capture_output=True)
        if check.returncode == 0:
            subprocess.run(['pkill', '-9', 'ollama'], capture_output=True)
            time.sleep(2)
        
        print("")
        return True
    except Exception as e:
        print(f" ({e})")
        return False


def start_ollama(port: int = 11434, keep_alive: str = '48h', num_parallel: int = 8) -> bool:
    """Start Ollama server with optimized settings"""
    # Check if already running
    if check_ollama_running(port):
        print(f" Ollama already running on port {port}")
        return True
    
    print(f" Starting Ollama on port {port}...", end=' ', flush=True)
    
    env = os.environ.copy()
    env['OLLAMA_HOST'] = f'0.0.0.0:{port}'
    env['OLLAMA_KEEP_ALIVE'] = keep_alive
    env['OLLAMA_NUM_PARALLEL'] = str(num_parallel)
    
    try:
        process = subprocess.Popen(
            ['ollama', 'serve'],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True
        )
        
        # Wait for it to start (up to 30 seconds)
        for i in range(30):
            time.sleep(1)
            if check_ollama_running(port):
                print("")
                return True
        
        print(" (timeout)")
        return False
    except Exception as e:
        print(f" ({e})")
        return False


def pull_model(model_name: str, port: int = 11434) -> bool:
    """Pull/download a model if not already available"""
    available = get_available_models(port)
    
    if model_is_available(model_name, available):
        print(f" Model {model_name} already available")
        return True
    
    print(f" Pulling model {model_name}...", flush=True)
    
    env = os.environ.copy()
    env['OLLAMA_HOST'] = f'localhost:{port}'
    
    try:
        result = subprocess.run(
            ['ollama', 'pull', model_name],
            env=env,
            capture_output=True,
            text=True,
            timeout=600  # 10 minute timeout for large models
        )
        if result.returncode == 0:
            print(f" Model {model_name} pulled successfully")
            return True
        else:
            print(f" Failed to pull model: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print(f" Timeout pulling model {model_name}")
        return False
    except Exception as e:
        print(f" Error pulling model: {e}")
        return False


def warm_up_model(model_name: str, port: int = 11434) -> bool:
    """Warm up model by sending a simple request to load it into memory"""
    print(f" Warming up {model_name}...", end=' ', flush=True)
    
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
        if response.status_code == 200:
            print("")
            return True
        else:
            print(f" (status {response.status_code})")
            return False
    except Exception as e:
        print(f" ({e})")
        return False


# Default Ollama configuration
OLLAMA_PORT = 11434
OLLAMA_KEEP_ALIVE = '48h'
OLLAMA_NUM_PARALLEL = 8


def ensure_ollama_ready(model_name: str) -> bool:
    """
    Ensure Ollama is running and model is ready.
    Automatically starts Ollama if not running, pulls model if needed.
    
    Args:
        model_name: Name of the model to use
    
    Returns:
        True if Ollama is ready with the model, False otherwise
    """
    port = OLLAMA_PORT
    console = Console()
    console.print(f"\n[bold cyan]{'='*60}[/bold cyan]")
    console.print("[bold green] OLLAMA SETUP (AUTOMATIC)[/bold green]")
    console.print(f"[bold cyan]{'='*60}[/bold cyan]")
    
    # Step 1: Check if running, start if not
    if not check_ollama_running(port):
        console.print(f"[yellow]Ollama not running on port {port}[/yellow]")
        if not start_ollama(port):
            console.print("[red] Failed to start Ollama![/red]")
            console.print("[yellow]Please start manually:[/yellow]")
            console.print(f"  OLLAMA_HOST=0.0.0.0:{port} OLLAMA_KEEP_ALIVE=48h OLLAMA_NUM_PARALLEL=8 ollama serve")
            return False
    else:
        console.print(f"[green] Ollama running on port {port}[/green]")
    
    # Step 3: Pull model if needed
    if not pull_model(model_name, port):
        console.print(f"[red] Failed to pull model {model_name}![/red]")
        return False
    
    # Step 4: Warm up the model
    if not warm_up_model(model_name, port):
        console.print(f"[yellow] Model warm-up failed, but continuing...[/yellow]")
    
    # Step 5: Display available models
    available = get_available_models(port)
    console.print(f"\n[cyan]Available models ({len(available)}):[/cyan]")
    for m in available[:10]:
        marker = "→" if model_name in m else " "
        console.print(f"  {marker} {m}")
    if len(available) > 10:
        console.print(f"  ... and {len(available) - 10} more")
    
    console.print(f"\n[bold green] Ollama ready with {model_name}[/bold green]")
    console.print(f"[bold cyan]{'='*60}[/bold cyan]\n")
    
    return True


def cleanup_ollama():
    """Cleanup after experiment - keep Ollama running for next experiment"""
    print("ℹ Ollama kept running for subsequent experiments (KEEP_ALIVE=48h)")


# Window size configurations (in hours)
WINDOW_SIZES = {
    '1day': 24,
    '2day': 48,
    '3day': 72,
    '1week': 168
}

# Feature categories and prompt techniques are now dynamically discovered
# from PromptBuilder via the FeatureRegistry and PromptRegistry classes.
# Available categories: building_characteristics, temporal, environmental, engineered
# Available prompt techniques: base, chain_of_thought


def setup_logging(experiment_name: str, log_dir: Path, verbose: bool = False) -> logging.Logger:
    """Write complete diagnostics to file and keep the default terminal concise."""
    logger = logging.getLogger('single_building_test')
    logger.setLevel(logging.DEBUG)
    logger.handlers = []
    
    # File handler
    log_file = log_dir / f"{experiment_name}_main.log"
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    logger.addHandler(fh)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO if verbose else logging.WARNING)
    ch.setFormatter(logging.Formatter('%(asctime)s | %(message)s', datefmt='%H:%M:%S'))
    logger.addHandler(ch)
    
    return logger


def get_building_windows(building_data: pd.DataFrame, window_size: int, 
                        stride: Optional[int] = None) -> List[pd.DataFrame]:
    """
    Create sliding windows from building data
    
    Args:
        building_data: DataFrame for single building, sorted by timestamp
        window_size: Window size in hours
        stride: Stride in hours (default: window_size = no overlap)
    
    Returns:
        List of window DataFrames
    """
    if stride is None:
        stride = window_size  # No overlap by default
    
    windows = []
    for i in range(0, len(building_data) - window_size + 1, stride):
        window = building_data.iloc[i:i+window_size].copy()
        windows.append(window)
    
    return windows


def has_anomalies(window: pd.DataFrame) -> bool:
    """Check if window contains any anomalies"""
    return window['anomaly'].sum() > 0


def process_window(window: pd.DataFrame, window_index: int, building_id: int,
                   model: OllamaModel, prompt_builder: PromptBuilder,
                   feature_categories: List[str], 
                   prompt_technique: str,
                   window_size: int,
                   enhanced_logger: EnhancedExperimentLogger,
                   logger: logging.Logger,
                   smart_selection: bool = False,
                   explanation_needed: bool = True,
                   num_few_shot: int = 0,
                   reasoning_variant: str = "universal",
                   prompt_profile: str = "standard") -> WindowLog:
    """
    Process a single window and create comprehensive logs.
    
    Args:
        window: Window DataFrame
        window_index: Index of this window
        building_id: Building ID
        model: LLM model instance
        prompt_builder: Prompt builder instance
        feature_categories: Feature categories to include (dynamically selected)
        prompt_technique: Prompt technique to use (base, chain_of_thought, reasoning, etc.)
        window_size: Window size in hours
        enhanced_logger: Enhanced logger for structured logging
        logger: Python logger for console output
        smart_selection: If True, skip windows with no anomalies
        explanation_needed: If True, use explanation prompt and extract explanations
        num_few_shot: Number of few-shot examples to include (0=zero-shot)
        reasoning_variant: Reasoning prompt variant ('universal', 'compact', 'structured')
    
    Returns:
        WindowLog object with all details
    """
    start_time = time.time()
    
    # Extract true labels
    true_labels = window['anomaly'].values.tolist()
    true_anomaly_count = sum(true_labels)
    true_anomaly_ratio = true_anomaly_count / len(true_labels)
    
    # Window identification
    timestamp_start = pd.Timestamp(window['timestamp'].iloc[0]).isoformat()
    timestamp_end = pd.Timestamp(window['timestamp'].iloc[-1]).isoformat()
    
    # Extract individual timestamps for each hour
    timestamps = [pd.Timestamp(ts).isoformat() for ts in window['timestamp'].values]
    
    # Initialize window log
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
        explanation_needed=explanation_needed
    )
    
    # Smart selection: skip if no anomalies
    if smart_selection and true_anomaly_count == 0:
        window_log.was_skipped = True
        window_log.skip_reason = "no_anomalies"
        window_log.predictions = true_labels  # Pass through (use true labels as predictions)
        window_log.predicted_anomaly_count = 0
        window_log.predicted_anomaly_ratio = 0.0
        window_log.range_precision = 1.0
        window_log.range_recall = 1.0
        window_log.range_f_score = 1.0
        window_log.processing_time_seconds = time.time() - start_time
        
        # Note: Metrics left as 0.0, will be calculated at building level
        
        # Log to human-readable window details log (LLM NOT needed)
        enhanced_logger.log_window_detail(
            building_id=building_id,
            window_index=window_index,
            window_start=timestamp_start,
            window_end=timestamp_end,
            true_anomaly_count=0,
            total_points=len(window),
            llm_needed=False,
            feature_mode="",
            llm_input="",
            llm_output="",
            predicted_anomaly_count=0,
            processing_time=window_log.processing_time_seconds
        )
        
        logger.debug(f"Window {window_index}: Skipped (no anomalies)")
        return window_log
    
    # Process with LLM
    try:
        # Extract meter readings
        meter_readings = window['meter_reading'].values.tolist()
        
        # Extract feature data if categories are specified
        feature_data = prompt_builder.extract_feature_data(
            window, 
            feature_categories
        ) if feature_categories else {}
        
        # Flatten features for prompt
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
        
        # Calculate building anomaly ratio for context
        building_anomaly_ratio = window['anomaly'].mean()
        
        # Build prompt using dynamic technique selection
        # Uses modular YAML prompts with few-shot examples and reasoning variants
        prompt = prompt_builder.build_prompt(
            building_id=building_id,
            meter_readings=meter_readings,
            selected_categories=feature_categories,
            window_size=len(window),
            feature_data=flat_features,
            building_anomaly_ratio=building_anomaly_ratio,
            prompt_technique=prompt_technique,
            num_few_shot=num_few_shot,  # Few-shot examples from YAML
            include_explanation=explanation_needed,  # Request explanations in output
            reasoning_variant=reasoning_variant,  # Reasoning prompt variant
            prompt_profile=prompt_profile
        )
        
        # Store prompt configuration in window log
        window_log.prompt_technique = prompt_technique
        window_log.prompt_profile = prompt_profile
        window_log.num_few_shot = num_few_shot
        window_log.feature_categories = feature_categories
        window_log.expected_length = len(window)
        
        # Get max_retries for misalignment logic (only mark misaligned after all retries exhausted)
        max_retries = 2  # Must match the value used below
        
        # Generate response with retry (reduced to 2 retries for efficiency)
        response = model.generate_response_with_retry(
            prompt=prompt,
            expected_length=len(window),
            base_temperature=0.2,
            max_retries=max_retries
        )
        
        # Track retry count
        retry_count = response.get('attempt', 1) - 1
        window_log.retry_count = retry_count
        
        # Log LLM interaction
        llm_log = LLMInteractionLog(
            building_id=building_id,
            window_index=window_index,
            model_name=model.model_name,
            timestamp=datetime.now().isoformat(),
            full_prompt=prompt,
            prompt_tokens=response.get('prompt_tokens', 0),
            raw_response=response.get('content', ''),
            completion_tokens=response.get('completion_tokens', 0),
            total_tokens=response.get('total_tokens', 0),
            inference_time=response.get('inference_time', 0),
            parsing_success=response.get('success', False),
            temperature=0.2,
            retry_attempt=retry_count
        )
        
        # Parse predictions using robust parser
        if response['success']:
            parsing_result = model.parse_response_robust(
                response_content=response['content'],
                building_id=building_id,
                expected_length=len(window)
            )
            
            # Track alignment status
            received_length = len(parsing_result.predictions) if parsing_result.predictions else 0
            window_log.received_length = received_length
            
            # Check alignment: output length must match input length
            is_aligned = (received_length == len(window))
            
            if parsing_result.success and len(parsing_result.predictions) == len(true_labels):
                predictions = parsing_result.predictions
                window_log.response_aligned = True
                # Extract explanations if available (when explanation_needed=True)
                if hasattr(parsing_result, 'explanations') and parsing_result.explanations:
                    window_log.explanations = parsing_result.explanations
                    window_log.explanation_needed = explanation_needed
                    # Determine actual prompt technique used (may have been auto-selected)
                    window_log.prompt_technique = "explanation" if explanation_needed else prompt_technique
            else:
                predictions = [0] * len(window)
                window_log.success = False
                # Only mark as misaligned if all retries were exhausted AND length mismatch
                all_retries_used = (retry_count >= max_retries - 1)
                length_mismatch = (received_length != len(window))
                
                if all_retries_used and length_mismatch:
                    window_log.response_aligned = False
                    window_log.error_message = f"MISALIGNED after {max_retries} retries: Expected {len(window)}, got {received_length}"
                    logger.warning(f"Window {window_index}: MISALIGNED after all retries - Expected {len(window)}, got {received_length}")
                else:
                    window_log.response_aligned = is_aligned
                    window_log.error_message = f"Parsing failed: {parsing_result.error_message}"
            llm_log.parsed_predictions = predictions
        else:
            predictions = [0] * len(window)
            # Response generation failed after all retries - mark as misaligned
            window_log.response_aligned = False
            window_log.received_length = 0
            llm_log.error_occurred = True
            llm_log.error_message = response.get('error_message', 'Unknown error')
            window_log.success = False
            window_log.error_message = f"Generation failed after {max_retries} retries: {llm_log.error_message}"
        
        # Store predictions (metrics calculated at building level only)
        window_log.predictions = predictions
        window_log.predicted_anomaly_count = sum(predictions)
        window_log.predicted_anomaly_ratio = window_log.predicted_anomaly_count / len(predictions)
        
        # Note: F1, precision, recall, accuracy left as 0.0
        # These will be calculated at building level after all windows are processed
        
        # Token usage
        window_log.prompt_tokens = llm_log.prompt_tokens
        window_log.completion_tokens = llm_log.completion_tokens
        window_log.total_tokens = llm_log.total_tokens
        
        # Log LLM interaction
        enhanced_logger.log_llm_interaction(llm_log)
        
        # Log to human-readable window details log (LLM WAS needed)
        # Determine feature mode name from categories
        if not feature_categories:
            feature_mode_name = "no_features"
        elif len(feature_categories) == 4:
            feature_mode_name = "all_features"
        elif len(feature_categories) == 1:
            feature_mode_name = feature_categories[0]
        else:
            feature_mode_name = f"{len(feature_categories)}_categories"
        
        enhanced_logger.log_window_detail(
            building_id=building_id,
            window_index=window_index,
            window_start=timestamp_start,
            window_end=timestamp_end,
            true_anomaly_count=true_anomaly_count,
            total_points=len(window),
            llm_needed=True,
            feature_mode=feature_mode_name,
            feature_categories=feature_categories,
            prompt_technique=prompt_technique,
            num_few_shot=num_few_shot,
            reasoning_variant=reasoning_variant,
            llm_input=prompt,
            llm_output=response.get('content', ''),
            predicted_anomaly_count=window_log.predicted_anomaly_count,
            processing_time=time.time() - start_time,
            response_aligned=window_log.response_aligned,
            expected_length=len(window),
            received_length=window_log.received_length,
            retry_count=window_log.retry_count
        )
        
    except Exception as e:
        logger.error(f"Error processing window {window_index}: {str(e)}", exc_info=True)
        window_log.success = False
        window_log.error_message = str(e)
        window_log.predictions = [0] * len(window)
        window_log.response_aligned = False
        
        enhanced_logger.log_error(
            building_id=building_id,
            window_index=window_index,
            error_msg=str(e),
            context={
                'window_size': window_size, 
                'feature_categories': feature_categories,
                'prompt_technique': prompt_technique,
                'num_few_shot': num_few_shot
            }
        )
    
    window_log.processing_time_seconds = time.time() - start_time
    range_metrics = compute_range_f_score(window_log.true_labels, window_log.predictions or [])
    window_log.range_precision = range_metrics["range_precision"]
    window_log.range_recall = range_metrics["range_recall"]
    window_log.range_f_score = range_metrics["range_f_score"]
    return window_log


def process_building(building_id: int, building_data: pd.DataFrame,
                    model_name: str, window_size: int, 
                    feature_categories: List[str],
                    prompt_technique: str,
                    enhanced_logger: EnhancedExperimentLogger,
                    logger: logging.Logger,
                    smart_selection: bool = False,
                    max_windows: Optional[int] = None,
                    stride: Optional[int] = None,
                    show_progress: bool = True,
                    explanation_needed: bool = True,
                    num_few_shot: int = 0,
                    reasoning_variant: str = "universal",
                    prompt_profile: str = "standard",
                    provider: str = "ollama",
                    api_key: Optional[str] = None) -> BuildingLog:
    """
    Process entire building and create aggregated log - NO LIMITS BY DEFAULT.
    
    Args:
        building_id: Building ID
        building_data: DataFrame for this building
        model_name: Name of LLM model
        window_size: Window size in hours
        feature_categories: List of feature category names (from FeatureRegistry)
        prompt_technique: Prompt technique name (from PromptRegistry)
        enhanced_logger: Enhanced logger
        logger: Python logger
        smart_selection: Whether to skip non-anomalous windows
        max_windows: Optional limit on windows (None = process ALL windows)
        stride: Custom stride in hours (None = window_size, no overlap)
        show_progress: Whether to show progress bar
        explanation_needed: If True, use explanation prompt and extract explanations
        num_few_shot: Number of few-shot examples (0=zero-shot)
        reasoning_variant: Reasoning prompt variant ('universal', 'compact', 'structured')
        provider: Model provider ('ollama', 'openrouter', 'gemini')
        api_key: API key for cloud providers
    
    Returns:
        BuildingLog with aggregated results
    """
    # Rich console for better output
    console = Console()
    
    # Format feature list for display
    feature_display = ', '.join(feature_categories) if feature_categories else 'none (baseline)'
    
    console.print(f"\n[bold cyan]{'='*80}[/bold cyan]")
    console.print(f"[bold green]Processing Building {building_id}[/bold green]")
    console.print(f"[bold cyan]{'='*80}[/bold cyan]")
    console.print(f"  [yellow]Provider:[/yellow] {provider.upper()}")
    console.print(f"  [yellow]Model:[/yellow] {model_name}")
    console.print(f"  [yellow]Window Size:[/yellow] {window_size}h")
    console.print(f"  [yellow]Features:[/yellow] {feature_display}")
    console.print(f"  [yellow]Prompt Technique:[/yellow] {prompt_technique}")
    console.print(f"  [yellow]Prompt Profile:[/yellow] {prompt_profile}")
    console.print(f"  [yellow]Smart Selection:[/yellow] {smart_selection}")
    console.print(f"  [yellow]Total Records:[/yellow] {len(building_data):,}")
    if max_windows:
        console.print(f"  [red]Max Windows Limit:[/red] {max_windows} (testing mode)")
    else:
        console.print(f"  [green]Processing:[/green] ALL windows (no limit)")
    console.print(f"[bold cyan]{'='*80}[/bold cyan]")
    
    logger.info("="*80)
    logger.info(f"Processing Building {building_id}")
    logger.info("="*80)
    logger.info(f"  Provider: {provider}")
    logger.info(f"  Model: {model_name}")
    logger.info(f"  Window Size: {window_size}h")
    logger.info(f"  Features: {feature_display}")
    logger.info(f"  Prompt Technique: {prompt_technique}")
    logger.info(f"  Prompt Profile: {prompt_profile}")
    logger.info(f"  Smart Selection: {smart_selection}")
    logger.info(f"  Total Records: {len(building_data)}")
    logger.info("="*80)
    
    start_time = time.time()
    
    # Initialize model based on provider
    model = create_model(model_name, provider, api_key, logger)
    prompt_builder = PromptBuilder(logger=logger)
    # feature_categories is now passed directly from CLI arguments (no FEATURE_MODES dict)
    
    # Create windows with custom stride if provided
    windows = get_building_windows(building_data, window_size, stride=stride)
    actual_stride = stride if stride else window_size  # No overlap by default
    
    # Apply max_windows limit ONLY if specified (for testing)
    original_window_count = len(windows)
    if max_windows and max_windows < len(windows):
        windows = windows[:max_windows]
        console.print(f"[yellow] Limited to {max_windows} windows (from {original_window_count})[/yellow]")
    
    total_windows = len(windows)
    logger.info(f"Created {total_windows} windows (stride: {actual_stride}h)")
    console.print(f"[cyan]Created {total_windows:,} windows (stride: {actual_stride}h)[/cyan]\n")
    
    # Initialize building log
    feature_mode_str = ','.join(feature_categories) if feature_categories else 'none'
    building_log = BuildingLog(
        building_id=building_id,
        model_name=model_name,
        feature_mode=feature_mode_str,
        window_size_hours=window_size,
        prompt_technique=prompt_technique,
        prompt_profile=prompt_profile,
        num_few_shot=num_few_shot,
        reasoning_variant=reasoning_variant,
        feature_categories=feature_categories if feature_categories else [],
        total_windows=total_windows,
        windows_processed=0,
        windows_skipped=0,
        skip_reason_counts={},
        explanation_needed=explanation_needed
    )
    
    # Collect all true labels and predictions for building-level metrics
    all_true_labels = []
    all_predictions = []
    window_logs = []  # NEW v2.1: Track all window logs for LLM-only metrics calculation
    
    # Process each window with progress bar
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("•"),
        TextColumn("[cyan]{task.completed}/{task.total}[/cyan]"),
        TextColumn("•"),
        TimeRemainingColumn(),
        console=console,
        transient=False
    ) as progress:
        task = progress.add_task(
            f"[green]Processing windows for Building {building_id}...", 
            total=total_windows
        )
        
        for idx, window in enumerate(windows):
            # Update progress description
            status = " LLM" if has_anomalies(window) or not smart_selection else "⏭ Skip"
            progress.update(task, description=f"[green]Window {idx+1}/{total_windows} {status}")
            
            window_log = process_window(
                window=window,
                window_index=idx,
                building_id=building_id,
                model=model,
                prompt_builder=prompt_builder,
                feature_categories=feature_categories,
                prompt_technique=prompt_technique,
                window_size=window_size,
                enhanced_logger=enhanced_logger,
                logger=logger,
                smart_selection=smart_selection,
                explanation_needed=explanation_needed,
                num_few_shot=num_few_shot,  # Pass few-shot count
                reasoning_variant=reasoning_variant,  # Pass reasoning variant
                prompt_profile=prompt_profile
            )
            
            # Log window
            enhanced_logger.log_window(window_log)
            window_logs.append(window_log)  # NEW v2.1: Track for LLM-only metrics
            
            # Update building stats
            if window_log.was_skipped:
                building_log.windows_skipped += 1
                reason = window_log.skip_reason
                building_log.skip_reason_counts[reason] = building_log.skip_reason_counts.get(reason, 0) + 1
            else:
                building_log.windows_processed += 1
            
            # Accumulate labels for building-level metrics
            all_true_labels.extend(window_log.true_labels)
            all_predictions.extend(window_log.predictions or [0] * window_log.total_points)
            
            # Accumulate tokens and time
            building_log.total_prompt_tokens += window_log.prompt_tokens
            building_log.total_completion_tokens += window_log.completion_tokens
            building_log.total_tokens += window_log.total_tokens
            building_log.total_processing_time += window_log.processing_time_seconds
            
            if not window_log.success:
                building_log.total_errors += 1
            
            building_log.total_retries += window_log.retry_count
            
            # Track alignment statistics
            if not window_log.was_skipped:
                if window_log.response_aligned:
                    building_log.windows_aligned += 1
                else:
                    building_log.windows_misaligned += 1
            
            # Update progress
            progress.update(task, advance=1)
            
            # Periodic garbage collection for long runs
            if idx > 0 and idx % 100 == 0:
                gc.collect()
    
    # Calculate building-level metrics
    building_log.overall_f1 = f1_score(all_true_labels, all_predictions, zero_division=0)
    building_log.overall_precision = precision_score(all_true_labels, all_predictions, zero_division=0)
    building_log.overall_recall = recall_score(all_true_labels, all_predictions, zero_division=0)
    building_log.overall_accuracy = accuracy_score(all_true_labels, all_predictions)
    overall_range_metrics = compute_range_f_score(all_true_labels, all_predictions)
    building_log.overall_range_precision = overall_range_metrics["range_precision"]
    building_log.overall_range_recall = overall_range_metrics["range_recall"]
    building_log.overall_range_f_score = overall_range_metrics["range_f_score"]
    
    # NEW v2.1: Calculate LLM-only metrics from processed windows only
    llm_true_labels = []
    llm_predictions = []
    processed_window_f1s = []
    processed_window_precisions = []
    processed_window_recalls = []
    processed_window_accuracies = []
    processed_window_range_precisions = []
    processed_window_range_recalls = []
    processed_window_range_f_scores = []
    
    for wl in window_logs:
        if not wl.was_skipped and wl.predictions:
            # Accumulate labels only from LLM-processed windows
            llm_true_labels.extend(wl.true_labels)
            llm_predictions.extend(wl.predictions)
            processed_window_range_precisions.append(wl.range_precision)
            processed_window_range_recalls.append(wl.range_recall)
            processed_window_range_f_scores.append(wl.range_f_score)
            # Collect per-window metrics for averaging
            if wl.f1_score > 0 or wl.true_anomaly_count > 0:
                processed_window_f1s.append(wl.f1_score)
                processed_window_precisions.append(wl.precision)
                processed_window_recalls.append(wl.recall)
                processed_window_accuracies.append(wl.accuracy)
    
    # Calculate LLM-only metrics
    if llm_true_labels and len(set(llm_true_labels)) > 1:
        building_log.llm_processed_f1 = f1_score(llm_true_labels, llm_predictions, zero_division=0)
        building_log.llm_processed_precision = precision_score(llm_true_labels, llm_predictions, zero_division=0)
        building_log.llm_processed_recall = recall_score(llm_true_labels, llm_predictions, zero_division=0)
        building_log.llm_processed_accuracy = accuracy_score(llm_true_labels, llm_predictions)
    
    # Calculate per-window average metrics (processed only)
    if processed_window_f1s:
        building_log.avg_window_f1_processed = np.mean(processed_window_f1s)
        building_log.avg_window_precision = np.mean(processed_window_precisions)
        building_log.avg_window_recall = np.mean(processed_window_recalls)
        building_log.avg_window_accuracy = np.mean(processed_window_accuracies)
    if processed_window_range_f_scores:
        building_log.llm_processed_range_precision = np.mean(processed_window_range_precisions)
        building_log.llm_processed_range_recall = np.mean(processed_window_range_recalls)
        building_log.llm_processed_range_f_score = np.mean(processed_window_range_f_scores)
    
    # Calculate weighted average F1 across ALL windows (including skipped)
    all_window_f1s = [wl.f1_score if not wl.was_skipped else 1.0 for wl in window_logs]
    # For skipped windows, F1=1.0 (perfect match since true=pred=all zeros)
    building_log.avg_window_f1_all = np.mean(all_window_f1s) if all_window_f1s else 0.0
    
    # Track total LLM calls
    building_log.total_llm_calls = building_log.windows_processed
    
    # Confusion matrix
    cm = confusion_matrix(all_true_labels, all_predictions, labels=[0, 1])
    if cm.shape == (2, 2):
        building_log.true_negatives = int(cm[0, 0])
        building_log.false_positives = int(cm[0, 1])
        building_log.false_negatives = int(cm[1, 0])
        building_log.true_positives = int(cm[1, 1])
    
    building_log.avg_time_per_window = (
        building_log.total_processing_time / building_log.windows_processed 
        if building_log.windows_processed > 0 else 0
    )
    building_log.completed_at = datetime.now().isoformat()
    
    # Log building summary
    enhanced_logger.log_building(building_log)
    
    total_time = time.time() - start_time
    
    # Display results in rich table
    console.print(f"\n[bold cyan]{'='*80}[/bold cyan]")
    console.print(f"[bold green] BUILDING {building_id} COMPLETED[/bold green]")
    console.print(f"[bold cyan]{'='*80}[/bold cyan]\n")
    
    # Summary table
    summary_table = Table(title="Processing Summary", show_header=True, header_style="bold magenta")
    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Value", style="green", justify="right")
    summary_table.add_row("Total Windows", f"{total_windows:,}")
    summary_table.add_row("Windows Processed (LLM)", f"{building_log.windows_processed:,}")
    summary_table.add_row("Windows Skipped", f"{building_log.windows_skipped:,}")
    summary_table.add_row("Total Time", f"{total_time}s")
    summary_table.add_row("Avg Time/Window", f"{building_log.avg_time_per_window}s")
    summary_table.add_row("Total Tokens", f"{building_log.total_tokens:,}")
    console.print(summary_table)
    
    # Metrics table
    metrics_table = Table(title="\nPerformance Metrics (Building Level)", show_header=True, header_style="bold magenta")
    metrics_table.add_column("Metric", style="cyan")
    metrics_table.add_column("Value", style="green", justify="right")
    has_overall_positive = bool(np.any(all_true_labels) or np.any(all_predictions))
    point_metric_display = (
        (f"{building_log.overall_f1:.4f}", f"{building_log.overall_precision:.4f}", f"{building_log.overall_recall:.4f}")
        if has_overall_positive
        else ("N/A (no positive labels or predictions)", "N/A", "N/A")
    )
    metrics_table.add_row("F1 Score (Overall)", point_metric_display[0])
    metrics_table.add_row("Precision (Overall)", point_metric_display[1])
    metrics_table.add_row("Recall (Overall)", point_metric_display[2])
    metrics_table.add_row("Accuracy (Overall)", f"{building_log.overall_accuracy:.4f}")
    metrics_table.add_row("True Anomaly Points", f"{int(np.sum(all_true_labels)):,}")
    metrics_table.add_row("Predicted Anomaly Points", f"{int(np.sum(all_predictions)):,}")
    metrics_table.add_row("Range Precision (Overall)", f"{building_log.overall_range_precision:.4f}")
    metrics_table.add_row("Range Recall (Overall)", f"{building_log.overall_range_recall:.4f}")
    metrics_table.add_row("Range F1 (Overall)", f"{building_log.overall_range_f_score:.4f}")
    console.print(metrics_table)
    
    # NEW v2.1: LLM-only metrics table
    llm_metrics_table = Table(title="\nLLM-Only Metrics (Processed Windows)", show_header=True, header_style="bold yellow")
    llm_metrics_table.add_column("Metric", style="cyan")
    llm_metrics_table.add_column("Value", style="yellow", justify="right")
    has_llm_data = bool(llm_true_labels)
    has_llm_positive = bool(np.any(llm_true_labels) or np.any(llm_predictions))
    if not has_llm_data:
        llm_metric_display = ("N/A (no LLM-processed windows)", "N/A", "N/A", "N/A")
    elif has_llm_positive:
        llm_metric_display = (
            f"{building_log.llm_processed_f1:.4f}",
            f"{building_log.llm_processed_precision:.4f}",
            f"{building_log.llm_processed_recall:.4f}",
            f"{building_log.llm_processed_accuracy:.4f}",
        )
    else:
        llm_metric_display = (
            "N/A (no positive labels or predictions)",
            "N/A",
            "N/A",
            f"{building_log.llm_processed_accuracy:.4f}",
        )
    llm_metrics_table.add_row("F1 Score (LLM Only)", llm_metric_display[0])
    llm_metrics_table.add_row("Precision (LLM Only)", llm_metric_display[1])
    llm_metrics_table.add_row("Recall (LLM Only)", llm_metric_display[2])
    llm_metrics_table.add_row("Accuracy (LLM Only)", llm_metric_display[3])
    range_metric_display = (
        (f"{building_log.llm_processed_range_precision:.4f}", f"{building_log.llm_processed_range_recall:.4f}", f"{building_log.llm_processed_range_f_score:.4f}")
        if processed_window_range_f_scores
        else ("N/A", "N/A", "N/A")
    )
    llm_metrics_table.add_row("Mean Window Range Precision", range_metric_display[0])
    llm_metrics_table.add_row("Mean Window Range Recall", range_metric_display[1])
    llm_metrics_table.add_row("Mean Window Range F1", range_metric_display[2])
    llm_metrics_table.add_row("─" * 30, "─" * 10)
    if processed_window_f1s:
        processed_window_metrics_display = (
            f"{building_log.avg_window_f1_processed:.4f}",
            f"{building_log.avg_window_precision:.4f}",
            f"{building_log.avg_window_recall:.4f}",
        )
    else:
        processed_window_metrics_display = ("N/A", "N/A", "N/A")
    llm_metrics_table.add_row("Avg Window F1 (Processed)", processed_window_metrics_display[0])
    llm_metrics_table.add_row("Avg Window F1 (All)", f"{building_log.avg_window_f1_all:.4f}")
    llm_metrics_table.add_row("Avg Window Precision", processed_window_metrics_display[1])
    llm_metrics_table.add_row("Avg Window Recall", processed_window_metrics_display[2])
    llm_metrics_table.add_row("Total LLM Calls", f"{building_log.total_llm_calls:,}")
    console.print(llm_metrics_table)
    
    # Confusion matrix table
    cm_table = Table(title="\nConfusion Matrix", show_header=True, header_style="bold magenta")
    cm_table.add_column("", style="cyan")
    cm_table.add_column("Predicted Normal", style="green", justify="right")
    cm_table.add_column("Predicted Anomaly", style="red", justify="right")
    cm_table.add_row("Actual Normal", f"{building_log.true_negatives:,}", f"{building_log.false_positives:,}")
    cm_table.add_row("Actual Anomaly", f"{building_log.false_negatives:,}", f"{building_log.true_positives:,}")
    console.print(cm_table)
    
    console.print(f"\n[bold cyan]{'='*80}[/bold cyan]\n")
    
    logger.info(f"\n{'='*80}")
    logger.info(f"Building {building_id} completed in {total_time}s")
    logger.info(f"{'='*80}\n")
    
    return building_log


def create_model(model_name: str, provider: str, api_key: Optional[str] = None, 
                 logger: Optional[logging.Logger] = None):
    """
    Create appropriate model instance based on provider.
    
    Args:
        model_name: Name of the model
        provider: Provider type ('ollama', 'openrouter', 'gemini')
        api_key: API key for cloud providers (optional, can use env vars)
        logger: Logger instance
    
    Returns:
        Model instance (OllamaModel or APIModel)
    """
    provider = provider.lower()
    
    if provider == 'ollama':
        return OllamaModel(model_name, logger=logger)
    elif provider in ['openrouter', 'gemini', 'deepseek']:
        return APIModel(model_name, provider=provider, api_key=api_key, logger=logger)
    else:
        raise ValueError(f"Unsupported provider: {provider}. Supported: {SUPPORTED_PROVIDERS}")


def main():
    """Main execution"""
    parser = argparse.ArgumentParser(
        description='Single Building Test with Comprehensive Logging\n\n'
                    'Supports multiple providers: Ollama (local), OpenRouter (free API), Gemini (Google API)\n'
                    'Dynamic Feature Selection: Use --features to specify feature categories.\n'
                    'Dynamic Prompt Techniques: Use --prompt-technique to select prompt style.',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Building argument - not required if using --list-options
    parser.add_argument('--building', type=int, default=None,
                       help='Building ID to test (required unless using --list-options)')
    parser.add_argument('--model', type=str, default='llama3:8b',
                       help='LLM model name (default: llama3:8b for Ollama)')
    
    # Provider selection (NEW)
    parser.add_argument('--provider', type=str, default='ollama',
                       choices=SUPPORTED_PROVIDERS,
                       help='Model provider: ollama (local), openrouter (free API), gemini (Google). '
                            'Default: ollama')
    parser.add_argument('--api-key', type=str, default=None,
                       help='API key for openrouter/gemini. Can also use env vars: '
                            'OPENROUTER_API_KEY, GEMINI_API_KEY')
    
    # Window configuration
    parser.add_argument('--window-size', type=str, default='24',
                       help='Window size: 24, 48, 72, 168 or 1day, 2day, 3day, 1week (default: 24)')
    parser.add_argument('--stride', type=int, default=None,
                       help='Stride in hours (default: same as window_size = no overlap). '
                            'Use smaller stride for overlap, e.g., --stride 12 for 50%% overlap with 24h window')
    parser.add_argument('--max-windows', type=int, default=None,
                       help='Maximum windows to process (optional, default: process ALL windows)'
                            ' - Use only for quick testing, production should process all')
    
    # Feature configuration - dynamic discovery from PromptBuilder
    available_features = FeatureRegistry.get_category_names()
    parser.add_argument('--features', type=str, default='none',
                       help=f'Features to use: comma-separated list, "all", or "none" (default: none). '
                            f'Available: {available_features}')
    
    # Prompt technique - dynamic discovery
    available_techniques = PromptRegistry.get_technique_names()
    parser.add_argument('--prompt-technique', type=str, default='base',
                       choices=available_techniques,
                       help=f'Prompt technique (default: base). Available: {available_techniques}')

    parser.add_argument('--prompt-profile', choices=['standard', 'meter_indices_v1'],
                       default='standard',
                       help='Versioned prompt profile. meter_indices_v1 uses meter readings only and sparse index output.')
    
    # Explanation mode
    explanation_group = parser.add_mutually_exclusive_group()
    explanation_group.add_argument('--explanation-needed', dest='explanation_needed', action='store_true',
                                   help='Include short explanations for detected indices (default).')
    explanation_group.add_argument('--no-explanation', dest='explanation_needed', action='store_false',
                                   help='Return anomaly indices without explanations.')
    parser.set_defaults(explanation_needed=True)
    
    # NEW: Few-shot and reasoning parameters (from modular YAML prompts)
    parser.add_argument('--num-few-shot', type=int, default=0,
                       help='Number of few-shot examples to include (0=zero-shot, 1-5 recommended). '
                            'Examples are selected by window size from the bundled prompt templates.')
    parser.add_argument('--reasoning-variant', type=str, default='universal',
                       choices=['universal', 'compact', 'structured'],
                       help='Reasoning prompt variant for --prompt-technique=reasoning. '
                            'universal: Works with any <think> model; compact: Shorter format; '
                            'structured: Step-by-step (default: universal)')
    
    # Temporal filtering arguments (NEW v2.1)
    parser.add_argument('--last-months', type=int, default=None,
                       help='Filter data to last N months (e.g., --last-months 4 for last 4 months). '
                            'Default: None (use full data)')
    parser.add_argument('--last-percent', type=float, default=None,
                       help='Filter data to last N percent (e.g., --last-percent 30 for last 30%% of data). '
                            'Default: None (use full data = 100%%)')
    
    # Show available options
    parser.add_argument('--list-options', action='store_true',
                       help='List all available feature categories and prompt techniques')
    
    # Show available models
    parser.add_argument('--list-models', action='store_true',
                       help='List all available models by provider')
    parser.add_argument('--verbose', action='store_true',
                       help='Also print detailed per-window and response logs in the terminal')
    
    # Data path
    parser.add_argument('--data-path', type=str, 
                       default='data/final/train_features_cleaned.csv',
                       help='Path to data file')
    
    # Output directory
    parser.add_argument('--output-dir', type=str, default='logs/single_building_tests',
                       help='Output directory for logs')
    
    args = parser.parse_args()
    
    # Smart selection is ALWAYS enabled (skip windows with no anomalies)
    args.smart_selection = True
    
    # Handle --list-options flag
    if args.list_options:
        print_available_options()
        return
    
    # Handle --list-models flag
    if args.list_models:
        console = Console()
        console.print("\n[bold cyan]═══════════════════════════════════════════════════════════════[/bold cyan]")
        console.print("[bold cyan]           AVAILABLE MODELS BY PROVIDER                       [/bold cyan]")
        console.print("[bold cyan]═══════════════════════════════════════════════════════════════[/bold cyan]")
        
        models = APIModel.list_models()
        for provider, model_list in models.items():
            console.print(f"\n[bold yellow]{provider.upper()}[/bold yellow] ({len(model_list)} models):")
            if provider == "ollama":
                categories = (
                    ("Text", APIModel.OLLAMA_TEXT_MODELS),
                    ("Reasoning", APIModel.OLLAMA_REASONING_MODELS),
                    ("Lightweight", APIModel.OLLAMA_LIGHTWEIGHT_MODELS),
                    ("Multimodal", APIModel.OLLAMA_MULTIMODAL_MODELS),
                    ("Large", APIModel.OLLAMA_LARGE_MODELS),
                )
                for category, category_models in categories:
                    console.print(f"  [bold cyan]{category}[/bold cyan]")
                    for model_name in category_models:
                        console.print(f"    {model_name}")
                continue
            for m in model_list:
                console.print(f"  [green]•[/green] {m}")
        
        console.print("\n[dim]Use with: --provider <provider> --model <model_name>[/dim]")
        return
    
    # Check if building is provided (required for actual run)
    if not hasattr(args, 'building') or args.building is None:
        parser.error("--building is required unless using --list-options or --list-models")
    
    # Parse feature selection using registry
    selected_features = FeatureRegistry.parse_feature_selection(args.features)

    if args.prompt_profile == 'meter_indices_v1':
        if args.prompt_technique != 'base':
            parser.error('--prompt-profile meter_indices_v1 requires --prompt-technique base')
        if selected_features:
            parser.error('--prompt-profile meter_indices_v1 uses meter readings only; set --features none')
        if args.num_few_shot:
            parser.error('--prompt-profile meter_indices_v1 is zero-shot; set --num-few-shot 0')
    
    # Validate prompt technique
    if not PromptRegistry.validate_technique(args.prompt_technique):
        available = PromptRegistry.get_technique_names()
        parser.error(f"Invalid prompt technique '{args.prompt_technique}'. Available: {available}")
    
    # Parse window size
    if args.window_size in WINDOW_SIZES:
        window_size = WINDOW_SIZES[args.window_size]
    else:
        window_size = int(args.window_size)
    
    # Create descriptive feature string for experiment name
    if not selected_features:
        feature_str = "no_features"
    elif len(selected_features) == len(FeatureRegistry.get_category_names()):
        feature_str = "all_features"
    else:
        feature_str = "_".join(selected_features[:2])  # First 2 for brevity
    
    # Create experiment name
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    profile_suffix = "" if args.prompt_profile == "standard" else f"_{args.prompt_profile}"
    experiment_name = f"building_{args.building}_{args.model.replace(':', '_')}_{window_size}h_{feature_str}{profile_suffix}_{timestamp}"
    
    # Setup directories
    project_root = Path(__file__).parent.parent.parent
    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Rich console for better output
    console = Console()
    
    # Setup logging
    logger = setup_logging(experiment_name, output_dir, verbose=args.verbose)
    enhanced_logger = EnhancedExperimentLogger(experiment_name, output_dir, logger)
    
    console.print(f"\n[bold cyan]{'='*80}[/bold cyan]")
    console.print("[bold green] SINGLE BUILDING TEST WITH COMPREHENSIVE LOGGING[/bold green]")
    console.print(f"[bold cyan]{'='*80}[/bold cyan]")
    console.print(f"[yellow]Experiment:[/yellow] {experiment_name}")
    console.print(f"[yellow]Building ID:[/yellow] {args.building}")
    console.print(f"[yellow]Provider:[/yellow] {args.provider.upper()}")
    console.print(f"[yellow]Model:[/yellow] {args.model}")
    console.print(f"[yellow]Window Size:[/yellow] {window_size}h")
    console.print(f"[yellow]Stride:[/yellow] {args.stride if args.stride else window_size}h (no overlap)")
    console.print(f"[yellow]Features:[/yellow] {selected_features if selected_features else 'none (baseline)'}")
    console.print(f"[yellow]Prompt Technique:[/yellow] {args.prompt_technique}")
    console.print(f"[yellow]Prompt Profile:[/yellow] {args.prompt_profile}")
    console.print(f"[yellow]Explanation Needed:[/yellow] {args.explanation_needed}")
    console.print(f"[yellow]Smart Selection:[/yellow] Always ON (skip non-anomalous windows)")
    if args.max_windows:
        console.print(f"[red]Max Windows:[/red] {args.max_windows} (TESTING MODE)")
    else:
        console.print(f"[green]Processing:[/green] ALL windows (no limit)")
    console.print(f"[bold cyan]{'='*80}[/bold cyan]\n")
    
    logger.info("="*80)
    logger.info("SINGLE BUILDING TEST WITH COMPREHENSIVE LOGGING")
    logger.info("="*80)
    logger.info(f"Experiment: {experiment_name}")
    logger.info(f"Building ID: {args.building}")
    logger.info(f"Provider: {args.provider}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Window Size: {window_size}h")
    logger.info(f"Features: {selected_features if selected_features else 'none (baseline)'}")
    logger.info(f"Prompt Technique: {args.prompt_technique}")
    logger.info(f"Prompt Profile: {args.prompt_profile}")
    logger.info(f"Explanation Needed: {args.explanation_needed}")
    logger.info(f"Smart Selection: Always ON")
    logger.info("="*80)
    
    # MODEL SETUP - Based on provider
    if args.provider == 'ollama':
        console.print("[cyan]Setting up Ollama (local)...[/cyan]")
        logger.info("\nSetting up Ollama...")
        
        if not ensure_ollama_ready(args.model):
            console.print("[red] Failed to setup Ollama! Aborting.[/red]")
            logger.error("Failed to setup Ollama")
            return
        
        logger.info(f"Ollama ready with model: {args.model}")
    
    elif args.provider == 'openrouter':
        console.print("[cyan]Setting up OpenRouter API...[/cyan]")
        logger.info("\nSetting up OpenRouter API...")
        
        # Check API key
        api_key = args.api_key or os.getenv('OPENROUTER_API_KEY')
        if not api_key:
            console.print("[red] OpenRouter API key required! Set OPENROUTER_API_KEY or use --api-key[/red]")
            logger.error("OpenRouter API key not found")
            return
        
        console.print(f"[green] OpenRouter ready with model: {args.model}[/green]")
        logger.info(f"OpenRouter ready with model: {args.model}")
    
    elif args.provider == 'gemini':
        console.print("[cyan]Setting up Google Gemini API...[/cyan]")
        logger.info("\nSetting up Gemini API...")
        
        # Check API key
        api_key = args.api_key or os.getenv('GEMINI_API_KEY')
        if not api_key:
            console.print("[red] Gemini API key required! Set GEMINI_API_KEY or use --api-key[/red]")
            logger.error("Gemini API key not found")
            return
        
        console.print(f"[green] Gemini ready with model: {args.model}[/green]")
        logger.info(f"Gemini ready with model: {args.model}")
    
    # Save configuration
    config = {
        'experiment_name': experiment_name,
        'building_id': args.building,
        'provider': args.provider,
        'model': args.model,
        'window_size': window_size,
        'stride': args.stride if args.stride else window_size,  # No overlap by default
        'features': selected_features,
        'features_string': args.features,
        'prompt_technique': args.prompt_technique,
        'prompt_profile': args.prompt_profile,
        'smart_selection': args.smart_selection,
        'explanation_needed': args.explanation_needed,  # Explanation generation flag
        'num_few_shot': args.num_few_shot,  # Few-shot examples count
        'reasoning_variant': args.reasoning_variant,  # Reasoning prompt variant
        'max_windows': args.max_windows,
        'data_path': args.data_path,
        'timestamp': timestamp,
        'available_features': FeatureRegistry.get_category_names(),
        'available_techniques': PromptRegistry.get_technique_names(),
        'no_constraints': True,  # Flag indicating no artificial limits
        'ollama_port': 11434,  # Default port
        # NEW v2.1: Temporal filtering
        'temporal_filter': {
            'last_months': args.last_months,
            'last_percent': args.last_percent,
            'filter_type': 'full_data_100_percent'  # Will be updated after filtering
        }
    }
    enhanced_logger.save_config(config)
    
    # Load data
    console.print("[cyan]Loading data...[/cyan]")
    logger.info("\nLoading data...")
    data_path = project_root / args.data_path
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(['building_id', 'timestamp'])
    
    # Filter building
    building_data = df[df['building_id'] == args.building].copy()
    
    if len(building_data) == 0:
        console.print(f"[red] No data found for building {args.building}[/red]")
        logger.error(f"No data found for building {args.building}")
        return
    
    # NEW v2.1: Apply temporal filtering to building data
    original_record_count = len(building_data)
    building_data, temporal_metadata = TemporalFilter.apply_temporal_filter(
        building_data,
        last_months=args.last_months,
        last_percent=args.last_percent,
        timestamp_col='timestamp',
        logger=logger
    )
    
    # Update config with actual filter metadata
    config['temporal_filter'] = temporal_metadata
    config['temporal_filter']['temporal_context'] = TemporalFilter.get_temporal_context_string(temporal_metadata)
    enhanced_logger.save_config(config)  # Resave with updated temporal info
    
    if len(building_data) == 0:
        console.print(f"[red] No data remaining after temporal filter for building {args.building}[/red]")
        logger.error(f"No data remaining after temporal filter for building {args.building}")
        return
    
    # Display temporal filter info
    filter_info = temporal_metadata['filter_type']
    retention = temporal_metadata['retention_percent']
    console.print(f"[green] Loaded {original_record_count:,} records for building {args.building}[/green]")
    console.print(f"[yellow]Temporal Filter:[/yellow] {filter_info} ({retention:.1f}% data retained)")
    console.print(f"[cyan]  Filtered records: {len(building_data):,}[/cyan]")
    console.print(f"[cyan]  Date range: {building_data['timestamp'].min()} to {building_data['timestamp'].max()}[/cyan]")
    console.print(f"[cyan]  Anomaly ratio: {building_data['anomaly'].mean():.4f} ({int(building_data['anomaly'].sum()):,} anomalies)[/cyan]\n")
    
    logger.info(f"Loaded {original_record_count} records for building {args.building}")
    logger.info(f"Temporal filter: {filter_info} ({retention:.1f}% retained)")
    logger.info(f"Filtered records: {len(building_data)}")
    logger.info(f"Date range: {building_data['timestamp'].min()} to {building_data['timestamp'].max()}")
    logger.info(f"Anomaly ratio: {building_data['anomaly'].mean():.4f}")
    
    # Free memory from full dataframe
    del df
    gc.collect()
    
    # Process building - NO LIMITS
    logger.info("\nStarting building processing...")
    building_log = process_building(
        building_id=args.building,
        building_data=building_data,
        model_name=args.model,
        window_size=window_size,
        feature_categories=selected_features,
        prompt_technique=args.prompt_technique,
        enhanced_logger=enhanced_logger,
        logger=logger,
        smart_selection=args.smart_selection,
        max_windows=args.max_windows,  # None by default = ALL windows
        stride=args.stride,
        show_progress=True,
        explanation_needed=args.explanation_needed,
        num_few_shot=args.num_few_shot,  # Few-shot examples from YAML
        reasoning_variant=args.reasoning_variant,  # Reasoning prompt variant
        prompt_profile=args.prompt_profile,
        provider=args.provider,  # Model provider
        api_key=args.api_key  # API key for cloud providers
    )
    
    # Finalize and export all analysis files
    enhanced_logger.finalize()
    csv_path = enhanced_logger.export_predictions_csv()
    window_analysis_path = enhanced_logger.export_window_analysis_csv()
    model_comparison_path = enhanced_logger.export_model_comparison_json()
    alignment_report_path = enhanced_logger.export_alignment_report()
    
    # Final summary
    console.print(f"\n[bold cyan]{'='*80}[/bold cyan]")
    console.print("[bold green] EXPERIMENT COMPLETED[/bold green]")
    console.print(f"[bold cyan]{'='*80}[/bold cyan]")
    console.print(f"[yellow]Output directory:[/yellow] {enhanced_logger.experiment_dir}")
    console.print(f"[yellow]CSV predictions:[/yellow] {csv_path}")
    console.print(f"[yellow]Window analysis:[/yellow] {window_analysis_path}")
    console.print(f"[yellow]Model comparison:[/yellow] {model_comparison_path}")
    console.print(f"[yellow]Alignment report:[/yellow] {alignment_report_path}")
    console.print(f"[yellow]Statistics:[/yellow] {enhanced_logger.get_stats()}")
    console.print(f"[bold cyan]{'='*80}[/bold cyan]\n")
    
    logger.info("\n" + "="*80)
    logger.info("EXPERIMENT COMPLETED")
    logger.info("="*80)
    logger.info(f"Output directory: {enhanced_logger.experiment_dir}")
    logger.info(f"CSV predictions: {csv_path}")
    logger.info(f"Window analysis: {window_analysis_path}")
    logger.info(f"Model comparison: {model_comparison_path}")
    logger.info(f"Alignment report: {alignment_report_path}")
    logger.info(f"Statistics: {enhanced_logger.get_stats()}")
    logger.info("="*80)
    
    # Cleanup (keep Ollama running)
    cleanup_ollama()


if __name__ == "__main__":
    main()

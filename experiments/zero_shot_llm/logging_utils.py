#!/usr/bin/env python3
"""
Comprehensive Logging Infrastructure for LLM Experiments
========================================================

Provides structured, hierarchical logging for:
- Experiment-level events
- Model-level progress and metrics
- Building-level details
- Window-level predictions and errors

Outputs:
- Console progress (INFO level)
- Detailed log file (DEBUG level)
- Structured JSON logs for analysis
- CSV metrics for visualization

Author: Ganesh
Affiliation: Edge Intelligence Lab, IISc
Date: January 2026
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import logging
import json
import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, asdict, field
import traceback
import pandas as pd
import numpy as np


# ============================================================================
# LOGGING FORMATTERS
# ============================================================================

class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors for console output"""
    
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
        'RESET': '\033[0m'
    }
    
    def format(self, record):
        color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        reset = self.COLORS['RESET']
        record.levelname = f"{color}{record.levelname}{reset}"
        return super().format(record)


class JSONFormatter(logging.Formatter):
    """Formatter that outputs JSON for structured logging"""
    
    def format(self, record):
        log_obj = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'level': record.levelname,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        if hasattr(record, 'extra_data'):
            log_obj['data'] = record.extra_data
        return json.dumps(log_obj)


# ============================================================================
# DATA CLASSES FOR STRUCTURED LOGGING
# ============================================================================

@dataclass
class WindowLogEntry:
    """Log entry for a single window prediction"""
    building_id: int
    window_index: int
    timestamp_start: str
    timestamp_end: str
    
    # Ground truth
    true_labels: List[int]
    true_anomaly_count: int
    true_anomaly_ratio: float
    
    # Prediction
    predictions: Optional[List[int]] = None
    predicted_anomaly_count: int = 0
    
    # Metrics
    f1_score: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    accuracy: float = 0.0
    
    # Confusion matrix components
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    
    # Execution info
    inference_time_seconds: float = 0.0
    success: bool = False
    error_message: Optional[str] = None
    retry_count: int = 0
    
    # Explanation fields
    explanation_needed: bool = True
    explanations: Optional[List[str]] = None
    prompt_technique: str = "base"
    
    # Raw data (optional)
    raw_response: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class BuildingLogEntry:
    """Log entry for a building's complete results"""
    building_id: int
    model_name: str
    feature_mode: str
    
    # Aggregates
    num_windows: int = 0
    successful_windows: int = 0
    failed_windows: int = 0
    
    # Aggregated metrics
    mean_f1: float = 0.0
    mean_precision: float = 0.0
    mean_recall: float = 0.0
    mean_accuracy: float = 0.0
    
    # Totals
    total_inference_time: float = 0.0
    total_tp: int = 0
    total_fp: int = 0
    total_tn: int = 0
    total_fn: int = 0
    
    # Explanation tracking
    explanation_needed: bool = True
    total_explanations: int = 0
    prompt_technique: str = "base"
    
    # Window details
    window_results: List[Dict] = field(default_factory=list)


@dataclass
class ModelLogEntry:
    """Log entry for a model's complete results"""
    model_name: str
    model_size_gb: float
    model_size_category: str
    is_reasoning_model: bool
    feature_mode: str
    
    # Timing
    start_time: str = ""
    end_time: str = ""
    total_duration_seconds: float = 0.0
    
    # Counts
    total_buildings: int = 0
    successful_buildings: int = 0
    total_windows: int = 0
    successful_windows: int = 0
    
    # Aggregated metrics
    overall_f1: float = 0.0
    overall_precision: float = 0.0
    overall_recall: float = 0.0
    overall_accuracy: float = 0.0
    
    # Per-building metrics
    mean_building_f1: float = 0.0
    std_building_f1: float = 0.0
    min_building_f1: float = 0.0
    max_building_f1: float = 0.0
    median_building_f1: float = 0.0
    
    # Confusion matrix totals
    total_tp: int = 0
    total_fp: int = 0
    total_tn: int = 0
    total_fn: int = 0
    
    # Building details
    building_results: List[Dict] = field(default_factory=list)


# ============================================================================
# EXPERIMENT LOGGER CLASS
# ============================================================================

class ExperimentLogger:
    """
    Comprehensive logger for LLM anomaly detection experiments.
    
    Features:
    - Hierarchical logging (experiment > model > building > window)
    - Multiple output formats (console, file, JSON, CSV)
    - Real-time progress tracking
    - Structured metrics collection
    - Error tracking and analysis
    """
    
    def __init__(
        self,
        experiment_name: str,
        output_dir: Path,
        console_level: int = logging.INFO,
        file_level: int = logging.DEBUG,
        enable_json_log: bool = True
    ):
        self.experiment_name = experiment_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create timestamp for this run
        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{experiment_name}_{self.run_timestamp}"
        
        # Create run-specific directory
        self.run_dir = self.output_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup loggers
        self.logger = self._setup_logger(console_level, file_level)
        
        # JSON log file (for structured analysis)
        if enable_json_log:
            self.json_log_file = self.run_dir / f"{self.run_id}_structured.jsonl"
        else:
            self.json_log_file = None
        
        # Metrics storage
        self.model_results: List[ModelLogEntry] = []
        self.errors: List[Dict] = []
        
        # Progress tracking
        self.current_model = None
        self.current_building = None
        self.start_time = datetime.now()
        
    def _setup_logger(self, console_level: int, file_level: int) -> logging.Logger:
        """Setup the main logger with handlers"""
        logger = logging.getLogger(f'llm_experiment_{self.run_id}')
        logger.setLevel(logging.DEBUG)
        logger.handlers = []  # Clear existing handlers
        
        # Console handler with colors
        console_handler = logging.StreamHandler()
        console_handler.setLevel(console_level)
        console_format = ColoredFormatter(
            '%(asctime)s │ %(levelname)-8s │ %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler.setFormatter(console_format)
        logger.addHandler(console_handler)
        
        # File handler with full detail
        log_file = self.run_dir / f"{self.run_id}.log"
        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        file_handler.setLevel(file_level)
        file_format = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
        
        return logger
    
    def _log_json(self, event_type: str, data: Dict):
        """Write structured JSON log entry"""
        if self.json_log_file:
            entry = {
                'timestamp': datetime.now().isoformat(),
                'event_type': event_type,
                'experiment': self.experiment_name,
                'run_id': self.run_id,
                **data
            }
            with open(self.json_log_file, 'a') as f:
                f.write(json.dumps(entry) + '\n')
    
    # ========================================================================
    # EXPERIMENT LEVEL LOGGING
    # ========================================================================
    
    def experiment_start(self, config: Dict):
        """Log experiment start"""
        self.start_time = datetime.now()
        
        self.logger.info("=" * 100)
        self.logger.info("🚀 EXPERIMENT START: %s", self.experiment_name)
        self.logger.info("=" * 100)
        self.logger.info("Run ID: %s", self.run_id)
        self.logger.info("Output Directory: %s", self.run_dir)
        self.logger.info("Start Time: %s", self.start_time.strftime("%Y-%m-%d %H:%M:%S"))
        
        self.logger.info("\n📋 Configuration:")
        for key, value in config.items():
            if isinstance(value, list) and len(value) > 5:
                self.logger.info("   %s: %s... (%d items)", key, value[:5], len(value))
            else:
                self.logger.info("   %s: %s", key, value)
        
        self._log_json('experiment_start', {'config': config})
        
        # Save config to file
        config_file = self.run_dir / f"{self.run_id}_config.json"
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2, default=str)
        
        self.logger.info("\n✓ Configuration saved to: %s", config_file)
    
    def experiment_end(self, summary: Dict):
        """Log experiment completion"""
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        
        self.logger.info("\n" + "=" * 100)
        self.logger.info("🏁 EXPERIMENT COMPLETE: %s", self.experiment_name)
        self.logger.info("=" * 100)
        self.logger.info("End Time: %s", end_time.strftime("%Y-%m-%d %H:%M:%S"))
        self.logger.info("Total Duration: %.2f seconds (%.2f minutes)", duration, duration/60)
        
        self.logger.info("\n📊 Summary:")
        for key, value in summary.items():
            self.logger.info("   %s: %s", key, value)
        
        self._log_json('experiment_end', {'summary': summary, 'duration_seconds': duration})
        
        # Save all results
        self._save_all_results()
    
    # ========================================================================
    # MODEL LEVEL LOGGING
    # ========================================================================
    
    def model_start(
        self,
        model_name: str,
        model_config: Dict,
        feature_mode: str,
        num_buildings: int
    ):
        """Log model test start"""
        self.current_model = model_name
        
        is_reasoning = model_config.get('is_reasoning', False)
        size_gb = model_config.get('size_gb', 0)
        size_cat = model_config.get('size_category', 'unknown')
        
        emoji = "🧠" if is_reasoning else "📝"
        
        self.logger.info("\n" + "═" * 100)
        self.logger.info("%s MODEL: %s", emoji, model_name)
        self.logger.info("═" * 100)
        self.logger.info("   Size: %.1f GB (%s)", size_gb, size_cat)
        self.logger.info("   Type: %s", "Reasoning Model" if is_reasoning else "Standard Model")
        self.logger.info("   Feature Mode: %s", feature_mode)
        self.logger.info("   Buildings to process: %d", num_buildings)
        
        self._log_json('model_start', {
            'model_name': model_name,
            'model_config': model_config,
            'feature_mode': feature_mode,
            'num_buildings': num_buildings
        })
    
    def model_progress(
        self,
        model_name: str,
        buildings_done: int,
        total_buildings: int,
        current_f1: float,
        elapsed_seconds: float
    ):
        """Log model progress"""
        pct = (buildings_done / total_buildings) * 100
        rate = buildings_done / elapsed_seconds if elapsed_seconds > 0 else 0
        eta = (total_buildings - buildings_done) / rate if rate > 0 else 0
        
        self.logger.info(
            "   Progress: %d/%d (%.1f%%) | F1: %.4f | Rate: %.2f bldg/s | ETA: %.1fs",
            buildings_done, total_buildings, pct, current_f1, rate, eta
        )
    
    def model_complete(self, result: ModelLogEntry):
        """Log model completion with full metrics"""
        self.model_results.append(result)
        
        self.logger.info("\n" + "─" * 80)
        self.logger.info("✅ MODEL COMPLETE: %s (%s)", result.model_name, result.feature_mode)
        self.logger.info("─" * 80)
        self.logger.info("   Duration: %.2f seconds", result.total_duration_seconds)
        self.logger.info("   Buildings: %d/%d successful", result.successful_buildings, result.total_buildings)
        self.logger.info("   Windows: %d/%d successful", result.successful_windows, result.total_windows)
        
        self.logger.info("\n   📊 Performance Metrics:")
        self.logger.info("      Overall F1: %.4f", result.overall_f1)
        self.logger.info("      Overall Precision: %.4f", result.overall_precision)
        self.logger.info("      Overall Recall: %.4f", result.overall_recall)
        self.logger.info("      Overall Accuracy: %.4f", result.overall_accuracy)
        
        self.logger.info("\n   📈 Per-Building F1 Statistics:")
        self.logger.info("      Mean: %.4f ± %.4f", result.mean_building_f1, result.std_building_f1)
        self.logger.info("      Median: %.4f", result.median_building_f1)
        self.logger.info("      Range: [%.4f, %.4f]", result.min_building_f1, result.max_building_f1)
        
        self.logger.info("\n   🔢 Confusion Matrix Totals:")
        self.logger.info("      TP: %d | FP: %d", result.total_tp, result.total_fp)
        self.logger.info("      FN: %d | TN: %d", result.total_fn, result.total_tn)
        
        self._log_json('model_complete', asdict(result))
    
    # ========================================================================
    # BUILDING LEVEL LOGGING
    # ========================================================================
    
    def building_start(self, building_id: int, num_windows: int, anomaly_ratio: float):
        """Log building processing start"""
        self.current_building = building_id
        self.logger.debug(
            "   🏢 Building %d: %d windows, %.2f%% anomaly rate",
            building_id, num_windows, anomaly_ratio * 100
        )
    
    def building_complete(self, result: BuildingLogEntry):
        """Log building completion"""
        status = "✓" if result.successful_windows > 0 else "✗"
        self.logger.debug(
            "   %s Building %d: F1=%.4f, Windows=%d/%d, Time=%.2fs",
            status, result.building_id, result.mean_f1,
            result.successful_windows, result.num_windows,
            result.total_inference_time
        )
        
        self._log_json('building_complete', asdict(result))
    
    # ========================================================================
    # WINDOW LEVEL LOGGING
    # ========================================================================
    
    def window_result(self, result: WindowLogEntry):
        """Log window prediction result"""
        if result.success:
            self.logger.debug(
                "      Window %d: F1=%.4f, TP=%d, FP=%d, FN=%d, Time=%.2fs",
                result.window_index, result.f1_score,
                result.tp, result.fp, result.fn, result.inference_time_seconds
            )
        else:
            self.logger.warning(
                "      Window %d: FAILED - %s (retries=%d)",
                result.window_index, result.error_message, result.retry_count
            )
            self.errors.append({
                'type': 'window_failure',
                'building_id': result.building_id,
                'window_index': result.window_index,
                'error': result.error_message,
                'timestamp': datetime.now().isoformat()
            })
        
        self._log_json('window_result', asdict(result))
    
    # ========================================================================
    # ERROR LOGGING
    # ========================================================================
    
    def error(self, message: str, exception: Optional[Exception] = None, context: Optional[Dict] = None):
        """Log an error with context"""
        self.logger.error("❌ ERROR: %s", message)
        if exception:
            self.logger.error("   Exception: %s", str(exception))
            self.logger.debug("   Traceback:\n%s", traceback.format_exc())
        
        error_entry = {
            'type': 'general_error',
            'message': message,
            'exception': str(exception) if exception else None,
            'context': context,
            'timestamp': datetime.now().isoformat(),
            'model': self.current_model,
            'building': self.current_building
        }
        self.errors.append(error_entry)
        self._log_json('error', error_entry)
    
    def warning(self, message: str, context: Optional[Dict] = None):
        """Log a warning"""
        self.logger.warning("⚠️  %s", message)
        self._log_json('warning', {'message': message, 'context': context})
    
    # ========================================================================
    # RESULTS OUTPUT
    # ========================================================================
    
    def _save_all_results(self):
        """Save all collected results to files"""
        # Save model results to JSON
        results_json = self.run_dir / f"{self.run_id}_results.json"
        with open(results_json, 'w') as f:
            json.dump([asdict(r) for r in self.model_results], f, indent=2, default=str)
        self.logger.info("✓ Results saved to: %s", results_json)
        
        # Save model comparison CSV
        if self.model_results:
            comparison_data = []
            for r in self.model_results:
                comparison_data.append({
                    'model': r.model_name,
                    'feature_mode': r.feature_mode,
                    'size_gb': r.model_size_gb,
                    'size_category': r.model_size_category,
                    'is_reasoning': r.is_reasoning_model,
                    'buildings_tested': r.total_buildings,
                    'buildings_success': r.successful_buildings,
                    'windows_tested': r.total_windows,
                    'windows_success': r.successful_windows,
                    'overall_f1': r.overall_f1,
                    'overall_precision': r.overall_precision,
                    'overall_recall': r.overall_recall,
                    'overall_accuracy': r.overall_accuracy,
                    'mean_f1': r.mean_building_f1,
                    'std_f1': r.std_building_f1,
                    'median_f1': r.median_building_f1,
                    'min_f1': r.min_building_f1,
                    'max_f1': r.max_building_f1,
                    'total_tp': r.total_tp,
                    'total_fp': r.total_fp,
                    'total_tn': r.total_tn,
                    'total_fn': r.total_fn,
                    'duration_seconds': r.total_duration_seconds
                })
            
            df = pd.DataFrame(comparison_data)
            csv_file = self.run_dir / f"{self.run_id}_comparison.csv"
            df.to_csv(csv_file, index=False)
            self.logger.info("✓ Comparison CSV saved to: %s", csv_file)
        
        # Save errors log
        if self.errors:
            errors_file = self.run_dir / f"{self.run_id}_errors.json"
            with open(errors_file, 'w') as f:
                json.dump(self.errors, f, indent=2)
            self.logger.info("✓ Errors log saved to: %s", errors_file)
    
    def get_run_directory(self) -> Path:
        """Get the run-specific output directory"""
        return self.run_dir
    
    def get_current_summary(self) -> Dict:
        """Get current summary of results so far"""
        if not self.model_results:
            return {'status': 'no_results'}
        
        f1_scores = [r.overall_f1 for r in self.model_results]
        return {
            'models_tested': len(self.model_results),
            'mean_f1': np.mean(f1_scores),
            'best_f1': max(f1_scores),
            'best_model': self.model_results[np.argmax(f1_scores)].model_name,
            'total_errors': len(self.errors)
        }


if __name__ == "__main__":
    # Test the logger
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = ExperimentLogger(
            experiment_name="test_experiment",
            output_dir=Path(tmpdir)
        )
        
        # Test logging
        logger.experiment_start({'models': ['test1', 'test2'], 'buildings': 10})
        logger.model_start('test_model', {'size_gb': 4.7, 'is_reasoning': False}, 'no_features', 10)
        logger.building_start(1, 5, 0.05)
        
        # Test window result
        window = WindowLogEntry(
            building_id=1, window_index=1,
            timestamp_start="2024-01-01", timestamp_end="2024-01-02",
            true_labels=[0]*23 + [1], true_anomaly_count=1, true_anomaly_ratio=0.04,
            predictions=[0]*24, predicted_anomaly_count=0,
            f1_score=0.0, precision=0.0, recall=0.0, accuracy=0.96,
            tp=0, fp=0, tn=23, fn=1,
            inference_time_seconds=1.5, success=True
        )
        logger.window_result(window)
        
        logger.error("Test error", ValueError("test exception"))
        logger.experiment_end({'status': 'complete'})
        
        print(f"\n✓ Test logs written to: {logger.run_dir}")
        print(f"Files: {list(logger.run_dir.iterdir())}")

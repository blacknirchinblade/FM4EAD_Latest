"""
Enhanced Experiment Logger with Comprehensive Structured Logging
================================================================

Provides detailed logging for:
1. Window-level predictions and metrics
2. Building-level aggregated results
3. LLM interaction details (prompts + responses)
4. Error tracking and retry attempts
5. Experiment-wide statistics

All logs are saved in JSONL format for easy parsing and analysis.
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, asdict, field
import numpy as np


@dataclass
class WindowLog:
    """Log entry for a single window prediction"""
    # Identification
    building_id: int
    window_index: int
    timestamp_start: str
    timestamp_end: str
    
    # Window metadata
    window_size_hours: int
    total_points: int
    
    # Individual timestamps for each data point
    timestamps: List[str] = field(default_factory=list)
    
    # True labels
    true_labels: List[int] = field(default_factory=list)
    true_anomaly_count: int = 0
    true_anomaly_ratio: float = 0.0
    
    # Prediction
    predictions: Optional[List[int]] = None
    predicted_anomaly_count: int = 0
    predicted_anomaly_ratio: float = 0.0
    
    # Metrics
    f1_score: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    accuracy: float = 0.0
    
    # Advanced metrics (AUC, VUS, Range-based)
    auc_pr: float = 0.0
    auc_roc: float = 0.0
    vus_pr: float = 0.0
    vus_roc: float = 0.0
    range_precision: float = 0.0
    range_recall: float = 0.0
    range_f_score: float = 0.0
    
    # Processing metadata
    processing_time_seconds: float = 0.0
    llm_model: str = ""
    was_skipped: bool = False  # True if window had no anomalies and was passed through
    skip_reason: str = ""  # "no_anomalies" or empty
    normal_sample: bool = False  # Window without labeled anomalies, sent to measure false alarms
    
    # Prompt configuration
    prompt_technique: str = ""
    prompt_profile: str = "standard"
    thinking_mode: str = "default"
    num_few_shot: int = 0
    feature_categories: List[str] = field(default_factory=list)
    
    # Explanation tracking (for explanation prompt technique)
    explanation_needed: bool = True
    explanations: List[Any] = field(default_factory=list)
    
    # Response alignment tracking
    response_aligned: bool = True  # True if LLM returned expected length
    expected_length: int = 0
    received_length: int = 0
    
    # Token usage (if applicable)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    
    # Status
    success: bool = True
    error_message: str = ""
    retry_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)


@dataclass
class BuildingLog:
    """Log entry for aggregated building-level results"""
    # Identification
    building_id: int
    model_name: str
    feature_mode: str
    window_size_hours: int
    
    # Prompt configuration
    prompt_technique: str = ""
    prompt_profile: str = "standard"
    thinking_mode: str = "default"
    num_few_shot: int = 0
    reasoning_variant: str = ""
    feature_categories: List[str] = field(default_factory=list)
    
    # Windows processed
    total_windows: int = 0
    windows_processed: int = 0
    windows_skipped: int = 0
    windows_misaligned: int = 0  # NEW: Track misaligned windows
    skip_reason_counts: Dict[str, int] = field(default_factory=dict)
    
    # False alarms on sampled windows without labeled anomalies. Kept apart from the
    # metrics below, which score unsampled and sampled normal windows as all normal.
    normal_windows_total: int = 0
    normal_windows_tested: int = 0  # Answered and readable
    normal_windows_flagged: int = 0  # Tested windows with at least one false alarm
    normal_false_positives: int = 0  # Points flagged in tested windows
    false_alarm_rate: Optional[float] = None  # Flagged / tested windows
    estimated_precision: Optional[float] = None  # Sample scaled to every normal window
    estimated_f1: Optional[float] = None

    # Aggregated metrics (overall including skipped)
    overall_f1: float = 0.0
    overall_precision: float = 0.0
    overall_recall: float = 0.0
    overall_accuracy: float = 0.0
    
    # LLM-processed only metrics (excluding skipped windows)
    llm_processed_f1: float = 0.0
    llm_processed_precision: float = 0.0
    llm_processed_recall: float = 0.0
    llm_processed_accuracy: float = 0.0
    
    # Advanced metrics - OVERALL (includes skipped windows with all zeros)
    # WARNING: These are inflated because skipped windows add correct negatives
    overall_auc_pr: float = 0.0
    overall_auc_roc: float = 0.0
    overall_vus_pr: float = 0.0
    overall_vus_roc: float = 0.0
    overall_range_precision: float = 0.0
    overall_range_recall: float = 0.0
    overall_range_f_score: float = 0.0
    overall_range_auc_pr: float = 0.0
    overall_range_auc_roc: float = 0.0
    overall_event_recall: float = 0.0
    overall_event_f1: float = 0.0
    overall_affiliation_f1: float = 0.0
    overall_mcc: float = 0.0
    
    # Advanced metrics - LLM-PROCESSED ONLY (fair comparison, excludes skipped windows)
    llm_processed_auc_pr: float = 0.0
    llm_processed_auc_roc: float = 0.0
    llm_processed_vus_pr: float = 0.0
    llm_processed_vus_roc: float = 0.0
    llm_processed_range_precision: float = 0.0
    llm_processed_range_recall: float = 0.0
    llm_processed_range_f_score: float = 0.0
    llm_processed_range_auc_pr: float = 0.0
    llm_processed_range_auc_roc: float = 0.0
    llm_processed_event_recall: float = 0.0
    llm_processed_event_f1: float = 0.0
    llm_processed_affiliation_f1: float = 0.0
    llm_processed_mcc: float = 0.0
    
    # Per-window average metrics
    avg_windowed_f1: float = 0.0
    avg_windowed_f1_weighted: float = 0.0
    avg_window_f1_processed: float = 0.0
    avg_window_f1_all: float = 0.0
    avg_window_precision: float = 0.0
    avg_window_recall: float = 0.0
    avg_window_accuracy: float = 0.0
    
    # Confusion matrix totals
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0
    
    # Processing statistics
    total_processing_time: float = 0.0
    avg_time_per_window: float = 0.0
    total_llm_calls: int = 0
    
    # Token usage totals
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    
    # Error statistics
    total_errors: int = 0
    total_retries: int = 0
    
    # Alignment tracking
    windows_aligned: int = 0
    windows_misaligned: int = 0
    
    # Explanation tracking
    explanation_needed: bool = True
    total_explanations: int = 0
    
    # Timestamp
    completed_at: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)


@dataclass
class LLMInteractionLog:
    """Log entry for LLM input/output interaction"""
    # Identification
    building_id: int
    window_index: int
    model_name: str
    timestamp: str
    
    # Input
    full_prompt: str
    prompt_tokens: int
    
    # Output
    raw_response: str
    completion_tokens: int
    total_tokens: int
    
    # Processing
    inference_time: float
    parsing_success: bool
    thinking: str = ""  # Reasoning text returned separately by the model
    parsed_predictions: Optional[List[int]] = None
    
    # Error handling
    error_occurred: bool = False
    error_message: str = ""
    retry_attempt: int = 0
    temperature: float = 0.0
    attempts: List[Dict[str, Any]] = field(default_factory=list)  # Rejected ones, with the reason and full text
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)


@dataclass
class MisalignmentLog:
    """Log entry for tracking response misalignments"""
    # Identification
    building_id: int
    window_index: int
    model_name: str
    timestamp: str
    
    # Misalignment details
    prompt_technique: str = ""
    feature_categories: List[str] = field(default_factory=list)
    expected_length: int = 0
    received_length: int = 0
    difference: int = 0  # received - expected (positive = too many, negative = too few)
    
    # Raw data
    full_prompt: str = ""
    raw_response: str = ""
    
    # Retry info
    retry_attempted: bool = False
    retry_successful: bool = False
    retry_error_feedback: str = ""
    
    # How it was handled
    filled_with_zeros: bool = False
    metrics_set_to_zero: bool = True  # All metrics set to 0 for misaligned windows
    
    # Parsing details
    parsing_error: str = ""
    parsing_strategy_used: str = ""
    
    # Response info
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    inference_time: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)


class EnhancedExperimentLogger:
    """
    Comprehensive experiment logger with structured JSONL outputs
    """
    
    def __init__(self, experiment_name: str, base_dir: Path, logger: Optional[logging.Logger] = None):
        """
        Initialize enhanced logger
        
        Args:
            experiment_name: Name of the experiment (e.g., 'single_building_test_20260108_120000')
            base_dir: Base directory for all logs
            logger: Optional Python logger for console/file output
        """
        self.experiment_name = experiment_name
        self.base_dir = Path(base_dir)
        self.logger = logger or logging.getLogger(__name__)
        
        # Create experiment directory
        self.experiment_dir = self.base_dir / experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Define log file paths
        self.main_log_path = self.experiment_dir / "main.log"
        self.window_log_path = self.experiment_dir / "window_predictions.jsonl"
        self.building_log_path = self.experiment_dir / "building_summaries.jsonl"
        self.llm_log_path = self.experiment_dir / "llm_interactions.jsonl"
        self.error_log_path = self.experiment_dir / "errors_and_retries.log"
        self.config_path = self.experiment_dir / "experiment_config.json"
        self.misalignment_log_path = self.experiment_dir / "misalignment_tracking.jsonl"
        
        # NEW: Human-readable window-by-window log showing LLM usage
        self.window_detail_log_path = self.experiment_dir / "window_details_readable.log"
        
        # Initialize log files
        self._initialize_log_files()
        
        # Stats tracking
        self.stats = {
            'windows_logged': 0,
            'buildings_logged': 0,
            'llm_interactions_logged': 0,
            'errors_logged': 0,
            'misalignments_logged': 0
        }
        
        self.logger.info(f"Enhanced logger initialized: {self.experiment_dir}")
    
    def _initialize_log_files(self):
        """Create/clear all log files"""
        # JSONL files (append mode for streaming)
        for path in [self.window_log_path, self.building_log_path, self.llm_log_path]:
            path.write_text("")  # Create/clear file
        
        # Text log files
        self.error_log_path.write_text("")
        
        # Human-readable window details log with header
        header = """
================================================================================
                    WINDOW-BY-WINDOW PROCESSING LOG
================================================================================
This log shows each window processed with clear indication of:
- Whether LLM was queried (anomalies present) or skipped (no anomalies)
- Time range of the window
- Input features used (if LLM queried)
- LLM output (if LLM queried)
================================================================================

"""
        self.window_detail_log_path.write_text(header)
        
        self.logger.info(f"Log files initialized in: {self.experiment_dir}")
    
    def save_config(self, config: Dict[str, Any]):
        """Save experiment configuration"""
        with open(self.config_path, 'w') as f:
            json.dump(config, f, indent=2, default=str)
        self.logger.info(f"Configuration saved: {self.config_path}")
    
    def log_window(self, window_log: WindowLog):
        """Log a single window's predictions and metrics"""
        with open(self.window_log_path, 'a') as f:
            f.write(json.dumps(window_log.to_dict(), default=str) + '\n')
        
        self.stats['windows_logged'] += 1
        
        # Log to console for LLM-processed windows (no F1 at window level)
        if not window_log.was_skipped:
            self.logger.info(
                f"Window {window_log.window_index} | Building {window_log.building_id} | "
                f"True Anomalies: {window_log.true_anomaly_count}/{window_log.total_points} | "
                f"Predicted: {window_log.predicted_anomaly_count} | "
                f"Time: {window_log.processing_time_seconds:.2f}s"
            )
    
    def log_building(self, building_log: BuildingLog):
        """Log aggregated building results"""
        with open(self.building_log_path, 'a') as f:
            f.write(json.dumps(building_log.to_dict(), default=str) + '\n')
        
        self.stats['buildings_logged'] += 1
        
        # Log summary to console
        self.logger.info("="*80)
        self.logger.info(f"BUILDING {building_log.building_id} COMPLETED")
        self.logger.info("="*80)
        self.logger.info(f"  Windows processed: {building_log.windows_processed}/{building_log.total_windows}")
        self.logger.info(f"  Windows skipped: {building_log.windows_skipped}")
        self.logger.info(f"  Windows misaligned: {building_log.windows_misaligned}")
        self.logger.info(f"  Overall F1 Score: {building_log.overall_f1:.4f}")
        self.logger.info(f"  Overall Precision: {building_log.overall_precision:.4f}")
        self.logger.info(f"  Overall Recall: {building_log.overall_recall:.4f}")
        self.logger.info(f"  Overall Accuracy: {building_log.overall_accuracy:.4f}")
        self.logger.info(f"  Total processing time: {building_log.total_processing_time:.2f}s")
        self.logger.info(f"  Avg time per window: {building_log.avg_time_per_window:.2f}s")
        self.logger.info(f"  Total tokens: {building_log.total_tokens:,}")
        self.logger.info("="*80)
    
    def log_llm_interaction(self, llm_log: LLMInteractionLog):
        """Log LLM prompt and response"""
        with open(self.llm_log_path, 'a') as f:
            f.write(json.dumps(llm_log.to_dict(), default=str) + '\n')
        
        self.stats['llm_interactions_logged'] += 1
    
    def log_misalignment(self, misalignment_log: MisalignmentLog):
        """Log response misalignment details"""
        with open(self.misalignment_log_path, 'a') as f:
            f.write(json.dumps(misalignment_log.to_dict(), default=str) + '\n')
        
        self.stats['misalignments_logged'] += 1
        
        # Log to console
        self.logger.warning(
            f" MISALIGNMENT: Building {misalignment_log.building_id} | "
            f"Window {misalignment_log.window_index} | "
            f"Expected {misalignment_log.expected_length} predictions, got {misalignment_log.received_length} | "
            f"Model: {misalignment_log.model_name}"
        )
    
    def log_window_detail(self, 
                          building_id: int,
                          window_index: int,
                          window_start: str,
                          window_end: str,
                          true_anomaly_count: int,
                          total_points: int,
                          llm_needed: bool,
                          feature_mode: str = "",
                          feature_categories: List[str] = None,
                          prompt_technique: str = "",
                          num_few_shot: int = 0,
                          reasoning_variant: str = "",
                          llm_input: str = "",
                          llm_output: str = "",
                          predicted_anomaly_count: int = 0,
                          processing_time: float = 0.0,
                          response_aligned: bool = True,
                          expected_length: int = 0,
                          received_length: int = 0,
                          retry_count: int = 0):
        """
        Log human-readable window details showing LLM usage clearly.
        
        Creates an easy-to-read log entry for each window showing:
        - If LLM was needed (anomalies present) with FULL input/output
        - If LLM was NOT needed (no anomalies) with just the time range
        - Prompt technique, feature categories, alignment status
        """
        if feature_categories is None:
            feature_categories = []
            
        with open(self.window_detail_log_path, 'a') as f:
            f.write(f"\n{'─'*100}\n")
            f.write(f"WINDOW {window_index} | Building {building_id}\n")
            f.write(f"{'─'*100}\n")
            f.write(f"Time Range: {window_start} → {window_end}\n")
            f.write(f"Total Points: {total_points}\n")
            f.write(f"True Anomalies: {true_anomaly_count} ({100*true_anomaly_count/total_points:.1f}%)\n")
            
            if llm_needed:
                f.write(f"\n┌{'─'*98}┐\n")
                f.write(f"│ {'LLM NEEDED: YES - Anomalies detected in true labels':<96} │\n")
                f.write(f"└{'─'*98}┘\n\n")
                
                # Prompt configuration details
                f.write(f"=== PROMPT CONFIGURATION ===\n")
                f.write(f"  Prompt Technique: {prompt_technique}\n")
                f.write(f"  Feature Mode: {feature_mode}\n")
                f.write(f"  Feature Categories: {', '.join(feature_categories) if feature_categories else 'none'}\n")
                f.write(f"  Few-Shot Examples: {num_few_shot}\n")
                if reasoning_variant:
                    f.write(f"  Reasoning Variant: {reasoning_variant}\n")
                f.write(f"  Processing Time: {processing_time:.2f}s\n")
                f.write(f"  Retry Count: {retry_count}\n")
                f.write(f"\n")
                
                # Response alignment status
                f.write(f"=== RESPONSE ALIGNMENT ===\n")
                if response_aligned:
                    f.write(f"   ALIGNED: Expected {expected_length} predictions, received {received_length}\n")
                else:
                    f.write(f"   MISALIGNED: Expected {expected_length} predictions, received {received_length}\n")
                f.write(f"  Predicted Anomalies: {predicted_anomaly_count}\n")
                f.write(f"\n")
                
                # FULL LLM Input (no truncation)
                f.write(f"{'='*100}\n")
                f.write(f"LLM INPUT (FULL PROMPT)\n")
                f.write(f"{'='*100}\n")
                if llm_input:
                    f.write(llm_input)
                    f.write(f"\n")
                f.write(f"{'='*100}\n")
                f.write(f"\n")
                
                # FULL LLM Output (no truncation)
                f.write(f"{'='*100}\n")
                f.write(f"LLM OUTPUT (FULL RESPONSE)\n")
                f.write(f"{'='*100}\n")
                if llm_output:
                    f.write(llm_output)
                    f.write(f"\n")
                f.write(f"{'='*100}\n")
            else:
                f.write(f"\n┌{'─'*98}┐\n")
                f.write(f"│ {'LLM NEEDED: NO - No anomalies in true labels':<96} │\n")
                f.write(f"│ {'Action: Predictions set to all 0 (same as true labels)':<96} │\n")
                f.write(f"└{'─'*98}┘\n")
            
            f.write(f"\n")
    
    def log_error(self, building_id: int, window_index: int, error_msg: str, 
                  retry_attempt: int = 0, context: Optional[Dict] = None):
        """Log an error with context"""
        timestamp = datetime.now().isoformat()
        
        with open(self.error_log_path, 'a') as f:
            f.write(f"\n{'='*80}\n")
            f.write(f"[{timestamp}] ERROR\n")
            f.write(f"Building: {building_id} | Window: {window_index} | Retry: {retry_attempt}\n")
            f.write(f"Error: {error_msg}\n")
            
            if context:
                f.write(f"Context: {json.dumps(context, indent=2, default=str)}\n")
            
            f.write(f"{'='*80}\n")
        
        self.stats['errors_logged'] += 1
        
        self.logger.error(f"Building {building_id}, Window {window_index}: {error_msg}")
    
    def get_stats(self) -> Dict[str, int]:
        """Get current logging statistics"""
        return self.stats.copy()
    
    def finalize(self):
        """Finalize logging and write summary"""
        summary_path = self.experiment_dir / "experiment_summary.json"
        
        summary = {
            'experiment_name': self.experiment_name,
            'experiment_dir': str(self.experiment_dir),
            'completed_at': datetime.now().isoformat(),
            'statistics': self.stats,
            'log_files': {
                'main_log': str(self.main_log_path),
                'window_predictions': str(self.window_log_path),
                'building_summaries': str(self.building_log_path),
                'llm_interactions': str(self.llm_log_path),
                'errors': str(self.error_log_path),
                'config': str(self.config_path)
            }
        }
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        self.logger.info(f"Experiment finalized. Summary saved: {summary_path}")
        self.logger.info(f"Statistics: {self.stats}")
    
    def export_predictions_csv(self) -> Path:
        """
        Export all window predictions to a single CSV file with individual timestamps.
        
        CSV columns:
        - timestamp: Individual hourly timestamp
        - building_id: Building identifier
        - window_index: Window number
        - true_label: Ground truth (0=normal, 1=anomaly)
        - predicted_label: Model prediction (0=normal, 1=anomaly)
        - was_skipped: Whether this window was skipped (smart selection)
        - window_size_hours: Size of the window in hours
        - f1_score: Window-level F1 score
        - precision: Window-level precision
        - recall: Window-level recall
        - accuracy: Window-level accuracy
        
        Returns:
            Path to the generated CSV file
        """
        import csv
        
        csv_path = self.experiment_dir / "predictions_detailed.csv"
        
        # Read all window logs
        rows = []
        with open(self.window_log_path, 'r') as f:
            for line in f:
                if line.strip():
                    window_data = json.loads(line)
                    
                    building_id = window_data['building_id']
                    window_index = window_data['window_index']
                    timestamps = window_data.get('timestamps', [])
                    true_labels = window_data.get('true_labels', [])
                    predictions = window_data.get('predictions', [])
                    was_skipped = window_data.get('was_skipped', False)
                    skip_reason = window_data.get('skip_reason', '')
                    window_size = window_data.get('window_size_hours', 0)
                    f1 = window_data.get('f1_score', 0)
                    precision = window_data.get('precision', 0)
                    recall = window_data.get('recall', 0)
                    accuracy = window_data.get('accuracy', 0)
                    llm_model = window_data.get('llm_model', '')
                    
                    # Generate timestamps if not present (fallback)
                    if not timestamps and true_labels:
                        from datetime import datetime as dt
                        from datetime import timedelta
                        start_ts = window_data.get('timestamp_start', '')
                        if start_ts:
                            try:
                                base = dt.fromisoformat(start_ts)
                                timestamps = [(base + timedelta(hours=i)).isoformat() for i in range(len(true_labels))]
                            except:
                                timestamps = [f"hour_{i}" for i in range(len(true_labels))]
                    
                    # Create a row for each timestamp
                    for i, ts in enumerate(timestamps):
                        true_label = true_labels[i] if i < len(true_labels) else 0
                        pred_label = predictions[i] if predictions and i < len(predictions) else 0
                        
                        rows.append({
                            'timestamp': ts,
                            'building_id': building_id,
                            'window_index': window_index,
                            'hour_in_window': i,
                            'true_label': true_label,
                            'predicted_label': pred_label,
                            'correct': 1 if true_label == pred_label else 0,
                            'was_skipped': 1 if was_skipped else 0,
                            'skip_reason': skip_reason,
                            'window_size_hours': window_size,
                            'window_f1_score': f1,
                            'window_precision': precision,
                            'window_recall': recall,
                            'window_accuracy': accuracy,
                            'llm_model': llm_model
                        })
        
        # Write CSV
        if rows:
            fieldnames = [
                'timestamp', 'building_id', 'window_index', 'hour_in_window',
                'true_label', 'predicted_label', 'correct', 'was_skipped', 'skip_reason',
                'window_size_hours', 'window_f1_score', 'window_precision', 
                'window_recall', 'window_accuracy', 'llm_model'
            ]
            
            with open(csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            
            self.logger.info(f"CSV exported: {csv_path} ({len(rows)} rows)")
        else:
            self.logger.warning("No data to export to CSV")
        
        return csv_path
    
    def export_window_analysis_csv(self) -> Path:
        """
        Export window-level analysis for qualitative analysis and charts.
        
        CSV includes per-window metrics, prompt configuration, alignment status.
        Useful for bar charts and model comparisons.
        """
        import csv
        
        csv_path = self.experiment_dir / "window_analysis.csv"
        
        rows = []
        with open(self.window_log_path, 'r') as f:
            for line in f:
                if line.strip():
                    w = json.loads(line)
                    
                    rows.append({
                        'building_id': w.get('building_id'),
                        'window_index': w.get('window_index'),
                        'timestamp_start': w.get('timestamp_start'),
                        'timestamp_end': w.get('timestamp_end'),
                        'window_size_hours': w.get('window_size_hours'),
                        'total_points': w.get('total_points'),
                        'true_anomaly_count': w.get('true_anomaly_count'),
                        'true_anomaly_ratio': w.get('true_anomaly_ratio'),
                        'predicted_anomaly_count': w.get('predicted_anomaly_count'),
                        'predicted_anomaly_ratio': w.get('predicted_anomaly_ratio'),
                        'f1_score': w.get('f1_score'),
                        'precision': w.get('precision'),
                        'recall': w.get('recall'),
                        'accuracy': w.get('accuracy'),
                        # Advanced metrics (NEW v2.2)
                        'auc_pr': w.get('auc_pr', 0),
                        'auc_roc': w.get('auc_roc', 0),
                        'vus_pr': w.get('vus_pr', 0),
                        'vus_roc': w.get('vus_roc', 0),
                        'range_precision': w.get('range_precision', 0),
                        'range_recall': w.get('range_recall', 0),
                        'range_f_score': w.get('range_f_score', 0),
                        'was_skipped': 1 if w.get('was_skipped') else 0,
                        'skip_reason': w.get('skip_reason', ''),
                        'prompt_technique': w.get('prompt_technique', ''),
                        'num_few_shot': w.get('num_few_shot', 0),
                        'feature_categories': ','.join(w.get('feature_categories', [])),
                        'response_aligned': 1 if w.get('response_aligned', True) else 0,
                        'expected_length': w.get('expected_length', 0),
                        'received_length': w.get('received_length', 0),
                        'processing_time_seconds': w.get('processing_time_seconds'),
                        'prompt_tokens': w.get('prompt_tokens', 0),
                        'completion_tokens': w.get('completion_tokens', 0),
                        'total_tokens': w.get('total_tokens', 0),
                        'retry_count': w.get('retry_count', 0),
                        'success': 1 if w.get('success', True) else 0,
                        'llm_model': w.get('llm_model', ''),
                    })
        
        if rows:
            fieldnames = list(rows[0].keys())
            with open(csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            
            self.logger.info(f"Window analysis CSV exported: {csv_path} ({len(rows)} rows)")
        
        return csv_path
    
    def export_model_comparison_json(self) -> Path:
        """
        Export model comparison data for bar charts and paper figures.
        
        JSON structure suitable for plotting:
        - Metrics by model
        - Metrics by prompt technique
        - Metrics by window size
        """
        json_path = self.experiment_dir / "model_comparison.json"
        
        # Aggregate building logs
        buildings = []
        with open(self.building_log_path, 'r') as f:
            for line in f:
                if line.strip():
                    buildings.append(json.loads(line))
        
        if not buildings:
            self.logger.warning("No building data for model comparison")
            return json_path
        
        comparison = {
            'experiment_name': self.experiment_name,
            'generated_at': datetime.now().isoformat(),
            'num_buildings': len(buildings),
            
            # Aggregated metrics (for bar charts)
            'metrics_summary': {
                'f1_scores': [b['overall_f1'] for b in buildings],
                'precision_scores': [b['overall_precision'] for b in buildings],
                'recall_scores': [b['overall_recall'] for b in buildings],
                'accuracy_scores': [b['overall_accuracy'] for b in buildings],
                'range_precision_scores': [b.get('overall_range_precision', 0) for b in buildings],
                'range_recall_scores': [b.get('overall_range_recall', 0) for b in buildings],
                'range_f_scores': [b.get('overall_range_f_score', 0) for b in buildings],
                'llm_processed_range_precision_scores': [b.get('llm_processed_range_precision', 0) for b in buildings],
                'llm_processed_range_recall_scores': [b.get('llm_processed_range_recall', 0) for b in buildings],
                'llm_processed_range_f_scores': [b.get('llm_processed_range_f_score', 0) for b in buildings],
                'auc_pr_scores': [b.get('overall_auc_pr', 0) for b in buildings],
                'auc_roc_scores': [b.get('overall_auc_roc', 0) for b in buildings],
            },
            
            # Per-building details
            'per_building': buildings,
            
            # Aggregate statistics
            'aggregate': {
                'mean_f1': np.mean([b['overall_f1'] for b in buildings]),
                'std_f1': np.std([b['overall_f1'] for b in buildings]),
                'mean_precision': np.mean([b['overall_precision'] for b in buildings]),
                'std_precision': np.std([b['overall_precision'] for b in buildings]),
                'mean_recall': np.mean([b['overall_recall'] for b in buildings]),
                'std_recall': np.std([b['overall_recall'] for b in buildings]),
                'mean_accuracy': np.mean([b['overall_accuracy'] for b in buildings]),
                'std_accuracy': np.std([b['overall_accuracy'] for b in buildings]),
                'mean_range_precision': np.mean([b.get('overall_range_precision', 0) for b in buildings]),
                'std_range_precision': np.std([b.get('overall_range_precision', 0) for b in buildings]),
                'mean_range_recall': np.mean([b.get('overall_range_recall', 0) for b in buildings]),
                'std_range_recall': np.std([b.get('overall_range_recall', 0) for b in buildings]),
                'mean_range_f_score': np.mean([b.get('overall_range_f_score', 0) for b in buildings]),
                'std_range_f_score': np.std([b.get('overall_range_f_score', 0) for b in buildings]),
                'mean_llm_processed_range_precision': np.mean([b.get('llm_processed_range_precision', 0) for b in buildings]),
                'std_llm_processed_range_precision': np.std([b.get('llm_processed_range_precision', 0) for b in buildings]),
                'mean_llm_processed_range_recall': np.mean([b.get('llm_processed_range_recall', 0) for b in buildings]),
                'std_llm_processed_range_recall': np.std([b.get('llm_processed_range_recall', 0) for b in buildings]),
                'mean_llm_processed_range_f_score': np.mean([b.get('llm_processed_range_f_score', 0) for b in buildings]),
                'std_llm_processed_range_f_score': np.std([b.get('llm_processed_range_f_score', 0) for b in buildings]),
                'total_windows': sum(b['total_windows'] for b in buildings),
                'total_llm_calls': sum(b.get('total_llm_calls', 0) for b in buildings),
                'total_tokens': sum(b.get('total_tokens', 0) for b in buildings),
                'windows_aligned': sum(b.get('windows_aligned', 0) for b in buildings),
                'windows_misaligned': sum(b.get('windows_misaligned', 0) for b in buildings),
            }
        }
        
        with open(json_path, 'w') as f:
            json.dump(comparison, f, indent=2, default=float)
        
        self.logger.info(f"Model comparison JSON exported: {json_path}")
        
        return json_path
    
    def export_alignment_report(self) -> Path:
        """
        Export detailed alignment report showing response quality.
        
        Useful for analyzing LLM response reliability.
        """
        report_path = self.experiment_dir / "alignment_report.json"
        
        aligned = []
        misaligned = []
        
        with open(self.window_log_path, 'r') as f:
            for line in f:
                if line.strip():
                    w = json.loads(line)
                    if w.get('was_skipped'):
                        continue
                    
                    entry = {
                        'building_id': w.get('building_id'),
                        'window_index': w.get('window_index'),
                        'expected': w.get('expected_length', w.get('total_points', 0)),
                        'received': w.get('received_length', len(w.get('predictions', []))),
                        'retry_count': w.get('retry_count', 0),
                    }
                    
                    if w.get('response_aligned', True):
                        aligned.append(entry)
                    else:
                        misaligned.append(entry)
        
        report = {
            'experiment_name': self.experiment_name,
            'generated_at': datetime.now().isoformat(),
            'summary': {
                'total_llm_calls': len(aligned) + len(misaligned),
                'aligned_count': len(aligned),
                'misaligned_count': len(misaligned),
                'alignment_rate': len(aligned) / max(1, len(aligned) + len(misaligned)),
            },
            'aligned_windows': aligned,
            'misaligned_windows': misaligned,
        }
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.logger.info(f"Alignment report exported: {report_path}")
        
        return report_path

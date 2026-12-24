"""
Results Exporter Module
=======================

Generates comprehensive CSV and summary files from experiment results.
Provides publication-ready tables and analysis outputs.

Usage:
    from energy_anomaly_detection.utils.results_exporter import ResultsExporter
    
    exporter = ResultsExporter(results_dir)
    exporter.export_model_comparison()
    exporter.export_feature_ablation()
    exporter.export_all()
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import json
import csv
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np


class ResultsExporter:
    """Export experiment results to various CSV formats for analysis."""
    
    def __init__(self, results_dir: Path, logger: Optional[logging.Logger] = None):
        self.results_dir = Path(results_dir)
        self.logger = logger or logging.getLogger(__name__)
        self.exports_dir = self.results_dir / "exports"
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        
    def load_building_summaries(self) -> List[Dict]:
        """Load all building summary logs from JSONL files."""
        summaries = []
        jsonl_files = list(self.results_dir.rglob("building_summaries.jsonl"))
        
        for jsonl_file in jsonl_files:
            with open(jsonl_file, 'r') as f:
                for line in f:
                    if line.strip():
                        summaries.append(json.loads(line))
        
        self.logger.info(f"Loaded {len(summaries)} building summaries")
        return summaries
    
    def load_window_predictions(self) -> List[Dict]:
        """Load all window prediction logs from JSONL files."""
        predictions = []
        jsonl_files = list(self.results_dir.rglob("window_predictions.jsonl"))
        
        for jsonl_file in jsonl_files:
            with open(jsonl_file, 'r') as f:
                for line in f:
                    if line.strip():
                        predictions.append(json.loads(line))
        
        self.logger.info(f"Loaded {len(predictions)} window predictions")
        return predictions
    
    def export_model_comparison(self, output_file: Optional[str] = None) -> pd.DataFrame:
        """
        Export model comparison summary CSV.
        
        Aggregates results across all buildings for each model.
        """
        summaries = self.load_building_summaries()
        if not summaries:
            self.logger.warning("No building summaries found")
            return pd.DataFrame()
        
        df = pd.DataFrame(summaries)
        
        # Define aggregation with safe column handling
        agg_dict = {
            'building_id': 'nunique',
            'total_windows': 'sum',
            'windows_processed': 'sum',
            'windows_skipped': 'sum',
            'windows_misaligned': 'sum',
            'overall_f1': 'mean',
            'overall_precision': 'mean',
            'overall_recall': 'mean',
            'overall_accuracy': 'mean',
            'total_processing_time': 'sum',
            'total_tokens': 'sum',
            'total_retries': 'sum',
            'total_errors': 'sum'
        }
        
        # Add range metrics if available
        for col in ['overall_range_precision', 'overall_range_recall', 'overall_range_f_score']:
            if col in df.columns:
                agg_dict[col] = 'mean'
        
        model_stats = df.groupby('model_name').agg(agg_dict).reset_index()
        
        # Build column names dynamically
        base_cols = [
            'model_name', 'total_buildings', 'total_windows', 
            'windows_processed', 'windows_skipped', 'windows_misaligned',
            'avg_f1', 'avg_precision', 'avg_recall', 'avg_accuracy',
            'total_time_seconds', 'total_tokens', 'total_retries', 'total_errors'
        ]
        
        # Add range metric column names if present
        extra_cols = []
        if 'overall_range_precision' in df.columns:
            extra_cols.append('avg_range_precision')
        if 'overall_range_recall' in df.columns:
            extra_cols.append('avg_range_recall')
        if 'overall_range_f_score' in df.columns:
            extra_cols.append('avg_range_f_score')
        
        model_stats.columns = base_cols + extra_cols
        
        # Calculate adjusted F1 score (accounts for class imbalance)
        # adjusted_f1 = 2 * (precision * recall) / (precision + recall) * (1 - class_imbalance_penalty)
        if 'avg_precision' in model_stats.columns and 'avg_recall' in model_stats.columns:
            # Standard F1 already calculated, add adjusted version
            model_stats['adjusted_f1'] = model_stats.apply(
                lambda row: self._calculate_adjusted_f1(
                    row['avg_precision'], row['avg_recall'], 
                    row.get('total_windows', 1), row.get('windows_processed', 1)
                ), axis=1
            ).round(4)
        
        model_stats['avg_time_per_window'] = (
            model_stats['total_time_seconds'] / model_stats['windows_processed']
        ).round(3)
        model_stats['misalignment_rate'] = (
            model_stats['windows_misaligned'] / model_stats['total_windows'] * 100
        ).round(2)
        model_stats['retry_rate'] = (
            model_stats['total_retries'] / model_stats['windows_processed'] * 100
        ).round(2)
        
        model_stats = model_stats.round(4)
        model_stats = model_stats.sort_values('avg_f1', ascending=False)
        
        output_path = output_file or (self.exports_dir / "model_comparison_summary.csv")
        model_stats.to_csv(output_path, index=False)
        self.logger.info(f"Exported model comparison to {output_path}")
        
        return model_stats
    
    def export_feature_ablation(self, output_file: Optional[str] = None) -> pd.DataFrame:
        """
        Export feature ablation results CSV.
        
        Compares performance across different feature configurations.
        """
        summaries = self.load_building_summaries()
        if not summaries:
            return pd.DataFrame()
        
        df = pd.DataFrame(summaries)
        
        if 'feature_mode' not in df.columns:
            self.logger.warning("No feature_mode column found in summaries")
            return pd.DataFrame()
        
        ablation_stats = df.groupby(['feature_mode', 'model_name']).agg({
            'overall_f1': 'mean',
            'overall_precision': 'mean',
            'overall_recall': 'mean',
            'overall_accuracy': 'mean',
            'building_id': 'nunique'
        }).reset_index()
        
        ablation_stats.columns = [
            'feature_mode', 'model_name', 'avg_f1', 'avg_precision',
            'avg_recall', 'avg_accuracy', 'num_buildings'
        ]
        
        baseline_f1 = ablation_stats[ablation_stats['feature_mode'] == 'no_features'].set_index('model_name')['avg_f1']
        
        def calc_improvement(row):
            if row['feature_mode'] == 'no_features':
                return 0.0
            baseline = baseline_f1.get(row['model_name'], 0)
            if baseline > 0:
                return ((row['avg_f1'] - baseline) / baseline * 100)
            return 0.0
        
        ablation_stats['improvement_over_baseline'] = ablation_stats.apply(calc_improvement, axis=1).round(2)
        ablation_stats = ablation_stats.round(4)
        
        output_path = output_file or (self.exports_dir / "feature_ablation_results.csv")
        ablation_stats.to_csv(output_path, index=False)
        self.logger.info(f"Exported feature ablation to {output_path}")
        
        return ablation_stats
    
    def export_window_predictions_csv(self, output_file: Optional[str] = None) -> pd.DataFrame:
        """
        Export human-readable window predictions CSV.
        """
        predictions = self.load_window_predictions()
        if not predictions:
            return pd.DataFrame()
        
        rows = []
        for pred in predictions:
            true_labels = pred.get('true_labels', [])
            predictions_list = pred.get('predictions', [])
            
            rows.append({
                'building_id': pred.get('building_id'),
                'window_index': pred.get('window_index'),
                'timestamp_start': pred.get('timestamp_start'),
                'timestamp_end': pred.get('timestamp_end'),
                'window_size': pred.get('window_size_hours', len(true_labels)),
                'true_labels': ','.join(map(str, true_labels)),
                'predictions': ','.join(map(str, predictions_list)) if predictions_list else '',
                'true_anomaly_count': pred.get('true_anomaly_count', sum(true_labels)),
                'predicted_anomaly_count': pred.get('predicted_anomaly_count', 0),
                'f1_score': pred.get('f1_score', 0),
                'precision': pred.get('precision', 0),
                'recall': pred.get('recall', 0),
                'was_skipped': pred.get('was_skipped', False),
                'was_aligned': pred.get('response_aligned', True),
                'processing_time': pred.get('processing_time_seconds', 0),
                'model_name': pred.get('llm_model', '')
            })
        
        df = pd.DataFrame(rows)
        df = df.round(4)
        
        output_path = output_file or (self.exports_dir / "all_window_predictions.csv")
        df.to_csv(output_path, index=False)
        self.logger.info(f"Exported {len(df)} window predictions to {output_path}")
        
        return df
    
    def export_timestamp_predictions(self, output_file: Optional[str] = None) -> pd.DataFrame:
        """
        Export per-timestamp granular predictions CSV.
        
        Expands window predictions to individual timestamp level.
        """
        predictions = self.load_window_predictions()
        if not predictions:
            return pd.DataFrame()
        
        rows = []
        for pred in predictions:
            building_id = pred.get('building_id')
            timestamps = pred.get('timestamps', [])
            true_labels = pred.get('true_labels', [])
            predictions_list = pred.get('predictions', [])
            
            if not predictions_list:
                predictions_list = [0] * len(true_labels)
            
            for i, (ts, true_val) in enumerate(zip(timestamps, true_labels)):
                pred_val = predictions_list[i] if i < len(predictions_list) else 0
                
                if true_val == 1 and pred_val == 1:
                    error_type = 'TP'
                elif true_val == 0 and pred_val == 0:
                    error_type = 'TN'
                elif true_val == 0 and pred_val == 1:
                    error_type = 'FP'
                else:
                    error_type = 'FN'
                
                rows.append({
                    'building_id': building_id,
                    'timestamp': ts,
                    'true_label': true_val,
                    'predicted_label': pred_val,
                    'is_correct': true_val == pred_val,
                    'error_type': error_type
                })
        
        df = pd.DataFrame(rows)
        
        output_path = output_file or (self.exports_dir / "timestamp_predictions.csv")
        df.to_csv(output_path, index=False)
        self.logger.info(f"Exported {len(df)} timestamp predictions to {output_path}")
        
        return df
    
    def export_error_analysis(self, output_file: Optional[str] = None) -> pd.DataFrame:
        """
        Export error analysis CSV for debugging.
        """
        misalignment_files = list(self.results_dir.rglob("misalignment_tracking.jsonl"))
        
        errors = []
        for jsonl_file in misalignment_files:
            with open(jsonl_file, 'r') as f:
                for line in f:
                    if line.strip():
                        errors.append(json.loads(line))
        
        if not errors:
            self.logger.info("No misalignment errors found")
            return pd.DataFrame()
        
        rows = []
        for err in errors:
            rows.append({
                'building_id': err.get('building_id'),
                'window_index': err.get('window_index'),
                'model_name': err.get('model_name'),
                'error_type': 'alignment',
                'expected_length': err.get('expected_length'),
                'received_length': err.get('received_length'),
                'difference': err.get('difference'),
                'retry_attempted': err.get('retry_attempted', False),
                'retry_successful': err.get('retry_successful', False),
                'parsing_error': err.get('parsing_error', ''),
                'parsing_strategy': err.get('parsing_strategy_used', ''),
                'response_preview': str(err.get('raw_response', ''))[:200]
            })
        
        df = pd.DataFrame(rows)
        
        output_path = output_file or (self.exports_dir / "error_analysis.csv")
        df.to_csv(output_path, index=False)
        self.logger.info(f"Exported {len(df)} error records to {output_path}")
        
        return df
    
    def export_building_performance(self, output_file: Optional[str] = None) -> pd.DataFrame:
        """
        Export building performance summary for identifying hard/easy cases.
        """
        summaries = self.load_building_summaries()
        if not summaries:
            return pd.DataFrame()
        
        df = pd.DataFrame(summaries)
        
        building_stats = df.groupby('building_id').agg({
            'total_windows': 'first',
            'overall_f1': ['mean', 'std', 'min', 'max'],
            'overall_precision': 'mean',
            'overall_recall': 'mean',
            'model_name': lambda x: x.iloc[df.loc[x.index, 'overall_f1'].idxmax()] if len(x) > 0 else ''
        }).reset_index()
        
        building_stats.columns = [
            'building_id', 'total_windows',
            'avg_f1', 'std_f1', 'min_f1', 'max_f1',
            'avg_precision', 'avg_recall', 'best_model'
        ]
        
        building_stats['difficulty_score'] = (1 - building_stats['avg_f1']).round(4)
        building_stats = building_stats.round(4)
        building_stats = building_stats.sort_values('avg_f1', ascending=True)
        
        output_path = output_file or (self.exports_dir / "building_performance_summary.csv")
        building_stats.to_csv(output_path, index=False)
        self.logger.info(f"Exported building performance for {len(building_stats)} buildings to {output_path}")
        
        return building_stats
    
    def export_all(self) -> Dict[str, pd.DataFrame]:
        """
        Export all available CSV reports.
        
        Returns:
            Dictionary mapping report name to DataFrame
        """
        self.logger.info("="*60)
        self.logger.info("EXPORTING ALL RESULTS")
        self.logger.info("="*60)
        
        exports = {}
        
        exports['model_comparison'] = self.export_model_comparison()
        exports['feature_ablation'] = self.export_feature_ablation()
        exports['window_predictions'] = self.export_window_predictions_csv()
        exports['timestamp_predictions'] = self.export_timestamp_predictions()
        exports['error_analysis'] = self.export_error_analysis()
        exports['building_performance'] = self.export_building_performance()
        
        self.logger.info("="*60)
        self.logger.info(f"All exports saved to: {self.exports_dir}")
        self.logger.info("="*60)
        
        return exports
    
    def generate_latex_table(self, df: pd.DataFrame, caption: str, 
                            label: str, output_file: Optional[str] = None) -> str:
        """
        Generate LaTeX table from DataFrame for paper inclusion.
        """
        latex = df.to_latex(
            index=False,
            float_format="%.4f",
            caption=caption,
            label=label,
            column_format='l' + 'c' * (len(df.columns) - 1)
        )
        
        if output_file:
            with open(output_file, 'w') as f:
                f.write(latex)
            self.logger.info(f"Exported LaTeX table to {output_file}")
        
        return latex

    @staticmethod
    def _calculate_adjusted_f1(precision: float, recall: float, 
                               total_windows: int, processed_windows: int) -> float:
        """
        Calculate adjusted F1 score that accounts for processing coverage.
        
        Adjusted F1 penalizes models that skip windows or have alignment issues.
        Formula: F1 * coverage_ratio
        
        Args:
            precision: Model precision
            recall: Model recall
            total_windows: Total windows in dataset
            processed_windows: Successfully processed windows
            
        Returns:
            Adjusted F1 score (0.0 to 1.0)
        """
        if precision + recall == 0:
            return 0.0
        
        # Standard F1
        f1 = 2 * (precision * recall) / (precision + recall)
        
        # Coverage ratio (penalize skipped windows)
        coverage = processed_windows / max(total_windows, 1)
        
        # Adjusted F1 = F1 * coverage
        return f1 * coverage

    @staticmethod
    def calculate_range_metrics(true_labels: list, predictions: list, 
                                tolerance: int = 2) -> dict:
        """
        Calculate range-based precision, recall, and F1.
        
        Range metrics allow for slight temporal misalignment in predictions.
        A prediction is considered correct if it falls within 'tolerance' 
        timesteps of a true anomaly.
        
        Args:
            true_labels: List of true labels (0 or 1)
            predictions: List of predicted labels (0 or 1)
            tolerance: Number of timesteps for fuzzy matching
            
        Returns:
            Dict with range_precision, range_recall, range_f1
        """
        true_positions = [i for i, v in enumerate(true_labels) if v == 1]
        pred_positions = [i for i, v in enumerate(predictions) if v == 1]
        
        if not true_positions and not pred_positions:
            return {'range_precision': 1.0, 'range_recall': 1.0, 'range_f1': 1.0}
        if not true_positions or not pred_positions:
            return {'range_precision': 0.0, 'range_recall': 0.0, 'range_f1': 0.0}
        
        # Count true positives with tolerance
        tp = 0
        matched_true = set()
        
        for pred_pos in pred_positions:
            for true_pos in true_positions:
                if abs(pred_pos - true_pos) <= tolerance and true_pos not in matched_true:
                    tp += 1
                    matched_true.add(true_pos)
                    break
        
        fp = len(pred_positions) - tp
        fn = len(true_positions) - len(matched_true)
        
        range_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        range_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        range_f1 = 2 * range_precision * range_recall / (range_precision + range_recall) if (range_precision + range_recall) > 0 else 0.0
        
        return {
            'range_precision': round(range_precision, 4),
            'range_recall': round(range_recall, 4),
            'range_f1': round(range_f1, 4)
        }

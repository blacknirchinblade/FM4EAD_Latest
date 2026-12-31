"""Comprehensive evaluation framework for LLM energy anomaly detection"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


from typing import Dict, List, Optional
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, roc_auc_score, average_precision_score
from sklearn.metrics import confusion_matrix
import logging

class Evaluator:
    """Comprehensive evaluation framework for LLM energy anomaly detection"""
    
    def __init__(self, results_dir: Path, logger: Optional[logging.Logger] = None):
        self.results_dir = results_dir
        self.logger = logger or logging.getLogger(__name__)
        self.metrics_dir = results_dir / 'metrics'
        self.predictions_dir = results_dir / 'predictions' 
        self.viz_dir = results_dir / 'visualizations'
        
        # Create directories
        self.metrics_dir.mkdir(exist_ok=True)
        self.predictions_dir.mkdir(exist_ok=True)
        self.viz_dir.mkdir(exist_ok=True)
        
        self.results = []
    
    def calculate_metrics(self, true_labels: List[int], predictions: List[int], window_size: int = 5) -> Dict[str, float]:
        """Calculate comprehensive metrics with robust error handling including Range-F"""
        # Ensure equal length
        min_len = min(len(true_labels), len(predictions))
        y_true = true_labels[:min_len]
        y_pred = predictions[:min_len]
            
        metrics = {}
            
        try:
            # Calculate standard metrics with proper error handling
            metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
            metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
                
            # Calculate Range-F metric
            range_f_score = self.calculate_range_f_score(y_true, y_pred, window_size)
            metrics['range_f_score'] = range_f_score
                
            # ROC AUC calculation
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_pred)
            except ValueError:
                # Handle case where only one class is present
                metrics['roc_auc'] = 0.5  # Random classifier level
                
            # Average precision calculation
            try:
                # Compute average precision (scikit-learn may not accept zero_division)
                metrics['avg_precision'] = average_precision_score(y_true, y_pred)
            except Exception:
                # Handle any failure (e.g., single-class) gracefully
                metrics['avg_precision'] = 0.0
                
            # Confusion matrix metrics
            try:
                cm = confusion_matrix(y_true, y_pred)
                if cm.shape == (2, 2):
                    tn, fp, fn, tp = cm.ravel()
                    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
                    metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
                    metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0
                    # Add true positive and true negative counts
                    metrics['true_positives'] = tp
                    metrics['false_positives'] = fp
                    metrics['true_negatives'] = tn
                    metrics['false_negatives'] = fn
                else:
                    metrics['specificity'] = 0
                    metrics['false_positive_rate'] = 0
                    metrics['false_negative_rate'] = 0
                    metrics['true_positives'] = 0
                    metrics['false_positives'] = 0
                    metrics['true_negatives'] = 0
                    metrics['false_negatives'] = 0
            except Exception:
                self.logger.warning("Could not compute confusion matrix metrics")
                metrics['specificity'] = 0
                metrics['false_positive_rate'] = 0
                metrics['false_negative_rate'] = 0
                metrics['true_positives'] = 0
                metrics['false_positives'] = 0
                metrics['true_negatives'] = 0
                metrics['false_negatives'] = 0
        
        except Exception as e:
            self.logger.error(f"Error calculating metrics: {str(e)}")
            metrics = {
                'precision': 0.0, 'recall': 0.0, 'f1_score': 0.0, 'accuracy': 0.0,
                'range_f_score': 0.0, 'roc_auc': 0.0, 'avg_precision': 0.0,
                'specificity': 0.0, 'false_positive_rate': 0.0, 'false_negative_rate': 0.0,
                'true_positives': 0, 'false_positives': 0, 'true_negatives': 0, 'false_negatives': 0
            }
            
        return metrics
        
    def calculate_range_f_score(self, y_true: List[int], y_pred: List[int], window_size: int = 5) -> float:
        """
        Calculate Range-F score as described in the papers.
        Range-F considers an anomaly detection as correct if it falls within a certain
        window (range) of the true anomaly position.
            
        Args:
            y_true: True labels
            y_pred: Predicted labels
            window_size: Size of the window to consider for matching (default 5)
                
        Returns:
            Range-F score
        """
        if not y_true or not y_pred:
            return 0.0
            
        # Find true anomaly positions (where label is 1)
        true_anomaly_positions = [i for i, val in enumerate(y_true) if val == 1]
        pred_anomaly_positions = [i for i, val in enumerate(y_pred) if val == 1]
            
        if not true_anomaly_positions and not pred_anomaly_positions:
            return 1.0  # Perfect match when both are empty
        if not true_anomaly_positions or not pred_anomaly_positions:
            return 0.0  # No match if one is empty and other is not
            
        # Calculate true positives: predicted anomalies that are close to true anomalies
        true_positives = 0
        matched_true_anomalies = set()
            
        for pred_pos in pred_anomaly_positions:
            # Check if this predicted anomaly is within window_size of any true anomaly
            for true_pos in true_anomaly_positions:
                if abs(pred_pos - true_pos) <= window_size // 2:
                    if true_pos not in matched_true_anomalies:
                        true_positives += 1
                        matched_true_anomalies.add(true_pos)
                        break  # Each true anomaly can only match one prediction
            
        # Calculate false positives: predicted anomalies not close to any true anomaly
        false_positives = len(pred_anomaly_positions) - true_positives
            
        # Calculate false negatives: true anomalies not close to any predicted anomaly
        false_negatives = len(true_anomaly_positions) - len(matched_true_anomalies)
            
        # Calculate precision and recall for Range-F
        range_precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        range_recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
            
        # Calculate Range-F score
        range_f_score = 2 * (range_precision * range_recall) / (range_precision + range_recall) if (range_precision + range_recall) > 0 else 0
            
        return range_f_score
    

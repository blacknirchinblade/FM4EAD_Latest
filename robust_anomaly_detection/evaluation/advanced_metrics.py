"""
Advanced Metrics for Time Series Anomaly Detection
===================================================

Provides advanced evaluation metrics beyond standard classification metrics,
specifically designed for time series anomaly detection:

1. AUC-PR (Area Under Precision-Recall Curve)
2. AUC-ROC (Area Under ROC Curve)
3. VUS-PR (Volume Under Surface for PR)
4. VUS-ROC (Volume Under Surface for ROC)
5. Range-based F-score (considers contiguous anomaly segments)
6. Windowed F-score (F1 computed per window then averaged)

References:
- "Precision and Recall for Time Series" (NeurIPS 2018)
- "VUS: Volume Under Surface for Anomaly Detection" (VLDB 2022)
"""

import numpy as np
from typing import List, Sequence, Dict, Any, Optional, Tuple
from sklearn.metrics import (
    precision_recall_curve, 
    auc, 
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score
)
import logging


logger = logging.getLogger(__name__)


def compute_auc_pr(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """
    Compute Area Under Precision-Recall Curve.
    
    For binary predictions (not probabilities), this approximates AUC-PR
    using the single operating point.
    
    Args:
        y_true: Ground truth labels (0 or 1)
        y_pred: Predicted labels (0 or 1)
        
    Returns:
        AUC-PR score (0 to 1)
    """
    try:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Handle edge cases
        if len(y_true) == 0 or len(y_pred) == 0:
            return 0.0
        if len(np.unique(y_true)) < 2:
            return 1.0 if np.sum(y_true) == 0 and np.sum(y_pred) == 0 else 0.0
        
        # For binary predictions, compute precision and recall
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        
        # Approximate AUC-PR as the area of the rectangle formed by P and R
        # This is a simplified version for binary predictions
        return precision * recall if (precision + recall) > 0 else 0.0
        
    except Exception as e:
        logger.warning(f"Error computing AUC-PR: {e}")
        return 0.0


def compute_auc_roc(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """
    Compute Area Under ROC Curve.
    
    For binary predictions, this uses the single operating point.
    
    Args:
        y_true: Ground truth labels (0 or 1)
        y_pred: Predicted labels (0 or 1)
        
    Returns:
        AUC-ROC score (0 to 1)
    """
    try:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Handle edge cases
        if len(y_true) == 0 or len(y_pred) == 0:
            return 0.5
        if len(np.unique(y_true)) < 2:
            return 1.0 if np.sum(y_pred) == 0 else 0.5
        
        return roc_auc_score(y_true, y_pred)
        
    except Exception as e:
        logger.warning(f"Error computing AUC-ROC: {e}")
        return 0.5


def _compute_tolerant_labels(y_true: np.ndarray, y_pred: np.ndarray, tolerance: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute tolerant true positives by expanding anomaly regions.
    
    For each ground truth anomaly point, consider predictions within
    ±tolerance timesteps as correct.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        tolerance: Number of timesteps tolerance on each side
        
    Returns:
        Tuple of (expanded_y_true, tolerant_matches)
    """
    n = len(y_true)
    expanded_true = np.zeros(n, dtype=int)
    
    # Expand ground truth anomalies by tolerance
    anomaly_indices = np.where(y_true == 1)[0]
    for idx in anomaly_indices:
        start = max(0, idx - tolerance)
        end = min(n, idx + tolerance + 1)
        expanded_true[start:end] = 1
    
    return expanded_true


def _compute_tolerant_precision_recall(y_true: np.ndarray, y_pred: np.ndarray, tolerance: int) -> Tuple[float, float]:
    """
    Compute precision and recall with temporal tolerance.
    
    A prediction is considered a true positive if it falls within
    ±tolerance timesteps of a ground truth anomaly.
    """
    if np.sum(y_pred) == 0:
        return 0.0, 0.0
    if np.sum(y_true) == 0:
        return 0.0, 1.0
    
    # Expand ground truth by tolerance for precision calculation
    expanded_true = _compute_tolerant_labels(y_true, y_pred, tolerance)
    
    # True positives: predictions that fall within tolerance of ground truth
    tp_precision = np.sum((y_pred == 1) & (expanded_true == 1))
    precision = tp_precision / np.sum(y_pred) if np.sum(y_pred) > 0 else 0.0
    
    # For recall: expand predictions by tolerance, check coverage of ground truth
    expanded_pred = _compute_tolerant_labels(y_pred, y_true, tolerance)
    tp_recall = np.sum((y_true == 1) & (expanded_pred == 1))
    recall = tp_recall / np.sum(y_true) if np.sum(y_true) > 0 else 0.0
    
    return precision, recall


def _compute_tolerant_tpr_fpr(y_true: np.ndarray, y_pred: np.ndarray, tolerance: int) -> Tuple[float, float]:
    """
    Compute True Positive Rate and False Positive Rate with temporal tolerance.
    """
    n = len(y_true)
    
    if np.sum(y_true) == 0:
        # No anomalies - FPR is the proportion of false alarms
        fpr = np.sum(y_pred) / n if n > 0 else 0.0
        return 0.0, fpr
    
    # Expand ground truth by tolerance
    expanded_true = _compute_tolerant_labels(y_true, y_pred, tolerance)
    
    # TPR: proportion of ground truth anomalies detected within tolerance
    expanded_pred = _compute_tolerant_labels(y_pred, y_true, tolerance)
    tp = np.sum((y_true == 1) & (expanded_pred == 1))
    tpr = tp / np.sum(y_true) if np.sum(y_true) > 0 else 0.0
    
    # FPR: proportion of normal points incorrectly flagged (outside tolerance)
    normal_mask = expanded_true == 0
    fp = np.sum((y_pred == 1) & normal_mask)
    fpr = fp / np.sum(normal_mask) if np.sum(normal_mask) > 0 else 0.0
    
    return tpr, fpr


def compute_vus_pr(y_true: Sequence[int], y_pred: Sequence[int], max_tolerance: Optional[int] = None) -> float:
    """
    Compute Volume Under Surface for Precision-Recall.
    
    VUS extends AUC-PR by integrating over different temporal tolerance levels.
    This creates a 3D surface where the z-axis is the tolerance, and VUS
    computes the volume under this surface.
    
    Reference: "VUS: Volume Under Surface for Anomaly Detection" (VLDB 2022)
    
    Args:
        y_true: Ground truth labels (0 or 1)
        y_pred: Predicted labels (0 or 1)
        max_tolerance: Maximum tolerance in timesteps (default: len/10, min 1)
        
    Returns:
        VUS-PR score (0 to 1)
    """
    try:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        if len(y_true) == 0 or len(y_pred) == 0:
            return 0.0
        if np.sum(y_true) == 0 and np.sum(y_pred) == 0:
            return 1.0
        if np.sum(y_true) == 0:
            return 0.0
        
        # Set max tolerance (typically 10% of window size, minimum 1)
        if max_tolerance is None:
            max_tolerance = max(1, len(y_true) // 10)
        
        # Compute F1 for each tolerance level and integrate
        f1_scores = []
        for tol in range(max_tolerance + 1):
            precision, recall = _compute_tolerant_precision_recall(y_true, y_pred, tol)
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            f1_scores.append(f1)
        
        # VUS-PR is the average F1 across all tolerance levels (normalized integral)
        vus_pr = np.mean(f1_scores)
        return float(vus_pr)
        
    except Exception as e:
        logger.warning(f"Error computing VUS-PR: {e}")
        return 0.0


def compute_vus_roc(y_true: Sequence[int], y_pred: Sequence[int], max_tolerance: Optional[int] = None) -> float:
    """
    Compute Volume Under Surface for ROC.
    
    VUS extends AUC-ROC by integrating over different temporal tolerance levels.
    For each tolerance, we compute the ROC operating point (TPR, FPR) and
    integrate over the tolerance dimension.
    
    Reference: "VUS: Volume Under Surface for Anomaly Detection" (VLDB 2022)
    
    Args:
        y_true: Ground truth labels (0 or 1)
        y_pred: Predicted labels (0 or 1)
        max_tolerance: Maximum tolerance in timesteps (default: len/10, min 1)
        
    Returns:
        VUS-ROC score (0 to 1)
    """
    try:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        if len(y_true) == 0 or len(y_pred) == 0:
            return 0.5
        if len(np.unique(y_true)) < 2:
            return 1.0 if np.sum(y_pred) == 0 else 0.5
        
        # Set max tolerance (typically 10% of window size, minimum 1)
        if max_tolerance is None:
            max_tolerance = max(1, len(y_true) // 10)
        
        # Compute TPR-FPR for each tolerance and compute balanced accuracy
        # VUS-ROC integrates (TPR - FPR + 1) / 2 which equals balanced accuracy
        bal_acc_scores = []
        for tol in range(max_tolerance + 1):
            tpr, fpr = _compute_tolerant_tpr_fpr(y_true, y_pred, tol)
            # Balanced accuracy: (TPR + TNR) / 2 = (TPR + (1 - FPR)) / 2
            bal_acc = (tpr + (1 - fpr)) / 2
            bal_acc_scores.append(bal_acc)
        
        # VUS-ROC is the average balanced accuracy across tolerance levels
        vus_roc = np.mean(bal_acc_scores)
        return float(vus_roc)
        
    except Exception as e:
        logger.warning(f"Error computing VUS-ROC: {e}")
        return 0.5


def compute_range_f_score(
    y_true: Sequence[int], 
    y_pred: Sequence[int],
    alpha: float = 0.5
) -> Dict[str, float]:
    """
    Compute Range-based Precision, Recall, and F-score.
    
    Range-based metrics consider contiguous anomaly segments rather than
    individual points. A predicted segment that overlaps with a true
    segment is considered a (partial) match.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        alpha: Weight for combining overlap and cardinality (0 to 1)
        
    Returns:
        Dict with 'range_precision', 'range_recall', 'range_f_score'
    """
    try:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Find contiguous ranges
        true_ranges = _find_ranges(y_true)
        pred_ranges = _find_ranges(y_pred)
        
        if len(true_ranges) == 0 and len(pred_ranges) == 0:
            return {'range_precision': 1.0, 'range_recall': 1.0, 'range_f_score': 1.0}
        
        if len(true_ranges) == 0:
            return {'range_precision': 0.0, 'range_recall': 1.0, 'range_f_score': 0.0}
        
        if len(pred_ranges) == 0:
            return {'range_precision': 1.0, 'range_recall': 0.0, 'range_f_score': 0.0}
        
        # Compute range-based metrics
        range_precision = _compute_range_precision(true_ranges, pred_ranges, alpha)
        range_recall = _compute_range_recall(true_ranges, pred_ranges, alpha)
        
        if range_precision + range_recall > 0:
            range_f = 2 * (range_precision * range_recall) / (range_precision + range_recall)
        else:
            range_f = 0.0
        
        return {
            'range_precision': range_precision,
            'range_recall': range_recall,
            'range_f_score': range_f
        }
        
    except Exception as e:
        logger.warning(f"Error computing range F-score: {e}")
        return {'range_precision': 0.0, 'range_recall': 0.0, 'range_f_score': 0.0}


def _find_ranges(labels: np.ndarray) -> List[Tuple[int, int]]:
    """Find contiguous ranges of 1s in a binary array."""
    ranges = []
    in_range = False
    start = 0
    
    for i, val in enumerate(labels):
        if val == 1 and not in_range:
            in_range = True
            start = i
        elif val == 0 and in_range:
            in_range = False
            ranges.append((start, i - 1))
    
    if in_range:
        ranges.append((start, len(labels) - 1))
    
    return ranges


def _compute_range_precision(
    true_ranges: List[Tuple[int, int]], 
    pred_ranges: List[Tuple[int, int]],
    alpha: float
) -> float:
    """Compute range-based precision."""
    if len(pred_ranges) == 0:
        return 1.0
    
    total_score = 0.0
    for pred_start, pred_end in pred_ranges:
        pred_len = pred_end - pred_start + 1
        
        # Find overlapping true ranges
        overlap = 0
        for true_start, true_end in true_ranges:
            overlap_start = max(pred_start, true_start)
            overlap_end = min(pred_end, true_end)
            if overlap_start <= overlap_end:
                overlap += overlap_end - overlap_start + 1
        
        # Score based on overlap ratio
        total_score += overlap / pred_len if pred_len > 0 else 0
    
    return total_score / len(pred_ranges)


def _compute_range_recall(
    true_ranges: List[Tuple[int, int]], 
    pred_ranges: List[Tuple[int, int]],
    alpha: float
) -> float:
    """Compute range-based recall."""
    if len(true_ranges) == 0:
        return 1.0
    
    total_score = 0.0
    for true_start, true_end in true_ranges:
        true_len = true_end - true_start + 1
        
        # Find overlapping predicted ranges
        overlap = 0
        for pred_start, pred_end in pred_ranges:
            overlap_start = max(true_start, pred_start)
            overlap_end = min(true_end, pred_end)
            if overlap_start <= overlap_end:
                overlap += overlap_end - overlap_start + 1
        
        # Score based on overlap ratio
        total_score += overlap / true_len if true_len > 0 else 0
    
    return total_score / len(true_ranges)


def compute_avg_windowed_f1(window_results: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Compute average windowed F1 from pre-computed window results.
    
    Args:
        window_results: List of dicts with 'f1_score', 'was_skipped', 'true_anomaly_count'
        
    Returns:
        Dict with 'avg_windowed_f1' and 'avg_windowed_f1_weighted'
    """
    try:
        # Filter to processed windows with anomalies
        processed = [w for w in window_results 
                    if not w.get('was_skipped', True) and w.get('true_anomaly_count', 0) > 0]
        
        if not processed:
            return {'avg_windowed_f1': 0.0, 'avg_windowed_f1_weighted': 0.0}
        
        f1_scores = [w.get('f1_score', 0.0) for w in processed]
        weights = [w.get('true_anomaly_count', 1) for w in processed]
        
        avg_f1 = np.mean(f1_scores) if f1_scores else 0.0
        
        # Weighted average by anomaly count
        total_weight = sum(weights)
        if total_weight > 0:
            avg_f1_weighted = sum(f * w for f, w in zip(f1_scores, weights)) / total_weight
        else:
            avg_f1_weighted = 0.0
        
        return {
            'avg_windowed_f1': float(avg_f1),
            'avg_windowed_f1_weighted': float(avg_f1_weighted)
        }
        
    except Exception as e:
        logger.warning(f"Error computing average windowed F1: {e}")
        return {'avg_windowed_f1': 0.0, 'avg_windowed_f1_weighted': 0.0}


def compute_windowed_f_score(
    y_true: Sequence[int], 
    y_pred: Sequence[int],
    window_size: int = 24
) -> Dict[str, float]:
    """
    Compute F1 score for each window and average.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels  
        window_size: Size of each window
        
    Returns:
        Dict with 'windowed_f1', 'windowed_precision', 'windowed_recall'
    """
    try:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        n_windows = len(y_true) // window_size
        
        if n_windows == 0:
            # Single window case
            return {
                'windowed_f1': f1_score(y_true, y_pred, zero_division=0),
                'windowed_precision': precision_score(y_true, y_pred, zero_division=0),
                'windowed_recall': recall_score(y_true, y_pred, zero_division=0)
            }
        
        f1_scores = []
        precision_scores = []
        recall_scores = []
        
        for i in range(n_windows):
            start = i * window_size
            end = start + window_size
            
            window_true = y_true[start:end]
            window_pred = y_pred[start:end]
            
            f1_scores.append(f1_score(window_true, window_pred, zero_division=0))
            precision_scores.append(precision_score(window_true, window_pred, zero_division=0))
            recall_scores.append(recall_score(window_true, window_pred, zero_division=0))
        
        return {
            'windowed_f1': np.mean(f1_scores),
            'windowed_precision': np.mean(precision_scores),
            'windowed_recall': np.mean(recall_scores)
        }
        
    except Exception as e:
        logger.warning(f"Error computing windowed F-score: {e}")
        return {'windowed_f1': 0.0, 'windowed_precision': 0.0, 'windowed_recall': 0.0}


def compute_all_advanced_metrics(
    y_true: Sequence[int], 
    y_pred: Sequence[int],
    window_size: Optional[int] = None
) -> Dict[str, float]:
    """
    Compute all advanced metrics in one call.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        window_size: Optional window size for windowed metrics
        
    Returns:
        Dict with all metric values
    """
    results = {
        'auc_pr': compute_auc_pr(y_true, y_pred),
        'auc_roc': compute_auc_roc(y_true, y_pred),
        'vus_pr': compute_vus_pr(y_true, y_pred),
        'vus_roc': compute_vus_roc(y_true, y_pred),
    }
    
    range_metrics = compute_range_f_score(y_true, y_pred)
    results.update(range_metrics)
    
    if window_size:
        windowed = compute_windowed_f_score(y_true, y_pred, window_size)
        results.update(windowed)
    
    return results

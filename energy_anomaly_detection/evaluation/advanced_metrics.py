"""
Advanced Metrics for Time Series Anomaly Detection
===================================================

Provides advanced evaluation metrics beyond standard classification metrics,
specifically designed for time series anomaly detection:

1. AUC-PR (Area Under Precision-Recall Curve)
2. AUC-ROC (Area Under ROC Curve)
3. VUS-PR (Volume Under Surface for PR)
4. VUS-ROC (Volume Under Surface for ROC)
   Range-AUC-PR and Range-AUC-ROC are the same with one tolerance
5. Range-based F-score (considers contiguous anomaly segments)
6. Windowed F-score (F1 computed per window then averaged)

References:
- "Precision and Recall for Time Series" (NeurIPS 2018)
- "VUS: Volume Under Surface for Anomaly Detection" (VLDB 2022)
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import numpy as np
from typing import List, Sequence, Dict, Any, Optional, Tuple
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    matthews_corrcoef
)
import logging


logger = logging.getLogger(__name__)

# Raise this when a metric definition changes, so one experiment never mixes definitions
METRICS_VERSION = 3
TOLERANCE_HOURS = 24  # The daily rhythm of a building, as TSB-AD uses the period of a series

# Scores of a building beside those that were there from the start
EXTRA_SCORES = ('range_auc_pr', 'range_auc_roc', 'event_recall', 'event_f1', 'affiliation_f1', 'mcc')


def compute_auc_pr(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """
    Compute Area Under Precision-Recall Curve.
    
    Uses average precision. Binary predictions give two thresholds: the
    predicted points, then every point.
    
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
        
        return float(average_precision_score(y_true, y_pred))
        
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


def _range_convers(label: np.ndarray) -> List[Tuple[int, int]]:
    """
    Convert binary label array to list of anomaly segment ranges.
    
    Based on TSB-UAD benchmark implementation.
    
    Args:
        label: Binary array of labels
        
    Returns:
        List of (start, end) tuples for each anomaly segment
    """
    label = np.asarray(label).astype(float)
    if len(label) and label.all():  # Without a change of label there is nothing to find below
        return [(0, len(label) - 1)]
    anomaly_starts = np.where(np.diff(label) == 1)[0] + 1
    anomaly_ends = np.where(np.diff(label) == -1)[0]
    
    if len(anomaly_ends):
        if not len(anomaly_starts) or anomaly_ends[0] < anomaly_starts[0]:
            anomaly_starts = np.insert(anomaly_starts, 0, 0)
    if len(anomaly_starts):
        if not len(anomaly_ends) or anomaly_ends[-1] < anomaly_starts[-1]:
            anomaly_ends = np.append(anomaly_ends, len(label) - 1)
    
    return list(zip(anomaly_starts.astype(int), anomaly_ends.astype(int)))


def _extend_positive_range(label: np.ndarray, window: int) -> np.ndarray:
    """
    Extend positive (anomaly) regions by window size with decay.
    
    Based on TSB-UAD benchmark: extends anomaly segments with sqrt decay.
    
    Args:
        label: Binary label array
        window: Window size for extension
        
    Returns:
        Extended label array (float, 0-1)
    """
    label = label.copy().astype(float)
    L = _range_convers(label)
    length = len(label)
    
    for s, e in L:
        # Extend after end of anomaly
        x1 = np.arange(e + 1, min(e + window // 2 + 1, length))
        if len(x1) > 0:
            label[x1] += np.sqrt(1 - (x1 - e) / window)
        
        # Extend before start of anomaly
        x2 = np.arange(max(s - window // 2, 0), s)
        if len(x2) > 0:
            label[x2] += np.sqrt(1 - (s - x2) / window)
    
    label = np.minimum(np.ones(length), label)
    return label


def _merge_tolerance_segments(ranges: List[Tuple[int, int]], window: int) -> List[Tuple[int, int]]:
    """Widen each anomaly segment by half the window and join segments that then touch."""
    half = window // 2
    merged = [[ranges[0][0] - half, ranges[0][1] + half]]
    for start, end in ranges[1:]:
        if merged[-1][1] < start - half:
            merged.append([start - half, end + half])
        else:
            merged[-1][1] = end + half
    return [(max(start, 0), end) for start, end in merged]


def _compute_range_point(
    y_true: np.ndarray, labels_extended: np.ndarray, preds: np.ndarray, segments: List[Tuple[int, int]]
) -> Tuple[float, float, float]:
    """
    Compute range-based TPR, FPR and precision at one threshold.

    Follows RangeAUC_volume in the TSB-AD benchmark: tolerance hours count as
    positives only where they were predicted, and recall is scaled by the share
    of segments with at least one detection.
    """
    predicted = preds.sum()
    if predicted == 0:
        return 0.0, 0.0, 0.0
    TP = float(np.dot(labels_extended, preds))
    tolerance_credit = TP - float(np.dot(y_true, preds))
    P_new = y_true.sum() + tolerance_credit / 2
    detected = sum(preds[start:end + 1].any() for start, end in segments)
    tpr = min(TP / P_new, 1.0) * detected / len(segments)
    negatives = len(preds) - P_new
    fpr = (predicted - TP) / negatives if negatives > 0 else 0.0
    return tpr, fpr, TP / predicted


def _compute_range_areas(y_true: np.ndarray, y_pred: np.ndarray, windows: Sequence[int]) -> Tuple[float, float]:
    """
    Return the (ROC, PR) areas for binary predictions, averaged over tolerance ``windows``.

    Binary predictions have two thresholds: the predicted hours, then every hour.
    Each window's curve passes through both points.
    """
    ranges = _range_convers(y_true)
    everything = np.ones(len(y_true), dtype=int)
    roc_areas, pr_areas = [], []
    for window in windows:
        labels_extended = _extend_positive_range(y_true, window)
        segments = _merge_tolerance_segments(ranges, window)
        tpr, fpr, precision = _compute_range_point(y_true, labels_extended, y_pred, segments)
        tpr_all, fpr_all, precision_all = _compute_range_point(y_true, labels_extended, everything, segments)
        roc_areas.append(np.trapezoid([0, tpr, tpr_all, 1], [0, fpr, fpr_all, 1]))
        pr_areas.append(tpr * precision + (tpr_all - tpr) * precision_all)
    return float(np.mean(roc_areas)), float(np.mean(pr_areas))


def _compute_vus(y_true: np.ndarray, y_pred: np.ndarray, window_size: Optional[int]) -> Tuple[float, float]:
    """
    Return (VUS-ROC, VUS-PR), averaged over windows 0 to window_size.

    The largest window is a day, or a tenth of a series shorter than ten days. Without the
    limit, a year would tolerate errors of weeks, and predicting nothing would score well.
    """
    if window_size is None:
        window_size = min(TOLERANCE_HOURS, max(2, len(y_true) // 10))
    return _compute_range_areas(y_true, y_pred, range(window_size + 1))


def compute_vus_pr(y_true: Sequence[int], y_pred: Sequence[int], window_size: Optional[int] = None) -> float:
    """
    Compute Volume Under Surface for Precision-Recall (VUS-PR).
    
    Implements the VUS metric from TSB-UAD benchmark, adapted for binary predictions.
    VUS extends Range-AUC by integrating over different window sizes (0 to window_size),
    creating a 3D surface. VUS-PR averages Range-AP across all window levels.
    
    Reference: "Volume Under the Surface: A New Accuracy Evaluation Measure for 
               Time-Series Anomaly Detection" (VLDB 2022)
    
    Args:
        y_true: Ground truth labels (0 or 1)
        y_pred: Predicted labels (0 or 1)
        window_size: Maximum window for label extension (default: a day, at most len/10, min 2)
        
    Returns:
        VUS-PR score (0 to 1)
    """
    try:
        y_true = np.array(y_true).astype(int)
        y_pred = np.array(y_pred).astype(int)
        
        if len(y_true) == 0 or len(y_pred) == 0:
            return np.nan
        
        P = np.sum(y_true)  # Original number of anomaly points
        
        # VUS is undefined when there are no anomalies (nothing to rank)
        # Return NaN to exclude from averaging (consistent with F1 handling)
        if P == 0:
            return np.nan
        
        return _compute_vus(y_true, y_pred, window_size)[1]
        
    except Exception as e:
        logger.warning(f"Error computing VUS-PR: {e}")
        return 0.0


def compute_vus_roc(y_true: Sequence[int], y_pred: Sequence[int], window_size: Optional[int] = None) -> float:
    """
    Compute Volume Under Surface for ROC (VUS-ROC).
    
    Implements the VUS metric from TSB-UAD benchmark, adapted for binary predictions.
    VUS extends Range-AUC by integrating over different window sizes (0 to window_size),
    creating a 3D surface. VUS-ROC averages Range-AUC across all window levels.
    
    Reference: "Volume Under the Surface: A New Accuracy Evaluation Measure for 
               Time-Series Anomaly Detection" (VLDB 2022)
    
    Args:
        y_true: Ground truth labels (0 or 1)
        y_pred: Predicted labels (0 or 1)
        window_size: Maximum window for label extension (default: a day, at most len/10, min 2)
        
    Returns:
        VUS-ROC score (0 to 1)
    """
    try:
        y_true = np.array(y_true).astype(int)
        y_pred = np.array(y_pred).astype(int)
        
        if len(y_true) == 0 or len(y_pred) == 0:
            return np.nan
        
        P = np.sum(y_true)  # Original number of anomaly points
        
        # VUS is undefined when there are no anomalies (nothing to rank)
        # Return NaN to exclude from averaging (consistent with F1 handling)
        if P == 0:
            return np.nan
        
        return _compute_vus(y_true, y_pred, window_size)[0]
        
    except Exception as e:
        logger.warning(f"Error computing VUS-ROC: {e}")
        return 0.5



def compute_affiliation(y_true: Sequence[int], y_pred: Sequence[int]) -> Tuple[float, float]:
    """
    Return affiliation (precision, recall): how close predictions and anomalies are, against chance.

    Every anomaly owns the hours that are nearest to it. A distance scores the share of these
    hours that are farther away, so a random hour gets about 0.5. Precision is NaN without predictions.

    Reference: Huet et al., "Local Evaluation of Time Series Anomaly Detection Algorithms" (KDD 2022)
    """
    events = [(start, end + 1) for start, end in _find_ranges(np.asarray(y_true))]
    # Every distance is linear within a quarter of an hour, so its middle gives the exact mean
    middles = (np.arange(4 * len(y_true)) + 0.5) / 4
    predicted = np.repeat(np.asarray(y_pred) == 1, 4)
    borders = [0, *((end + start) / 2 for (_, end), (start, _) in zip(events, events[1:])), len(y_true)]
    precisions, recalls = [], []
    for (start, end), first, last in zip(events, borders, borders[1:]):
        zone, size = slice(int(first * 4), int(last * 4)), last - first
        near = middles[zone][predicted[zone]]
        if not len(near):
            recalls.append(0.0)
            continue
        distance = np.maximum(np.maximum(start - near, near - end), 0)
        closer = np.minimum(distance, start - first) + np.minimum(distance, last - end) + (end - start)
        precisions.append(np.where(distance > 0, 1 - closer / size, 1.0).mean())
        hours = middles[4 * start:4 * end]
        after = np.searchsorted(near, hours)
        # The quarter ends an eighth of an hour from its middle
        distance = np.minimum(np.abs(hours - near[np.maximum(after - 1, 0)]), np.abs(near[np.minimum(after, len(near) - 1)] - hours)) - 0.125
        distance = np.maximum(distance, 0)
        closer = np.minimum(hours + distance, last) - np.maximum(hours - distance, first)
        recalls.append((1 - closer / size).mean())
    return float(np.mean(precisions)) if precisions else np.nan, float(np.mean(recalls)) if recalls else np.nan


def compute_extra_scores(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Return the scores named in EXTRA_SCORES. All are 0 without anomalies, where none of them is defined."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    if not y_true.any():
        return dict.fromkeys(EXTRA_SCORES, 0.0)

    def f1(precision: float, recall: float) -> float:
        return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    window = min(TOLERANCE_HOURS, max(2, len(y_true) // 10))
    range_auc_roc, range_auc_pr = _compute_range_areas(y_true, y_pred, [window])
    events = _find_ranges(y_true)
    event_recall = sum(bool(y_pred[start:end + 1].any()) for start, end in events) / len(events)
    return {
        'range_auc_pr': range_auc_pr,
        'range_auc_roc': range_auc_roc,
        'event_recall': event_recall,
        'event_f1': f1(precision_score(y_true, y_pred, zero_division=0), event_recall),
        'affiliation_f1': f1(*compute_affiliation(y_true, y_pred)) if y_pred.any() else 0.0,
        'mcc': float(matthews_corrcoef(y_true, y_pred)),
    }


def compute_range_f_score(
    y_true: Sequence[int], 
    y_pred: Sequence[int],
    alpha: float = 0.5
) -> Dict[str, float]:
    """
    Compute Range-based Precision, Recall, and F-score.
    
    Range-based metrics consider contiguous anomaly segments rather than
    individual points. Each predicted range contributes the mean of an
    existence reward and its fraction of points overlapping true ranges;
    each true range is scored analogously against predicted ranges. Positions
    are weighted uniformly and no cardinality penalty is applied.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        alpha: Weight of the existence reward (0 to 1). The remaining weight
            is assigned to the overlap fraction.
        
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
    """Compute range precision with existence reward and flat overlap reward."""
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
        
        existence_reward = 1.0 if overlap > 0 else 0.0
        overlap_reward = overlap / pred_len if pred_len > 0 else 0.0
        total_score += alpha * existence_reward + (1 - alpha) * overlap_reward
    
    return total_score / len(pred_ranges)


def _compute_range_recall(
    true_ranges: List[Tuple[int, int]], 
    pred_ranges: List[Tuple[int, int]],
    alpha: float
) -> float:
    """Compute range recall with existence reward and flat overlap reward."""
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
        
        existence_reward = 1.0 if overlap > 0 else 0.0
        overlap_reward = overlap / true_len if true_len > 0 else 0.0
        total_score += alpha * existence_reward + (1 - alpha) * overlap_reward
    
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

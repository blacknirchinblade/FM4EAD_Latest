"""
Evaluation Module for Anomaly Detection
========================================

Provides comprehensive evaluation metrics and analysis tools for
time series anomaly detection experiments.

Components:
    - Evaluator: Main evaluation framework with standard metrics
    - advanced_metrics: AUC-PR, VUS-PR, VUS-ROC, Range-F scores

Usage:
    from energy_anomaly_detection.evaluation.evaluator import Evaluator
    from energy_anomaly_detection.evaluation.advanced_metrics import (
        compute_auc_pr, compute_range_f_score, compute_all_advanced_metrics
    )
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


from .evaluator import Evaluator
from .advanced_metrics import (
    compute_auc_pr,
    compute_auc_roc,
    compute_vus_pr,
    compute_vus_roc,
    compute_range_f_score,
    compute_all_advanced_metrics,
    compute_avg_windowed_f1
)

__all__ = [
    'Evaluator',
    'compute_auc_pr',
    'compute_auc_roc',
    'compute_vus_pr',
    'compute_vus_roc',
    'compute_range_f_score',
    'compute_all_advanced_metrics',
    'compute_avg_windowed_f1'
]

"""Checks for AUC and VUS metrics against independent calculations."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from energy_anomaly_detection.evaluation.advanced_metrics import (
    compute_auc_pr, compute_auc_roc, compute_vus_pr, compute_vus_roc,
)


def test_binary_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        labels, predictions = rng.integers(0, 2, 50), rng.integers(0, 2, 50)
        assert compute_auc_pr(labels, predictions) == pytest.approx(average_precision_score(labels, predictions))
        assert compute_auc_roc(labels, predictions) == pytest.approx(roc_auc_score(labels, predictions))


def test_vus_without_tolerance_equals_the_step_curve():
    # One of two segments is found with one false alarm: recall 0.5 * 0.5 segments, precision 0.5.
    labels = [0, 1, 0, 0, 0, 0, 0, 1, 0, 0]
    predictions = [0, 1, 0, 0, 1, 0, 0, 0, 0, 0]
    assert compute_vus_pr(labels, predictions, 0) == pytest.approx(0.25 * 0.5 + 0.75 * 0.2)
    # ROC points (0, 0), (1/8, 1/4), (1, 1)
    assert compute_vus_roc(labels, predictions, 0) == pytest.approx((1 + 1 / 4 - 1 / 8) / 2)


def test_vus_gives_partial_credit_inside_the_tolerance():
    # The prediction is one hour late. Windows 0 and 1 add no tolerance; window 2 credits sqrt(1/2).
    labels = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    predictions = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    credit = math.sqrt(0.5)
    recall = credit / ((1 + 1 + credit) / 2)
    tolerant = recall * credit + (1 - recall) * (1 + 2 * credit) / 10
    assert compute_vus_pr(labels, predictions, 2) == pytest.approx((0.1 + 0.1 + tolerant) / 3)


def test_vus_pr_penalizes_missed_anomalies():
    labels = [0] * 50 + [1] * 20 + [0] * 50
    one_hour = [0] * 120
    one_hour[55] = 1
    assert compute_vus_pr(labels, labels, 0) == pytest.approx(1.0)
    assert compute_vus_pr(labels, one_hour, 0) < 0.3

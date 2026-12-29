"""Checks for AUC and VUS metrics against independent calculations."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from energy_anomaly_detection.evaluation.advanced_metrics import (
    compute_affiliation, compute_auc_pr, compute_auc_roc, compute_extra_scores, compute_vus_pr, compute_vus_roc,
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


def test_a_year_tolerates_a_day_and_not_weeks():
    labels = np.zeros(8784, dtype=int)
    labels[4000:4005] = labels[6000:6003] = 1
    assert compute_vus_pr(labels, labels * 0) < 0.01  # Finding nothing is worth nothing
    assert compute_vus_pr(labels, np.roll(labels, 24 * 7)) < 0.01  # A week late
    assert compute_vus_pr(labels, labels) == pytest.approx(compute_vus_pr(labels, labels, 24))
    assert compute_vus_pr(labels[:168], labels[3900:4068]) == pytest.approx(compute_vus_pr(labels[:168], labels[3900:4068], 16), nan_ok=True)


def test_affiliation_of_one_late_hour():
    # The anomaly is hour 4 of 10 and hour 6 was flagged, 1 to 2 hours late.
    precision, recall = compute_affiliation([0] * 4 + [1] + [0] * 5, [0] * 6 + [1] + [0] * 3)
    assert precision == pytest.approx(1 - (1 + 2 * 1.5) / 10)  # The anomaly itself and the same distance on both sides
    assert recall == pytest.approx(1 - 2 * 1.5 / 10)


def test_affiliation_judges_every_anomaly_in_its_own_part():
    labels, predictions = [0] * 20, [0] * 20
    labels[3] = labels[16] = predictions[3] = 1
    assert compute_affiliation(labels, predictions) == (1.0, 0.5)
    assert math.isnan(compute_affiliation(labels, [0] * 20)[0])


def test_extra_scores():
    labels = [0] * 10 + [1] * 4 + [0] * 10 + [1] * 2 + [0] * 14
    predictions = [0] * 10 + [1] + [0] * 5 + [1] + [0] * 23  # One of two periods, and one false alarm
    scores = compute_extra_scores(labels, predictions)
    assert scores["event_recall"] == 0.5 and scores["event_f1"] == pytest.approx(0.5)
    assert 0 < scores["mcc"] < 1 and 0 < scores["range_auc_pr"] < 1
    perfect = compute_extra_scores(labels, labels)
    assert perfect["event_f1"] == perfect["affiliation_f1"] == perfect["mcc"] == pytest.approx(1)
    assert set(compute_extra_scores([0] * 5, [1] * 5).values()) == {0.0}
    assert compute_extra_scores(labels, [0] * 40)["affiliation_f1"] == 0

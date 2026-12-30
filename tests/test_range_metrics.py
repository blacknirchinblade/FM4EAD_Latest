"""Checks for range-based anomaly metrics."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import pytest

from energy_anomaly_detection.evaluation.advanced_metrics import compute_range_f_score


def test_range_f_score_uses_existence_and_overlap_rewards():
    metrics = compute_range_f_score(
        y_true=[0, 1, 1, 1, 0, 0, 1, 1, 0],
        y_pred=[0, 1, 0, 0, 0, 0, 1, 0, 0],
        alpha=0.5,
    )

    assert metrics["range_precision"] == pytest.approx(1.0)
    assert metrics["range_recall"] == pytest.approx((2 / 3 + 3 / 4) / 2)
    assert metrics["range_f_score"] == pytest.approx(2 * metrics["range_recall"] / (1 + metrics["range_recall"]))


def test_range_f_score_penalizes_unmatched_predicted_segments():
    metrics = compute_range_f_score([0, 1, 0], [1, 0, 1])

    assert metrics["range_precision"] == 0.0
    assert metrics["range_recall"] == 0.0
    assert metrics["range_f_score"] == 0.0


def test_touching_an_anomaly_earns_a_bonus_only_in_recall():
    metrics = compute_range_f_score([0, 1, 1, 0, 0, 0], [0, 0, 1, 1, 1, 1])

    assert metrics["range_precision"] == pytest.approx(1 / 4)
    assert metrics["range_recall"] == pytest.approx((1 + 1 / 2) / 2)


def test_alpha_controls_existence_vs_overlap_weight():
    labels = [0, 1, 1, 1, 0, 0, 1, 1, 0]
    predictions = [0, 1, 0, 0, 0, 0, 1, 0, 0]

    existence_only = compute_range_f_score(labels, predictions, alpha=1.0)
    overlap_only = compute_range_f_score(labels, predictions, alpha=0.0)

    assert existence_only["range_recall"] == pytest.approx(1.0)
    assert overlap_only["range_recall"] == pytest.approx((1 / 3 + 1 / 2) / 2)


def test_no_anomalies_in_either_sequence_is_perfect():
    metrics = compute_range_f_score([0, 0, 0], [0, 0, 0])

    assert metrics == {
        "range_precision": 1.0,
        "range_recall": 1.0,
        "range_f_score": 1.0,
    }

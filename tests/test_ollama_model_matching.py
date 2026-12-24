"""Tests for exact local Ollama model selection."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

from energy_anomaly_detection.models.ollama_models import model_is_available


def test_model_matching_does_not_accept_prefix_collision():
    assert not model_is_available("llama3:8b", ["llama3.2:latest"])


def test_model_matching_accepts_exact_name_and_unqualified_latest():
    models = ["llama3:8b", "qwen3.6:latest"]
    assert model_is_available("llama3:8b", models)
    assert model_is_available("qwen3.6", models)

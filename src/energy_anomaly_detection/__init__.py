"""
Robust Anomaly Detection Package
================================

A comprehensive framework for LLM-based time series anomaly detection
in building energy consumption data.

Modules:
    core: Core functionality (data loading, prompt building, feature registry)
    models: LLM model interfaces (Ollama, OpenRouter, etc.)
    evaluation: Metrics and evaluation utilities
    utils: Helper utilities (logging, visualization)
    experiments: Experiment runners and configurations
"""

__version__ = "3.0.0"
__author__ = "Anomaly Detection Research Team"

from energy_anomaly_detection.core.prompt_builder import PromptBuilder
from energy_anomaly_detection.core.prompt_loader import PromptConfigLoader
from energy_anomaly_detection.core.data_loader import DataLoader
from energy_anomaly_detection.core.feature_registry import FeatureRegistry, PromptRegistry
from energy_anomaly_detection.core.temporal_filter import TemporalFilter

__all__ = [
    "PromptBuilder",
    "PromptConfigLoader",
    "DataLoader",
    "TemporalFilter",
    "FeatureRegistry",
    "PromptRegistry",
]

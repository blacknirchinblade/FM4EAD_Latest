"""
Robust Anomaly Detection Package
================================

A comprehensive framework for LLM-based time series anomaly detection
in building energy consumption data.

Modules:
    data: Dataset loading, temporal filtering, and feature selection
    prompts: Prompt configuration and construction
    models: LLM model interfaces (Ollama, OpenRouter, etc.)
    evaluation: Metrics and evaluation utilities
    utils: Helper utilities (logging, visualization)
    experiments: Experiment runners and configurations
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


__version__ = "0.1.0"
from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder
from energy_anomaly_detection.prompts.prompt_loader import PromptConfigLoader
from energy_anomaly_detection.data.data_loader import DataLoader
from energy_anomaly_detection.data.feature_registry import FeatureRegistry, PromptRegistry
from energy_anomaly_detection.data.temporal_filter import TemporalFilter

__all__ = [
    "PromptBuilder",
    "PromptConfigLoader",
    "DataLoader",
    "TemporalFilter",
    "FeatureRegistry",
    "PromptRegistry",
]

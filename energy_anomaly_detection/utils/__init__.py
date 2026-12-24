"""
Utility Modules for Experiment Management
==========================================

Provides logging, experiment configuration, and results export utilities.

Modules:
    - logger_config: Experiment logging setup and structured JSONL logging
    - experiment_utils: Data validation, model config creation, building ID parsing
    - enhanced_experiment_logger: Advanced logging with token tracking and profiling
    - results_exporter: CSV export utilities for experiment results analysis

Exports:
    - setup_experiment_logger: Create configured experiment logger
    - ExperimentLogger: Main logging class with JSONL output
    - parse_building_ids: Parse building ID specifications
    - create_models_config: Generate model configuration dictionaries
    - validate_and_preprocess_data: Validate input data before experiments
    - perform_data_exploration: Exploratory data analysis utilities
    - ResultsExporter: Export results to CSV for analysis
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


from .logger_config import setup_experiment_logger, ExperimentLogger
from .experiment_utils import (
    parse_building_ids,
    create_models_config,
    validate_and_preprocess_data,
    perform_data_exploration
)
from .results_exporter import ResultsExporter

__all__ = [
    'setup_experiment_logger',
    'ExperimentLogger',
    'parse_building_ids',
    'create_models_config',
    'validate_and_preprocess_data',
    'perform_data_exploration',
    'ResultsExporter'
]

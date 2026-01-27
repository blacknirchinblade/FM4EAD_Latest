# Code Status & Project Analysis
**Last Updated**: January 21, 2026
**Version**: 1.0.0

---

## 📌 PROJECT OVERVIEW

### Purpose
This project is a **LLM-based Time Series Anomaly Detection Framework** for building energy consumption data. It uses Large Language Models (Ollama/OpenRouter/Gemini) to detect anomalies in hourly electricity meter readings.

### Research Goals
1. Test multiple LLM models (15+ models) for anomaly detection
2. Compare different feature injection strategies (16 combinations)
3. Evaluate prompt engineering techniques (base, chain-of-thought, reasoning)
4. Produce publication-ready results for academic paper (BuildSys2026)

### Data Source
- ASHRAE Great Energy Predictor III dataset
- 96-406 buildings with hourly meter readings
- 8,784 hours per building (366 days × 24 hours)
- Features: building metadata, weather, temporal, engineered (GTE)

---

## 📁 DIRECTORY STRUCTURE ANALYSIS

### ROOT LEVEL (`robust_anomaly_detection/`)
```
├── __init__.py                 # EMPTY - can be deleted or documented
├── run_llm_experiment.sh       # Main experiment runner shell script
├── .env                        # Environment variables (API keys)
├── .git/                       # Git repository
├── configs/                    # YAML configuration files
├── data/                       # Dataset files
├── experiments/                # Experiment runners
├── logs/                       # Log output files
├── new_data/                   # Data splitting utilities
├── notebooks/                  # Jupyter notebooks (data prep)
├── outputs/                    # Model outputs
├── Requirements/               # Python dependencies
├── results_1_building/         # Single building test results
├── robust_anomaly_detection/   # Main Python package
└── scripts/                    # Utility scripts
```

---

## 🔧 CORE PACKAGE: `robust_anomaly_detection/`

### Module Structure
```
robust_anomaly_detection/
├── __init__.py                 # Package exports - WELL DOCUMENTED ✓
├── core/                       # Core functionality
│   ├── __init__.py             # Module exports
│   ├── data_loader.py          # Data loading (504 lines) ✓
│   ├── feature_registry.py     # Dynamic feature discovery (360 lines) ✓
│   ├── prompt_builder.py       # Prompt construction (1241 lines) ✓
│   ├── prompt_loader.py        # YAML config loader (724 lines) ✓
│   └── temporal_filter.py      # Time-based filtering (212 lines) ✓
├── models/                     # LLM interfaces
│   ├── __init__.py             # EMPTY - needs cleanup
│   ├── llm_interface.py        # Base class (1475 lines) ✓
│   ├── ollama_models.py        # Local Ollama (100 lines) ✓
│   ├── api_models.py           # API providers (342 lines) ✓
│   └── deepseek_models.py      # DeepSeek specific (150 lines) ✓
├── evaluation/                 # Metrics & evaluation
│   ├── __init__.py             # EMPTY - needs cleanup
│   ├── evaluator.py            # Main evaluator (379 lines) ✓
│   └── advanced_metrics.py     # AUC-PR, VUS, Range-F (406 lines) ✓
├── schemas/                    # Pydantic schemas
│   ├── __init__.py             # Minimal docstring
│   └── response_schemas.py     # Response validation (100 lines) ✓
└── utils/                      # Utility modules
    ├── __init__.py             # Module exports
    ├── enhanced_experiment_logger.py  # Structured logging (830 lines) ✓
    ├── enhanced_logging.py     # Additional logging (347 lines) - DUPLICATE?
    ├── experiment_utils.py     # Experiment helpers (258 lines) ✓
    └── logger_config.py        # Logger setup (160 lines) ✓
```

### Status Notes
- **DUPLICATE DETECTED**: `enhanced_experiment_logger.py` and `enhanced_logging.py` have overlapping functionality
- **EMPTY __init__.py files**: models/, evaluation/ - need documentation or cleanup
- All core modules are well-structured and functional

---

## 🧪 EXPERIMENTS: `experiments/01_llm_experiments/`

### Files
```
01_llm_experiments/
├── README_SINGLE_BUILDING_TEST.md   # Documentation
├── config.py                        # Central config (396 lines) ✓
├── logging_utils.py                 # Experiment logging (613 lines) - SIMILAR TO enhanced_logging
├── run_ablation_study.py            # Full ablation (1910 lines) ✓
├── run_all_buildings.sh             # Shell wrapper
├── run_all_buildings_test.py        # All buildings runner (2173 lines) ✓
├── run_model_screening.py           # Model screening (713 lines) ✓
├── run_single_building.sh           # Shell wrapper
├── run_single_test.sh               # Shell wrapper
├── single_building_test.py          # Single building test (1366 lines) ✓
├── test_models_quick.py             # Quick connectivity test (171 lines) ✓
└── validate_setup.py                # Setup validation (607 lines) ✓
```

### Status Notes
- **POTENTIAL DUPLICATES**: 
  - `logging_utils.py` vs `robust_anomaly_detection/utils/enhanced_experiment_logger.py`
  - Multiple shell scripts with overlapping functionality

---

## 📊 DATA DIRECTORY: `data/`

### Structure
```
data/
├── final/                          # Cleaned datasets
│   ├── train_features_cleaned.csv  # Main dataset
│   ├── train_features_cleaned.parquet  # Parquet format
│   ├── train_features_cleaned.csv.backup  # BACKUP - can review
│   ├── building_summary.csv
│   ├── dataset_statistics_for_paper.csv
│   ├── dataset_statistics_for_paper.json
│   ├── preprocessing_summary.json
│   └── per_building/               # Per-building splits
└── preprocessed/                   # Intermediate files
    ├── alignment_metadata.csv
    ├── building_anomaly_rates.csv
    ├── building_metadata.csv
    ├── building_reading_statistics.csv
    ├── dataset_aligned.parquet
    ├── dataset_imputed.parquet
    └── ... (many CSV files)
```

### Status Notes
- **BACKUP FILE**: `train_features_cleaned.csv.backup` - can be removed after verification
- **PREPROCESSED**: Many CSV files in preprocessed/ - may be intermediate artifacts

---

## 📝 CONFIGS: `configs/prompts/`

### Files
```
prompts/
├── INDEX.yaml                  # File index
├── prompt_config.yaml          # Master config (284 lines) ✓
├── base_prompts.yaml           # Base prompts
├── chain_of_thought.yaml       # CoT prompts
├── reasoning_prompts.yaml      # Reasoning prompts
├── multimodal_prompts.yaml     # Multimodal prompts
├── explanation_prompts.yaml    # Explanation prompts
├── few_shot_examples.yaml      # Examples
└── category_templates.yaml     # Feature templates
```

### Status
All YAML files are properly structured and in use.

---

## 📓 NOTEBOOKS: `notebooks/`

### Files
```
notebooks/
├── 01_data_loading_exploration.ipynb
├── 02_timestamp_alignment_filtering.ipynb
├── 03_missing_data_imputation.ipynb
├── 04_data_quality_validation.ipynb
├── 05_final_dataset_export.ipynb
├── comprehensive_analysis.ipynb
├── datset_feature_analysis.ipynb     # TYPO in filename
└── single_building_ollama_test.ipynb
```

### Status Notes
- **TYPO**: `datset_feature_analysis.ipynb` should be `dataset_feature_analysis.ipynb`
- Notebooks are numbered in sequence for data preprocessing pipeline

---

## 🆕 NEW_DATA: `new_data/`

### Files
```
new_data/
├── create_dataset.py      # Dataset creation (102 lines) ✓
├── create_splits.py       # Split creation (198 lines) ✓
├── data_splitter.py       # Splitting strategies (471 lines) ✓
└── dataset.csv            # Generated dataset
```

### Status
Utility module for data splitting - all functional.

---

## 📜 SCRIPTS: `scripts/`

### Files
```
scripts/
├── data_preparation/
│   └── validate_data.py       # Data validation (82 lines) ✓
├── quick_test_model.sh        # Quick test script
├── run_comprehensive_experiments.sh  # Experiment runner
└── test_all_models.sh         # Model testing
```

---

## 🔍 FILES TO REVIEW FOR CLEANUP

### Empty __init__.py Files
1. `/robust_anomaly_detection/__init__.py` (root) - EMPTY
2. `/robust_anomaly_detection/models/__init__.py` - EMPTY
3. `/robust_anomaly_detection/evaluation/__init__.py` - EMPTY

### Potential Duplicates
1. **Logging Utilities**:
   - `robust_anomaly_detection/utils/enhanced_experiment_logger.py` (830 lines)
   - `robust_anomaly_detection/utils/enhanced_logging.py` (347 lines)
   - `experiments/01_llm_experiments/logging_utils.py` (613 lines)
   
2. **Backup Files**:
   - `data/final/train_features_cleaned.csv.backup`

### Filename Typos
1. `notebooks/datset_feature_analysis.ipynb` → `dataset_feature_analysis.ipynb`

---

## 📋 CLEANUP PLAN

### Phase 1: Remove Unused/Duplicate Files ✅
- [x] `enhanced_logging.py` - UNUSED (never imported, duplicate of enhanced_experiment_logger.py)
- [ ] `data/final/train_features_cleaned.csv.backup` - Review and remove if no longer needed
- [ ] Empty __init__.py files - Add docstrings or keep minimal

### Phase 2: Remove Unnecessary Comments ✅
- [x] Reviewed all Python files - Comments are appropriate and well-structured
- [x] No debug/TODO comments that need removal found
- [x] Section comments are useful for code organization

### Phase 3: Consolidate Duplicates 
- [x] Logging utilities analyzed: `enhanced_experiment_logger.py` is the main one used
- [x] Shell scripts serve different purposes - no duplicates

### Phase 4: Fix Minor Issues
- [x] `notebooks/datset_feature_analysis.ipynb` → Renamed to `dataset_feature_analysis.ipynb` ✓

---

## 📈 CHANGE LOG

### January 21, 2026 - Initial Analysis
- Completed full codebase review
- Created this CODE_STATUS.md document
- Identified cleanup targets

### January 21, 2026 - Cleanup Phase 1
- Identified `enhanced_logging.py` as unused duplicate
- Verified via grep: NOT imported anywhere in codebase
- Safe to delete: Only `enhanced_experiment_logger.py` is used by experiments

### January 21, 2026 - Cleanup Phase 2
- ✅ Renamed `datset_feature_analysis.ipynb` → `dataset_feature_analysis.ipynb`
- ✅ Added docstrings to empty `__init__.py` files:
  - `robust_anomaly_detection/__init__.py`
  - `robust_anomaly_detection/models/__init__.py`
  - `robust_anomaly_detection/evaluation/__init__.py`
- ✅ Reviewed all comments - determined all are appropriate documentation
- ✅ Added module exports to `__init__.py` files for clean imports

### January 21, 2026 - Feature Enhancements
- ✅ Added `range_precision`, `range_recall`, `adjusted_f1` to ResultsExporter
- ✅ Changed `explanation_needed` default to `True` across all files:
  - `prompt_builder.py` - `include_explanation` parameter
  - `run_all_buildings_test.py` - `process_window()` and `process_building()` functions
  - `single_building_test.py` - `process_window()` and `process_building()` functions
  - `logging_utils.py` - WindowLogEntry and BuildingLogEntry dataclasses
  - `enhanced_experiment_logger.py` - WindowLog and BuildingLog dataclasses
  - CLI argument `--explanation-needed` now defaults to True
- ✅ Updated environmental prompts to include FULL hourly temperature values:
  - `prompt_builder.py` - `extract_feature_data()` now includes `temperature_values`, `wind_speed_values`, `cloud_coverage_values`
  - `category_templates.yaml` - Environmental template shows full hourly arrays
  - `_get_environmental_context()` now uses full values when available
- ✅ All file connections verified - imports working correctly

---

## 📊 SUGGESTED ADDITIONAL LOGGING & CSV OUTPUTS

### Current Outputs (Already Implemented)
1. `window_predictions.jsonl` - Per-window predictions
2. `building_summaries.jsonl` - Per-building aggregated metrics
3. `llm_interactions.jsonl` - Full prompt/response logs
4. `misalignment_tracking.jsonl` - Response alignment issues
5. `experiment_config.json` - Experiment configuration

### ✅ NEW: ResultsExporter Module Implemented
**File**: `robust_anomaly_detection/utils/results_exporter.py` (450+ lines)
**Created**: January 21, 2026

The `ResultsExporter` class provides comprehensive CSV export utilities:

```python
from robust_anomaly_detection.utils import ResultsExporter

exporter = ResultsExporter(results_dir)
exporter.export_all()  # Exports all CSV files below
```

**Implemented CSV Exports**:
1. ✅ `model_comparison_summary.csv` - Model performance comparison
2. ✅ `feature_ablation_results.csv` - Feature combination analysis
3. ✅ `all_window_predictions.csv` - Human-readable window predictions
4. ✅ `timestamp_predictions.csv` - Per-timestamp granular analysis
5. ✅ `error_analysis.csv` - Misalignment/parsing error debugging
6. ✅ `building_performance_summary.csv` - Building difficulty ranking

**Features**:
- Reads from existing JSONL log files
- Calculates improvement metrics over baselines
- Generates LaTeX tables for papers
- Supports custom output paths

### Recommended Additional CSV Outputs

#### 1. Model Comparison Summary CSV
**File**: `results/model_comparison_summary.csv`
**Purpose**: Quick comparison across all tested models
**Columns**:
- model_name, model_size_gb, is_reasoning_model
- total_buildings, total_windows
- overall_f1, overall_precision, overall_recall, overall_accuracy
- auc_pr, auc_roc, vus_pr, vus_roc
- range_f_score, avg_windowed_f1
- avg_inference_time_per_window, total_tokens_used
- misalignment_rate, retry_rate

#### 2. Feature Ablation Results CSV
**File**: `results/feature_ablation_results.csv`
**Purpose**: Compare impact of each feature category
**Columns**:
- feature_mode (none, minimal, standard, full)
- feature_categories (comma-separated list)
- model_name
- f1_score, precision, recall, accuracy
- improvement_over_baseline (% vs no_features)

#### 3. Window-Level Predictions CSV (Human-Readable)
**File**: `results/all_window_predictions.csv`
**Purpose**: Detailed predictions for analysis
**Columns**:
- building_id, window_index
- timestamp_start, timestamp_end
- true_labels (comma-separated)
- predictions (comma-separated)
- true_anomaly_count, predicted_anomaly_count
- f1_score, precision, recall
- was_aligned, was_skipped

#### 4. Timestamp-Level Predictions CSV
**File**: `results/timestamp_predictions.csv`
**Purpose**: Per-hour granular analysis
**Columns**:
- building_id, timestamp, hour, weekday, month
- meter_reading
- true_label, predicted_label
- is_correct, error_type (FP/FN/TP/TN)

#### 5. Error Analysis CSV
**File**: `results/error_analysis.csv`
**Purpose**: Debug parsing/alignment issues
**Columns**:
- building_id, window_index, model_name
- error_type (parsing/alignment/timeout/api)
- expected_length, received_length
- retry_count, final_temperature
- error_message, raw_response_preview

#### 6. Prompt Technique Comparison CSV
**File**: `results/prompt_technique_comparison.csv`
**Purpose**: Compare prompt engineering methods
**Columns**:
- prompt_technique (base, chain_of_thought, reasoning)
- model_name, feature_mode
- f1_score, precision, recall
- avg_token_usage, avg_inference_time
- reasoning_tokens (for reasoning models)

#### 7. Building Performance Summary CSV
**File**: `results/building_performance_summary.csv`
**Purpose**: Identify hard/easy buildings
**Columns**:
- building_id, primary_use, square_feet, year_built
- total_windows, anomaly_rate
- best_model, best_f1
- worst_model, worst_f1
- avg_f1_across_models
- difficulty_score (derived metric)

### Recommended Additional Logging

#### 1. Token Usage Tracking
```python
# Add to enhanced_experiment_logger.py
def log_token_usage(self, model_name: str, prompt_tokens: int, 
                    completion_tokens: int, cost_estimate: float):
    """Track token usage and estimated costs"""
```

#### 2. GPU Memory Monitoring
```python
# Add to experiment runners
def log_gpu_memory():
    """Log GPU memory usage during inference"""
    import subprocess
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total',
                            '--format=csv,noheader,nounits'], capture_output=True)
```

#### 3. Inference Speed Histogram
```python
# Track distribution of inference times
inference_times = []
# After experiment: generate histogram and percentiles
```

#### 4. Real-Time Progress Dashboard
```python
# Create live updating CSV for monitoring
def update_live_progress(current_building, current_window, 
                         running_f1, running_accuracy):
    """Update live progress file for monitoring"""
```

---

## 🎯 KEY FEATURES OF THE CODEBASE

1. **Multi-Provider LLM Support**: Ollama (local), OpenRouter, Gemini, DeepSeek
2. **16 Feature Combinations**: All possible combinations of 4 feature categories
3. **Multiple Prompt Techniques**: base, chain_of_thought, reasoning, multimodal
4. **Reasoning Model Support**: Handles `<think>...</think>` tags for DeepSeek-R1, Phi4
5. **Comprehensive Evaluation**: Standard metrics + Range-F, VUS-PR, VUS-ROC
6. **Structured Logging**: JSONL format for window/building/experiment level
7. **YAML Configuration**: Modular prompt templates

---

## 📝 NOTES FOR FUTURE REFERENCE

- The project uses Pydantic for response validation
- Temperature strategy: 0.2 base, decay by 0.03 per retry
- Window sizes: 24h (1 day), 48h (2 days), 72h (3 days), 168h (1 week)
- Model registry contains 15 models across 5 size categories

# Experiment Runners - Complete Guide

## Overview

All experiment runners are organized into three categories:
1. **LLM Experiments** - Large Language Model approach
2. **Deep Learning Models** - Neural network architectures (uses ts_anomaly_models/)
3. **Baseline Models** - Statistical methods (uses robust_anomaly_detection/models/statistical/)

---

## 📁 Experiment Structure

```
experiments/
├── 01_llm_experiments/          # LLM-based anomaly detection
│   ├── run_optimized_llm_experiments.py
│   └── results/
│
├── 02_deep_learning_models/     # Deep learning (Optuna tuning, TensorBoard)
│   ├── run_dl_experiments.sh    # Main runner (interactive menu)
│   ├── README.md
│   ├── transformer/             # → ts_anomaly_models/experiments/
│   ├── autoformer/
│   └── units/
│
└── 03_baseline_models/          # Statistical baselines
    ├── run_baselines.sh         # Interactive menu
    ├── run_baselines.py         # Python runner
    └── results/
```

## Actual Implementation Locations

| Category | Location | Description |
|----------|----------|-------------|
| **DL Models** | `ts_anomaly_models/experiments/` | Full Optuna tuning scripts |
| **DL Models** | `ts_anomaly_models/models/` | Model implementations |
| **DL Data** | `ts_anomaly_models/data/dataset.py` | Windowing, normalization |
| **Baselines** | `robust_anomaly_detection/models/statistical/` | Statistical detectors |
| **LLM** | `robust_anomaly_detection/` | LLM experiment infrastructure |

---

## 🚀 Quick Start Commands

### 1. LLM Experiments

```bash
# Full experiment (406 buildings, 16 combinations, ~hours)
cd experiments/01_llm_experiments
../../run_llm_experiment.sh

# Single building test
python single_building_test.py --building 1 --model llama3:8b

# All buildings test
python run_all_buildings_test.py --model llama3:8b --window-size 24

# With explanation mode (generates anomaly explanations)
python single_building_test.py --building 1 --explanation-needed
python run_all_buildings_test.py --explanation-needed

# Using shell scripts
./run_single_building.sh 1 llama3:8b 24        # Basic
./run_single_building.sh 1 llama3:8b 24 base "" explain  # With explanations
./run_all_buildings.sh llama3:8b 24 "" "" explain  # All buildings with explanations
```

**Configuration:**
- Model: llama3:8b (default, any Ollama model supported)
- Buildings: 406 (all) or specify with --max-buildings
- Window sizes: 24h, 48h, 72h, 168h (or 1day, 2day, 3day, 1week)
- Features: none, all, or comma-separated categories
- Prompt techniques: base, chain_of_thought, multimodal, explanation
- Explanation mode: --explanation-needed flag for anomaly explanations

---

### 2. Deep Learning Models

#### Transformer (Multi-head Attention)

```bash
cd experiments/02_deep_learning_models/transformer

# Quick test (5 buildings)
./run_transformer.sh --sample

# Full experiment (all buildings)
./run_transformer.sh
```

**Architecture:**
- Multi-head attention (8 heads)
- Position encoding
- 2 encoder layers
- d_model: 128
- Sequence length: 96

#### Autoformer (Series Decomposition + Auto-correlation)

```bash
cd experiments/02_deep_learning_models/autoformer

# Quick test (5 buildings)
./run_autoformer.sh --sample

# Full experiment (all buildings)
./run_autoformer.sh
```

**Architecture:**
- Series decomposition (trend + seasonal)
- Auto-correlation mechanism
- 2 encoder layers
- d_model: 128
- Moving average: 25
- Sequence length: 96

#### UniTS (Universal Time Series Foundation Model)

```bash
cd experiments/02_deep_learning_models/units

# Run experiment
python run_units_experiment.py --max_buildings 406 --epochs 5 --max_workers 4
```

**Architecture:**
- Sequence attention + Variable attention
- Foundation model approach
- d_model: 128
- Layers: 2

---

### 3. Baseline Statistical Models

```bash
cd experiments/03_baseline_models

# Interactive menu (choose model or run all)
./run_baselines.sh

# Sample mode (5 buildings for testing)
./run_baselines.sh --sample
```

**Available Models:**

1. **Isolation Forest** - Tree-based anomaly detection
   ```bash
   python run_isolation_forest.py --n_estimators 100 --contamination 0.1
   ```

2. **LOF (Local Outlier Factor)** - Density-based detection
   ```bash
   python run_lof.py --n_neighbors 20 --contamination 0.1
   ```

3. **IQR-based** - Interquartile Range statistical method
   ```bash
   python run_iqr.py --iqr_multiplier 1.5
   ```

4. **Modified Z-Score** - Median-based statistical method
   ```bash
   python run_zscore.py --threshold 3.5
   ```

---

## 📊 Output Format (All Models)

Each experiment produces:

```
results/
├── experiment_YYYYMMDD_HHMMSS.log           # Detailed log
├── detailed_results_YYYYMMDD_HHMMSS.json    # Full results (all buildings)
└── results_summary_YYYYMMDD_HHMMSS.csv      # Summary CSV
```

**Metrics Included:**
- F1 Score
- Precision
- Recall
- AUC (Area Under ROC Curve)
- Confusion Matrix (TP, TN, FP, FN)
- Anomaly ratios (train/test/predicted)

---

## ⚙️ Common Parameters

### All Experiment Scripts

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--data_path` | Path to training data | `../../data/final/train_features.csv` |
| `--max_buildings` | Max buildings to process | All (406) |
| `--max_workers` | Parallel workers | 4-8 |
| `--output_dir` | Output directory | `results` |

### Deep Learning Models Only

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--seq_len` | Sequence length | 96 |
| `--d_model` | Model dimension | 128 |
| `--epochs` | Training epochs | 5 |

### Baseline Models Only

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--contamination` | Expected anomaly ratio | 0.1 (10%) |
| `--threshold` | Detection threshold | Model-specific |

---

## 🎯 Recommended Workflow

### Phase 1: Quick Testing (5-10 minutes)
Test all models on sample data:

```bash
# Deep Learning
cd experiments/02_deep_learning_models/transformer
./run_transformer.sh --sample

cd ../autoformer
./run_autoformer.sh --sample

# Baselines
cd ../../03_baseline_models
./run_baselines.sh --sample
# Select option 5 (run all)
```

### Phase 2: Full Experiments (hours)
Run complete experiments:

```bash
# 1. LLM (longest - several hours)
cd experiments/01_llm_experiments
../../run_llm_experiment.sh

# 2. Deep Learning Models (parallel or sequential)
cd experiments/02_deep_learning_models/transformer
./run_transformer.sh &

cd ../autoformer  
./run_autoformer.sh &

cd ../units
python run_units_experiment.py --max_workers 4 &

# 3. Baseline Models (fastest - minutes to hour)
cd ../../03_baseline_models
./run_baselines.sh
# Select option 5 (run all)
```

### Phase 3: Comparison & Analysis
Compare results across all models and generate publication materials.

---

## 📝 Notes

### Data Requirements
- Training data: `data/final/train_features.csv`
- Must contain: `building_id`, `timestamp`, feature columns
- Optional: `anomaly` labels (for supervised evaluation)

### Hardware Requirements
- **LLM**: Ollama service running (llama3:8b)
- **Deep Learning**: GPU recommended (CUDA), CPU fallback available
- **Baselines**: CPU only, lightweight

### Parallelization
- **LLM**: 24 workers (Ollama requests)
- **Deep Learning**: 4 workers (GPU memory limited)
- **Baselines**: 8 workers (CPU bound)

### Result Files
All experiments save:
1. **Log file** - Timestamped progress and summary
2. **JSON file** - Complete detailed results for all buildings
3. **CSV file** - Summary table for easy analysis

---

## 🔧 Troubleshooting

### Import Errors
All scripts use relative project root imports:
```python
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))
```

### Data Path Issues
Scripts auto-resolve relative paths:
```python
if not data_path.is_absolute():
    data_path = Path(__file__).parent / data_path
```

### Memory Issues
- Reduce `--max_workers`
- Reduce `--max_buildings` for testing
- For deep learning: Use CPU mode or smaller batch size

---

## 📈 Expected Runtime

| Model Type | Sample (5 buildings) | Full (406 buildings) |
|------------|---------------------|---------------------|
| **LLM** | 5-10 min | 2-4 hours |
| **Transformer** | 2-3 min | 1-2 hours |
| **Autoformer** | 2-3 min | 1-2 hours |
| **UniTS** | 2-3 min | 1-2 hours |
| **Isolation Forest** | 30 sec | 10-15 min |
| **LOF** | 30 sec | 10-15 min |
| **IQR** | 10 sec | 2-3 min |
| **Z-Score** | 10 sec | 2-3 min |

*Times approximate, vary based on hardware*

---

## ✅ Validation

Check experiment completion:
```bash
# Count successful buildings in results
cd experiments/{model}/results
jq '[.[] | select(.status=="success")] | length' detailed_results_*.json

# View summary statistics
tail -n 20 experiment_*.log

# Check CSV summary
head results_summary_*.csv
```

---

## 📚 Next Steps

After running all experiments:

1. **Compare Models**: Aggregate results across all methods
2. **Statistical Tests**: Run significance tests (t-tests, ANOVA)
3. **Visualization**: Generate plots (F1 by building, method comparison)
4. **Publication**: Create tables and figures for paper

Use the main `run_publication_experiments.sh` script for automated comparison and publication material generation.

# Robust Anomaly Detection for Energy Time Series

This repository evaluates LLMs and TSFMs for building-level energy anomaly detection on hourly smart meter data, with reproducible experiments and clear outputs. It includes prompt-based LLM experiments (base vs chain-of-thought) with contextual features and range-aware evaluation metrics.

## Quick Start

- Python 3.10+ recommended.
- Prepare data (LEAD 1.0) in the `data/` folder or configure `new_data/` using the provided scripts.
- Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Setup

> **📥 Download Data:**  
> The full dataset and preprocessed files are available on Google Drive:  
> **[🔗 PLACEHOLDER - ADD GOOGLE DRIVE LINK HERE]**
>
> After downloading, extract the contents to the project root. Expected structure:
> - `data/preprocessed/` — intermediate processed files
> - `data/final/` — final training/test datasets (e.g., `train_features_cleaned.csv`)
> - `new_data/dataset.csv` — consolidated dataset
> - `outputs/` — experiment outputs and checkpoints
> - `old_results_split_30/` — archived experiment results

- To build or split datasets from scratch:
  - See `new_data/create_dataset.py`, `new_data/create_splits.py`, `new_data/data_splitter.py`.

## Running Experiments

### Option A: Notebook
Use the notebook [notebooks/test_experiment_outputs.ipynb](notebooks/test_experiment_outputs.ipynb) to launch 6 experiment variants (base vs CoT; with/without building and weather context) in tmux sessions.

- Experiments run across models defined in Cell 3 (e.g., Qwen2.5 family, Llama3, Mistral, Falcon3, Gemma3).
- Attach to sessions with:

```bash
tmux attach -t exp1
# or exp2, exp3, exp4, exp5, exp6
```

For launching all runs in a single tmux session use Cell 20 which starts a `llm_experiments` session.

### Option B: CLI
Run the full building sweep with:

```bash
python experiments/01_llm_experiments/run_all_buildings_test.py \
  --model llama3:8b --window-size 24 --last-months 4 \
  --features building_characteristics,environmental \
  --prompt-technique chain_of_thought --explanation-needed \
  --output-dir results/experiments/exp6_meter_building_weather_cot
```

Common examples:

```bash
# Meter only + base prompt
python experiments/01_llm_experiments/run_all_buildings_test.py \
  --model qwen2.5:14b --window-size 24 --last-months 4 \
  --features none --prompt-technique base --explanation-needed \
  --output-dir results/experiments/exp1_meter_base

# Meter + building + base prompt
python experiments/01_llm_experiments/run_all_buildings_test.py \
  --model llama3:8b --window-size 24 --last-months 4 \
  --features building_characteristics --prompt-technique base --explanation-needed \
  --output-dir results/experiments/exp2_meter_building_base

# Meter + building + weather + CoT prompt
python experiments/01_llm_experiments/run_all_buildings_test.py \
  --model mistral-small:latest --window-size 24 --last-months 4 \
  --features building_characteristics,environmental --prompt-technique chain_of_thought --explanation-needed \
  --output-dir results/experiments/exp6_meter_building_weather_cot
```

## CLI Arguments
From [experiments/01_llm_experiments/run_all_buildings_test.py](experiments/01_llm_experiments/run_all_buildings_test.py):

- `--model`: LLM model name (e.g., `llama3:8b`, `qwen2.5:32b`, `mistral-small:latest`).
- `--provider`: `ollama` (default), `openrouter`, or `gemini`.
- `--api-key`: API key for cloud providers.
- `--list-models`: List available local Ollama models.
- `--window-size`: Window size in hours (e.g., `24`, `48`, `72`, `168`).
- `--stride`: Optional stride between windows.
- `--max-windows`: Limit number of windows per building.
- `--max-buildings`: Limit number of buildings processed.
- `--buildings`: Comma-separated building IDs to process (e.g., `1189,1201`).
- `--features`: Feature modes: `none`, `building_characteristics`, `environmental`, or comma-combined.
- `--prompt-technique`: `base` or `chain_of_thought`.
- `--explanation-needed`: Include explanation in outputs (flag).
- `--num-few-shot`: Number of few-shot examples (0 default).
- `--reasoning-variant`: Reasoning variant (default `universal`).
- `--include-explanation`: Alternate explanation flag (if needed for templates).
- `--last-months`: Restrict evaluation to final N months (e.g., `4`).
- `--last-percent`: Restrict evaluation to final percent (e.g., `0.25`).
- `--api-sleep`: Sleep between API calls for rate limits.
- `--data-path`: Custom dataset path override.
- `--output-dir`: Output directory base for results.

## Outputs
- Building-wise directories with window logs, prompts, predictions, metrics.
- CSV exports of detailed predictions and summary metrics.
- Rich logs for LLM interactions and misalignments.

## Methodology (Brief)
- Index-aware prompting: evaluate only windows containing ground-truth anomalies.
- Prompt variants: base vs chain-of-thought, with optional explanations.
- Context features: building metadata plus environmental/temporal attributes.
- Models: multiple LLMs via Ollama/API; TSFMs and traditional baselines for comparison.
- Metrics: point-wise (Precision, Recall, F1, AUC-ROC/PR) and range-aware (VUS-ROC/PR).

## Reproducibility & Environment
- Ensure Ollama is running for local models; the code auto-starts and pulls models when needed.
- GPU acceleration recommended for faster runs; see Torch versions in requirements.

## Troubleshooting
- `tmux` not found: install via your package manager (`sudo apt install tmux`).
- Ollama issues: verify service is running and models are pulled.
- Large outputs: check `.gitignore` to avoid committing heavy artifacts.

## Citation & Paper
- LaTeX paper is in [main.text](main.text). The methodology section reflects the 6-experiment setup with index-aware prompting.


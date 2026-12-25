# Meter Indices v1

Author: Ganesh

Affiliation: Edge Intelligence Lab, IISc

## Goal

Test whether a concise, meter-only prompt with sparse anomaly-index output can
reduce response tokens and parsing failures while preserving detection quality.
The existing prompt templates remain the control condition.

## Prompt protocol

- Input: hourly meter readings only, with explicit zero-based indices.
- Output: JSON with `anomaly_indices`, listing every anomalous position.
- Explanations: enabled by default; disable with `--no-explanation`.
- Features: none. Do not use few-shot examples or other prompt techniques in
  this profile.
- Output indices are converted to the full binary sequence by the runner before
  evaluation.

## Run

```bash
./start.sh experiment single -- \
  --building 1 \
  --model qwen3.8:latest \
  --window-size 24 \
  --features none \
  --prompt-technique base \
  --prompt-profile meter_indices_v1 \
  --no-explanation
```

Omit `--no-explanation` to request one short explanation for each detected
index. The saved experiment configuration records the prompt profile and
explanation setting.

## All-building runs

Run every building at 24, 48, and 72 hours with explanations on, and with thinking
off and on:

```bash
./scripts/test_all_models.sh qwen3.8:latest                             # quick check first
./experiments/zero_shot_llm/run_all_buildings.sh qwen3.8:latest "24 48 72" 2   # 2 buildings
./experiments/zero_shot_llm/run_all_buildings.sh qwen3.8:latest         # all buildings
./scripts/run_comprehensive_experiments.sh --exp6                       # every model
```

Models are listed in `scripts/models.sh`. Results go to
`results/meter_indices_v1_explanations/ws<window>/`. `run_all_buildings.sh` runs this
command for each window size:

```bash
./start.sh experiment run -- \
  --model qwen3.8:latest \
  --provider ollama \
  --window-size 24 \
  --features none \
  --prompt-technique base \
  --prompt-profile meter_indices_v1 \
  --explanation-needed \
  --thinking both \
  --api-sleep 0 \
  --resume \
  --output-dir results/meter_indices_v1_explanations/ws24
```

Unlike the single-building runner, `experiment run` leaves explanations off unless
`--explanation-needed` is set. `--api-sleep 0` removes the default one-second pause
between requests, which local Ollama models do not need. Add `--max-buildings 2`
for a short trial first.

`--thinking both` runs the model with thinking off, then on, in separate
`_thinking_off` and `_thinking_on` folders. The runner tests the model first:
models without thinking run once as `off`, and models that keep reasoning when it
is disabled (such as `gpt-oss` and `deepseek-r1`) run once as `on`. The mode is
saved as `thinking_mode`, and reasoning text is saved in `llm_interactions.jsonl`.
Thinking is much slower, so use `--thinking off` or `on` to schedule them apart.
This needs an Ollama version with the `think` option.

With `--resume`, running the same command again continues the newest experiment in
the output folder that has the same settings. Finished buildings are kept, and a
building that was cut off is moved to `interrupted/` and run again. If nothing
matches, a new experiment starts. A run started with `--max-buildings 2` can be
extended by repeating the command without that option. If Ollama stops during a
run, the affected building is not saved as complete and the run exits with an error.

Without `--resume`, each run creates a new timestamped folder.

### False alarms on normal windows

By default, windows without labeled anomalies are skipped and scored as all normal,
so false alarms in them are not measured. `--normal-windows` also sends a sample of
them to the model:

- `--normal-windows 10%`: 10% of the normal windows in each building
- `--normal-windows 20`: 20 normal windows in each building
- `--normal-windows all`: every normal window

The sample depends only on the building and window size, so every model and thinking
mode sees the same windows. The usual scores leave these windows out and stay
comparable with runs that did not test them. `all_buildings_metrics.csv` adds
`false_alarm_rate` (tested windows with at least one flagged point),
`estimated_precision`, and `estimated_f1`, which scale the sampled false alarms to
all normal windows in the building. With `all`, they are exact when every answer was
readable. In `predictions_detailed.csv`, sampled windows have `normal_sample` set to
`True`.

With the scripts, use `NORMAL_WINDOWS=10 run_all_buildings.sh` or
`run_comprehensive_experiments.sh --exp6 --normal-windows 10`.

Use the imputed
`data/final/train_features_cleaned.csv`; missing readings in raw LEAD data would
appear as `nan` in the prompt.

## Comparison

Compare `standard` and `meter_indices_v1` using the same building, window size,
stride, model, and data. Run explanation-on and explanation-off as separate
conditions. Record point precision/recall/F1, range precision/recall/F1,
response tokens, latency, parse retries, and invalid-index responses. Report
both quality and efficiency; lower output length alone is not a win if detection
quality falls.

The runner computes overall range scores over the assembled building timeline.
It also reports the mean range scores across LLM-processed windows; those are a
window-level macro average and should be read separately from the overall scores.
The project's range F-score uses equal weighting (`alpha=0.5`) for anomaly-range
existence and overlap coverage. Per-window range fields are written to
`window_analysis.csv`, and building-level range values are included in
`building_summaries.jsonl` and `model_comparison.json`.

## Motivation

Recent TSAD research separates time-series understanding from anomaly
localization and identifies localization as a distinct difficulty for LLMs.
Earlier zero-shot work explicitly asks models to return anomalous positions,
while also finding that direct prompting can lag forecasting-based detection.
This profile tests sparse indexed output as a controlled prompt-format change;
it does not assume that it improves anomaly detection.

References:

- [Delving into Large Language Models for Effective Time-Series Anomaly Detection](https://proceedings.neurips.cc/paper_files/paper/2025/hash/950a34c7b107111570077078e1b5b8ef-Abstract-Conference.html), NeurIPS 2025.
- [SIGLLM: Signal Detection in Time Series Using Large Language Models](https://arxiv.org/abs/2405.14755), 2024.
- [Can LLMs Serve as Time Series Anomaly Detectors?](https://arxiv.org/abs/2408.03475), 2024.

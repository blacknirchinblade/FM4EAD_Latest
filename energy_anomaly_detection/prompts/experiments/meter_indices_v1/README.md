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

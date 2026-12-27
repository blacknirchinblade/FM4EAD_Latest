#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# Check that each model runs and returns readable answers. Run this before a full experiment.
#
# Usage:
#   test_all_models.sh                         Every model, new prompt and standard prompts
#   test_all_models.sh gemma4:e2b llama3:8b    New prompt only, for the named models

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
source scripts/ui.sh
source scripts/models.sh

BUILDING=1189
WINDOW=24
RUN_ID=$(date +%Y%m%d_%H%M%S)
OUTPUT_BASE="results/model_tests/run_${RUN_ID}"
LOG_FILE="${OUTPUT_BASE}/output.log"
RESULTS_FILE="${OUTPUT_BASE}/test_results.csv"

if (( $# )); then MODELS=("$@"); else MODELS=("${ALL_MODELS[@]}"); fi

mkdir -p "$OUTPUT_BASE"
echo "model,prompt,status" > "$RESULTS_FILE"

# The runner finishes normally even when answers are unreadable, so check its results:
# every run must have called the model at least once and read every answer.
answers_are_valid() {
    awk -F, '
        FNR == 1 { for (i = 1; i <= NF; i++) column[$i] = i; next }
        { rows++; if ($column["total_llm_calls"] < 1 || $column["total_errors"] > 0) bad = 1 }
        END { exit !(rows > 0 && !bad) }
    ' "$1"/*/all_buildings_metrics.csv 2>/dev/null
}

# test_model <model> <label> <runner options...>
test_model() {
    local model=$1 label=$2 status=PASSED
    local output_dir="${OUTPUT_BASE}/${model//[:\/]/_}_${label// /_}"
    shift 2

    ui_step "$model, $label prompt"
    if ! ui_run_logged "$LOG_FILE" ./start.sh experiment run -- \
            --model "$model" --provider ollama --window-size "$WINDOW" --buildings "$BUILDING" \
            --features none --max-windows 3 --last-percent 30 --api-sleep 0 \
            --output-dir "$output_dir" "$@"; then
        status=FAILED
        ui_fail "$model did not finish"
    elif ! answers_are_valid "$output_dir"; then
        status=FAILED
        ui_fail "$model returned answers that could not be read"
    else
        ui_ok "$model passed"
    fi
    echo "$model,$label,$status" >> "$RESULTS_FILE"
}

ui_title "Model check"
ui_field "Models" "${#MODELS[@]}"
ui_field "Data" "building $BUILDING, three ${WINDOW}h windows"
ui_field "Results" "$OUTPUT_BASE/"

for model in "${MODELS[@]}"; do
    test_model "$model" "meter index" --prompt-technique base --prompt-profile meter_indices_v2_types_time \
        --explanation-needed --thinking both
done

if (( $# == 0 )); then
    for model in "${TEXT_MODELS[@]}" "${LARGE_MODELS[@]}" "${LIGHTWEIGHT_MODELS[@]}"; do
        test_model "$model" "base" --prompt-technique base
    done
    for model in "${REASONING_MODELS[@]}"; do
        test_model "$model" "reasoning" --prompt-technique reasoning
    done
    for model in "${MULTIMODAL_MODELS[@]}"; do
        test_model "$model" "multimodal" --prompt-technique multimodal
    done
fi

ui_title "Summary"
failed=0
while IFS=, read -r model label status; do
    if [[ "$status" == PASSED ]]; then
        ui_ok "$model, $label"
    else
        ui_fail "$model, $label"
        failed=$((failed + 1))
    fi
done < <(tail -n +2 "$RESULTS_FILE")
echo
ui_field "Table" "$RESULTS_FILE"
ui_field "Full output" "$LOG_FILE"
(( failed == 0 ))

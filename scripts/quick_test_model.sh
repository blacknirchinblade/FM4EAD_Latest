#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# Check one model on two real windows.
# Usage:   quick_test_model.sh [model] [prompt_technique] [runner options...]
# Example: quick_test_model.sh qwen3.8:latest base --prompt-profile meter_indices_v2_types_time --thinking both

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/scripts/ui.sh"

MODEL="${1:-qwen3.8:latest}"
PROMPT="${2:-base}"
BUILDING=1189
WINDOW=24

ui_title "Quick model test"
ui_field "Model" "$MODEL"
ui_field "Prompt" "$PROMPT ${*:3}"
ui_field "Data" "building $BUILDING, two ${WINDOW}h windows"

# The last 30% is used because the first windows of this building contain no anomalies
if "$PROJECT_ROOT/start.sh" experiment run -- \
    --model "$MODEL" \
    --provider ollama \
    --window-size "$WINDOW" \
    --buildings "$BUILDING" \
    --features none \
    --prompt-technique "$PROMPT" \
    --max-windows 2 \
    --last-percent 30 \
    --api-sleep 0 \
    --output-dir "results/quick_tests/${MODEL//[:\/]/_}_${PROMPT}" \
    "${@:3}"
then
    ui_ok "$MODEL finished. Check Failed windows above; it should be 0."
else
    ui_fail "$MODEL did not finish."
    exit 1
fi

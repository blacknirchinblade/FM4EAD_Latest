#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# Single Building LLM Anomaly Detection Test Runner
# Runs LLM anomaly detection on a SINGLE building with comprehensive logging
# 
# Features:
#   - Automatic Ollama management (no manual setup needed)
#   - Smart window selection (always ON - skip non-anomalous windows)
#   - Building-wise F1 score calculation
#   - Comprehensive logging: window_predictions.jsonl, building_summary.json
#   - CSV exports with detailed predictions
#   - Optional explanation generation mode
#
# Usage:
#   ./run_single_building.sh
#   ./run_single_building.sh 10 llama3:8b 24 base
#   ./run_single_building.sh --debug
#   ./run_single_building.sh --building 10 --model llama3:8b --max-windows 2

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

if [[ "${1:-}" == -* ]]; then
    debug_args=()
    args=()
    for arg in "$@"; do
        if [[ "$arg" == "--debug" ]]; then
            debug_args+=(--debug)
        else
            args+=("$arg")
        fi
    done
    has_building=false
    for arg in "${args[@]}"; do
        [[ "$arg" == "--building" ]] && has_building=true
    done
    if [[ "$has_building" == false ]]; then
        args=(--building 1 "${args[@]}")
    fi
    exec "${PROJECT_ROOT}/start.sh" "${debug_args[@]}" experiment single -- "${args[@]}"
fi

# Configuration
BUILDING="${1:-1}"
MODEL="${2:-llama3:8b}"
WINDOW_SIZE="${3:-24}"
PROMPT_TECHNIQUE="${4:-base}"
MAX_WINDOWS="${5:-}"
EXPLANATION_FLAG="${6:-}"

# Display header
echo "========================================================================"
echo " SINGLE BUILDING LLM ANOMALY DETECTION TEST"
echo "========================================================================"
echo ""
echo "Configuration:"
echo "  Building:         ${BUILDING}"
echo "  Model:            ${MODEL}"
echo "  Window Size:      ${WINDOW_SIZE} hours"
echo "  Prompt Technique: ${PROMPT_TECHNIQUE}"
echo "  Max Windows:      ${MAX_WINDOWS:-ALL (no limit)}"
echo "  Explanation Mode: ${EXPLANATION_FLAG:-OFF}"
echo "  Smart Select:     ALWAYS ON"
echo ""
echo "========================================================================"

# Build command
CMD=("${PROJECT_ROOT}/start.sh" experiment single -- --building "$BUILDING" --model "$MODEL" --window-size "$WINDOW_SIZE" --prompt-technique "$PROMPT_TECHNIQUE")

if [ -n "${MAX_WINDOWS}" ]; then
    CMD+=(--max-windows "$MAX_WINDOWS")
    echo "  Limited to ${MAX_WINDOWS} windows for testing"
fi

if [ "${EXPLANATION_FLAG}" = "explain" ]; then
    CMD+=(--explanation-needed)
    echo " Explanation mode enabled (uses 'explanation' prompt technique)"
fi

echo ""
echo "Running command:"
printf '  %q' "${CMD[@]}"
printf '\n'
echo ""
echo "========================================================================"
echo ""

# Run
cd "${PROJECT_ROOT}"
"${CMD[@]}"

echo ""
echo "========================================================================"
echo " Test completed!"
echo ""
echo "Output structure:"
echo "  logs/single_building_tests/<experiment_name>/"
echo "    ├── experiment_config.json"
echo "    ├── experiment_summary.json"
echo "    ├── window_predictions.jsonl"
echo "    ├── llm_interactions.jsonl"
echo "    ├── predictions_detailed.csv"
echo "    └── <experiment_name>_main.log"
echo "========================================================================"

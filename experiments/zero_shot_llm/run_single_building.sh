#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# ==============================================================================
# Single Building LLM Anomaly Detection Test Runner
# ==============================================================================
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
#   ./run_single_building.sh                              # Default: building 1, llama3:8b, 24h
#   ./run_single_building.sh 10                           # Specific building
#   ./run_single_building.sh 10 llama3:8b 24             # Building, model, window size
#   ./run_single_building.sh 10 llama3:8b 24 base        # With prompt technique
#   ./run_single_building.sh 10 llama3:8b 24 base ""     # No max windows (all)
#   ./run_single_building.sh 10 llama3:8b 24 base "" explain  # Enable explanations
# ==============================================================================

set -e

# Configuration
BUILDING="${1:-1}"
MODEL="${2:-llama3:8b}"
WINDOW_SIZE="${3:-24}"
PROMPT_TECHNIQUE="${4:-base}"
MAX_WINDOWS="${5:-}"
EXPLANATION_FLAG="${6:-}"

# Get script directory and project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Display header
echo "========================================================================"
echo "🔬 SINGLE BUILDING LLM ANOMALY DETECTION TEST"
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
CMD="${PROJECT_ROOT}/start.sh experiment single --"
CMD="${CMD} --building ${BUILDING}"
CMD="${CMD} --model ${MODEL}"
CMD="${CMD} --window-size ${WINDOW_SIZE}"
CMD="${CMD} --prompt-technique ${PROMPT_TECHNIQUE}"

if [ -n "${MAX_WINDOWS}" ]; then
    CMD="${CMD} --max-windows ${MAX_WINDOWS}"
    echo "⚠️  Limited to ${MAX_WINDOWS} windows for testing"
fi

if [ "${EXPLANATION_FLAG}" = "explain" ] || [ "${6}" = "explain" ]; then
    CMD="${CMD} --explanation-needed"
    echo "📝 Explanation mode enabled (uses 'explanation' prompt technique)"
fi

echo ""
echo "Running command:"
echo "  ${CMD}"
echo ""
echo "========================================================================"
echo ""

# Run
cd "${PROJECT_ROOT}"
${CMD}

echo ""
echo "========================================================================"
echo "✅ Test completed!"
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

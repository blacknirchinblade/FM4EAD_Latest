#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# ==============================================================================
# All Buildings LLM Anomaly Detection Test Runner - NO LIMITS
# ==============================================================================
# Runs LLM anomaly detection on ALL buildings with comprehensive logging
# 
# Features:
#   - Automatic Ollama management (no manual setup needed)
#   - Smart window selection (always ON - skip non-anomalous windows)
#   - Building-wise F1 score calculation (aggregated, not per-window)
#   - Building-specific log directories (like run_single_building.py)
#   - Comprehensive logging: window_predictions.jsonl, building_summary.json
#   - CSV exports: all_buildings_metrics.csv, predictions_detailed.csv per building
#
# NO LIMITS:
#   - Full precision metrics (no .4f truncation)
#   - Complete LLM input/output logging (no character limits)
#   - All windows processed (no maximum count)
#
# Usage:
#   ./run_all_buildings.sh                             # Default: llama3:8b, 24h window
#   ./run_all_buildings.sh llama3:8b 24                # Specify model and window
#   ./run_all_buildings.sh mistral:latest 48           # Different model, 48h window
#   ./run_all_buildings.sh qwen2:7b 24 10              # Test with 10 buildings only
#   ./run_all_buildings.sh llama3:8b 24 "" clean       # Clean previous results first
#   ./run_all_buildings.sh llama3:8b 24 "" "" explain  # Enable explanation mode
# ==============================================================================

set -e

# Configuration
MODEL="${1:-llama3:8b}"
WINDOW_SIZE="${2:-24}"
MAX_BUILDINGS="${3:-}"
CLEAN_FLAG="${4:-}"
EXPLANATION_NEEDED="${5:-}"

# Get script directory and project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Display header
echo "========================================================================"
echo "🚀 ALL BUILDINGS LLM ANOMALY DETECTION TEST - NO LIMITS"
echo "========================================================================"
echo ""
echo "Configuration:"
echo "  Model:            ${MODEL}"
echo "  Window Size:      ${WINDOW_SIZE} hours"
echo "  Max Buildings:    ${MAX_BUILDINGS:-ALL (406 buildings)}"
echo "  Features:         none (baseline - no features)"
echo "  Smart Select:     ALWAYS ON"
echo "  F1 Calc:          Building-wise (aggregated)"
echo "  Explanation Mode: ${EXPLANATION_NEEDED:-OFF}"
echo ""
echo "NO LIMITS MODE:"
echo "  • Full precision metrics (no formatting truncation)"
echo "  • Complete LLM input/output logging (no character limits)"
echo "  • All windows processed (no maximum count)"
echo "  • Building-specific log directories"
echo ""
echo "========================================================================"

# Build command
CMD="${PROJECT_ROOT}/start.sh experiment run --"
CMD="${CMD} --model ${MODEL}"
CMD="${CMD} --window-size ${WINDOW_SIZE}"
CMD="${CMD} --features none"

if [ -n "${MAX_BUILDINGS}" ]; then
    CMD="${CMD} --max-buildings ${MAX_BUILDINGS}"
    echo "⚠️  Limited to ${MAX_BUILDINGS} buildings for testing"
fi

if [ "${CLEAN_FLAG}" = "clean" ] || [ "${4}" = "clean" ]; then
    CMD="${CMD} --clean"
    echo "🧹 Will clean previous results before running"
fi

if [ "${EXPLANATION_NEEDED}" = "explain" ] || [ "${5}" = "explain" ]; then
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
echo "  results/all_buildings_llm/<experiment_name>/"
echo "    ├── experiment_config.json"
echo "    ├── experiment_summary.json"
echo "    ├── all_buildings_metrics.csv"
echo "    ├── <experiment_name>_main.log"
echo "    └── building_<id>/"
echo "        ├── building_config.json"
echo "        ├── building_summary.json"
echo "        ├── window_predictions.jsonl"
echo "        ├── llm_interactions.jsonl"
echo "        ├── predictions_detailed.csv"
echo "        ├── window_details_readable.log"
echo "        └── errors_and_retries.log"
echo "========================================================================"

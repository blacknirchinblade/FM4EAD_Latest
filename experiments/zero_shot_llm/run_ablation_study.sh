#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
#
# Comprehensive Ablation Study Runner
# Tests the configured model set with no_features vs all_features on 96 random buildings
#
# Features:
#   - Dynamic instance scaling based on model size
#   - 12 workers per instance
#   - Model size categorization for ablation analysis
#   - Comprehensive logging and detailed metrics
#
# Usage:
#   ./run_ablation_study.sh                      # Full ablation study (configured models, 96 buildings)
#   ./run_ablation_study.sh --quick              # Quick test (3 models, 24 buildings)
#   ./run_ablation_study.sh --models "llama3:8b mistral:latest"
#

set -e
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$PROJECT_ROOT/scripts/ui.sh"
source "$PROJECT_ROOT/scripts/models.sh"

# Default configuration
NUM_BUILDINGS=96
WINDOW_SIZE=24
SEED=42
OUTPUT_DIR="$PROJECT_ROOT/results/ablation_study"
QUICK_MODE=false
MODELS=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --quick)
            QUICK_MODE=true
            NUM_BUILDINGS=24
            MODELS="qwen3.8:latest llama3:8b deepseek-r1:32b"
            shift
            ;;
        --models)
            MODELS="$2"
            shift 2
            ;;
        --buildings)
            NUM_BUILDINGS="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -h|--help)
            echo "Comprehensive Ablation Study Runner"
            echo ""
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --quick            Quick test mode (3 models, 24 buildings)"
            echo "  --models \"...\"     Specific models to test (space-separated)"
            echo "  --buildings N      Number of random buildings (default: 96)"
            echo "  --seed N           Random seed for building selection (default: 42)"
            echo "  --output DIR       Output directory (default: results/ablation_study)"
            echo "  -h, --help         Show this help"
            echo ""
            echo "Models: ${ALL_MODELS[*]}"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Change to script directory
cd "$(dirname "$0")"

ui_title "Feature ablation study"
ui_field "Buildings" "$NUM_BUILDINGS, chosen at random with seed $SEED"
ui_field "Window" "$WINDOW_SIZE hours"
ui_field "Features" "none and all"
ui_field "Models" "${MODELS:-configured set}"
ui_field "Results" "$OUTPUT_DIR"
echo

if ! curl -s "http://localhost:11434/api/tags" > /dev/null 2>&1; then
    ui_fail "Ollama is not running on port 11434. Start it with: ollama serve"
    exit 1
fi
ui_ok "Ollama is running"
for model in $MODELS; do
    ollama show "$model" > /dev/null 2>&1 || ui_note "$model is not installed and will be downloaded"
done
echo

# Confirm
read -p "Start ablation study? (y/n): " confirm
if [[ "$confirm" != "y" ]]; then
    echo "Aborted."
    exit 0
fi

# Build command
CMD="$PROJECT_ROOT/start.sh experiment ablation --"
CMD="$CMD --num_buildings $NUM_BUILDINGS"
CMD="$CMD --window_size $WINDOW_SIZE"
CMD="$CMD --seed $SEED"
CMD="$CMD --output_dir $OUTPUT_DIR"

if [ -n "$MODELS" ]; then
    CMD="$CMD --models $MODELS"
fi

if [ "$QUICK_MODE" = true ]; then
    CMD="$CMD --quick"
fi

$CMD

ui_ok "Ablation study finished. Results are in $OUTPUT_DIR"

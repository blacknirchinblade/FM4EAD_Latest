#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
#
# Comprehensive Ablation Study Runner
# ===================================
# Tests all 15 models with no_features vs all_features on 96 random buildings
#
# Features:
#   - Dynamic instance scaling based on model size
#   - 12 workers per instance
#   - Model size categorization for ablation analysis
#   - Comprehensive logging and detailed metrics
#
# Usage:
#   ./run_ablation_study.sh                      # Full ablation study (15 models, 96 buildings)
#   ./run_ablation_study.sh --quick              # Quick test (3 models, 24 buildings)
#   ./run_ablation_study.sh --models "llama3:8b mistral:latest"
#

set -e
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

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
            MODELS="llama3:8b mistral:latest deepseek-r1:8b"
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
            echo "Available models (sorted by size):"
            echo "  Tiny:   qwen2.5:0.5b (0.4GB)"
            echo "  Small:  llama3.2:latest (2GB), phi3:latest (2.2GB), gemma3:4b (3.3GB)"
            echo "  Medium: mistral:latest (4.4GB), llama3:8b (4.7GB), llama3:latest (4.7GB),"
            echo "          llama3.1:latest (4.9GB), deepseek-r1:8b (5.2GB) 🧠"
            echo "  Large:  gemma3:12b (8.1GB), phi4-reasoning:14b (11GB) 🧠, mistral-small:latest (14GB)"
            echo "  XLarge: gemma3:27b (17GB), deepseek-r1:32b (19GB) 🧠, qwen2.5:32b (19GB)"
            echo ""
            echo "🧠 = Reasoning model (uses <think> tags)"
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

# Header
echo ""
echo "════════════════════════════════════════════════════════════════════════════════"
echo "           COMPREHENSIVE ABLATION STUDY - LLM ANOMALY DETECTION"
echo "════════════════════════════════════════════════════════════════════════════════"
echo ""

if [ "$QUICK_MODE" = true ]; then
    echo "🚀 QUICK MODE ENABLED"
    echo ""
fi

echo "📊 Configuration:"
echo "   • Buildings: $NUM_BUILDINGS (random selection, seed=$SEED)"
echo "   • Window size: ${WINDOW_SIZE}h"
echo "   • Feature modes: no_features, all_features"
if [ -n "$MODELS" ]; then
    echo "   • Models: $MODELS"
else
    echo "   • Models: ALL 15 models"
fi
echo "   • Output: $OUTPUT_DIR"
echo ""

# Check Ollama
echo "🔍 Checking Ollama..."
if ! curl -s "http://localhost:11434/api/tags" > /dev/null 2>&1; then
    echo "   ✗ Ollama is not running on port 11434"
    echo "   Start with: ollama serve"
    exit 1
fi
echo "   ✓ Ollama is running"

# Count available models
echo ""
echo "📦 Available models:"
if [ -n "$MODELS" ]; then
    for model in $MODELS; do
        if ollama list 2>/dev/null | grep -q "^${model}"; then
            size=$(ollama list 2>/dev/null | grep "^${model}" | awk '{print $3, $4}')
            echo "   ✓ $model ($size)"
        else
            echo "   ✗ $model (NOT FOUND - will be pulled)"
        fi
    done
else
    echo "   (Will use all 15 configured models)"
fi

echo ""

# Estimate time
if [ "$QUICK_MODE" = true ]; then
    ESTIMATE="10-20 minutes"
else
    ESTIMATE="2-4 hours"
fi
echo "⏱️ Estimated time: $ESTIMATE"
echo ""

# Confirm
read -p "Start ablation study? (y/n): " confirm
if [[ "$confirm" != "y" ]]; then
    echo "Aborted."
    exit 0
fi

echo ""
echo "Starting ablation study..."
echo ""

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

# Run
echo "Executing: $CMD"
echo ""
$CMD

echo ""
echo "════════════════════════════════════════════════════════════════════════════════"
echo "                          ABLATION STUDY COMPLETE"
echo "════════════════════════════════════════════════════════════════════════════════"

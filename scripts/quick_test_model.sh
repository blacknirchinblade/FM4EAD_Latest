#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# QUICK SINGLE MODEL TEST
# Tests a single model with minimal configuration for debugging
# Usage: ./quick_test_model.sh <model_name> [prompt_technique]
# Example: ./quick_test_model.sh qwen3.8:latest base

MODEL="${1:-qwen3.8:latest}"
PROMPT="${2:-base}"
BUILDING="1189"
WINDOW=24
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "╔════════════════════════════════════════════════════════════════════════╗"
echo "║                    QUICK MODEL TEST                                     ║"
echo "╚════════════════════════════════════════════════════════════════════════╝"
echo ""
echo "Model: $MODEL"
echo "Prompt Technique: $PROMPT"
echo "Building: $BUILDING"
echo "Window Size: $WINDOW hours"
echo ""

echo ""
echo "Running test..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

"$PROJECT_ROOT/start.sh" experiment run -- \
    --model "$MODEL" \
    --provider ollama \
    --window-size "$WINDOW" \
    --buildings "$BUILDING" \
    --features none \
    --prompt-technique "$PROMPT" \
    --max-windows 2 \
    --output-dir "results/quick_tests/${MODEL//:/_}_${PROMPT}"

EXIT_CODE=$?

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ $EXIT_CODE -eq 0 ]; then
    echo " Test PASSED for $MODEL"
else
    echo " Test FAILED for $MODEL (exit code: $EXIT_CODE)"
fi
echo ""

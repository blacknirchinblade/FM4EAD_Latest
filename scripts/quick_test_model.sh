#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# ============================================================================
# QUICK SINGLE MODEL TEST
# ============================================================================
# Tests a single model with minimal configuration for debugging
# Usage: ./quick_test_model.sh <model_name> [prompt_technique]
# Example: ./quick_test_model.sh qwen2.5:14b base
# ============================================================================

MODEL="${1:-qwen2.5:14b}"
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

# Check if multimodal model
MULTIMODAL_MODELS="qwen2.5vl qwen3-vl gemma3 llama3.2-vision"
for mm in $MULTIMODAL_MODELS; do
    if [[ "$MODEL" == *"$mm"* ]]; then
        echo "⚠️  Detected multimodal model - using multimodal prompt"
        PROMPT="multimodal"
        break
    fi
done

# Check if reasoning model
REASONING_MODELS="deepseek-r1 phi4-reasoning"
for rm in $REASONING_MODELS; do
    if [[ "$MODEL" == *"$rm"* ]]; then
        echo "⚠️  Detected reasoning model - using reasoning prompt"
        PROMPT="reasoning"
        break
    fi
done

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
    echo "✅ Test PASSED for $MODEL"
else
    echo "❌ Test FAILED for $MODEL (exit code: $EXIT_CODE)"
fi
echo ""

#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# ============================================================================
# MODEL TESTING SCRIPT - Quick Test for All Models
# ============================================================================
# Tests each model with a simple 1-building, 1-window test to verify:
# 1. Model is available/downloadable
# 2. Model responds correctly
# 3. Output format is parseable
#
# Run this BEFORE the full experiment to catch issues early
# ============================================================================

set -e
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "╔════════════════════════════════════════════════════════════════════════╗"
echo "║           MODEL TESTING SCRIPT - Quick Validation                       ║"
echo "╚════════════════════════════════════════════════════════════════════════╝"
echo ""
echo "Date: $(date)"
echo "Working Dir: $(pwd)"
echo ""

# Test buildings (just 1 for quick test)
TEST_BUILDING="1189"
WINDOW_SIZE=24
OUTPUT_BASE="results/model_tests"

# Create output directory
mkdir -p "$OUTPUT_BASE"

# Log file
LOG_FILE="${OUTPUT_BASE}/model_test_$(date +%Y%m%d_%H%M%S).log"
echo "Log file: $LOG_FILE"
echo ""

# ============================================================================
# MODEL DEFINITIONS
# ============================================================================

# Standard Text Models (Ollama)
TEXT_MODELS=(
    "qwen2.5:14b"
    "llama3:8b"
    "mistral:7b"
    "falcon3:latest"
    "mistral-small:latest"
    "qwen2-math:latest"
)

# Reasoning Models (Ollama) - use reasoning prompts
REASONING_MODELS=(
    "deepseek-r1:14b"
    "deepseek-r1:8b"
    "phi4-reasoning:14b"
)

# Multimodal Models (Ollama) - require multimodal prompts
MULTIMODAL_MODELS=(
    "qwen2.5vl:32b"
    "llama3.2-vision:11b"
    "gemma3:27b"
)

# Large Models (Ollama) - need more VRAM
LARGE_MODELS=(
    "qwen2.5:32b"
)

# ============================================================================
# TEST FUNCTIONS
# ============================================================================

test_ollama_model() {
    local model=$1
    local prompt_technique=$2
    local model_safe="${model//:/_}"
    model_safe="${model_safe//\//_}"
    
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "🧪 Testing: $model (technique: $prompt_technique)"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    
    # Build command
    local cmd="$PROJECT_ROOT/start.sh experiment run -- \
        --model '$model' \
        --provider ollama \
        --window-size $WINDOW_SIZE \
        --buildings '$TEST_BUILDING' \
        --features none \
        --prompt-technique $prompt_technique \
        --max-windows 3 \
        --last-percent 30 \
        --output-dir '${OUTPUT_BASE}/test_${model_safe}'"
    
    # Use script command to preserve TTY for rich progress bars
    if command -v script &> /dev/null; then
        script -q -c "$cmd" /dev/null 2>&1 | tee -a "$LOG_FILE"
    else
        eval $cmd 2>&1 | tee -a "$LOG_FILE"
    fi
    
    local exit_code=$?
    
    if [ $exit_code -eq 0 ]; then
        echo "✅ $model - PASSED"
        echo "$model,ollama,$prompt_technique,PASSED" >> "${OUTPUT_BASE}/test_results.csv"
    else
        echo "❌ $model - FAILED (exit code: $exit_code)"
        echo "$model,ollama,$prompt_technique,FAILED" >> "${OUTPUT_BASE}/test_results.csv"
    fi
    echo ""
    
    return $exit_code
}



# ============================================================================
# MAIN TESTING LOOP
# ============================================================================

# Initialize results file
echo "model,provider,prompt_technique,status" > "${OUTPUT_BASE}/test_results.csv"

echo ""
echo "╔════════════════════════════════════════════════════════════════════════╗"
echo "║                     PHASE 1: TEXT MODELS                               ║"
echo "╚════════════════════════════════════════════════════════════════════════╝"
echo ""

for model in "${TEXT_MODELS[@]}"; do
    test_ollama_model "$model" "base" || true
done

echo ""
echo "╔════════════════════════════════════════════════════════════════════════╗"
echo "║                   PHASE 2: REASONING MODELS                            ║"
echo "╚════════════════════════════════════════════════════════════════════════╝"
echo ""

for model in "${REASONING_MODELS[@]}"; do
    test_ollama_model "$model" "reasoning" || true
done

echo ""
echo "╔════════════════════════════════════════════════════════════════════════╗"
echo "║                   PHASE 3: MULTIMODAL MODELS                           ║"
echo "╚════════════════════════════════════════════════════════════════════════╝"
echo ""

for model in "${MULTIMODAL_MODELS[@]}"; do
    test_ollama_model "$model" "multimodal" || true
done

echo ""
echo "╔════════════════════════════════════════════════════════════════════════╗"
echo "║                     PHASE 4: LARGE MODELS                              ║"
echo "╚════════════════════════════════════════════════════════════════════════╝"
echo ""

for model in "${LARGE_MODELS[@]}"; do
    test_ollama_model "$model" "base" || true
done



# ============================================================================
# SUMMARY
# ============================================================================

echo ""
echo "╔════════════════════════════════════════════════════════════════════════╗"
echo "║                         TEST SUMMARY                                    ║"
echo "╚════════════════════════════════════════════════════════════════════════╝"
echo ""

echo "Results saved to: ${OUTPUT_BASE}/test_results.csv"
echo ""
cat "${OUTPUT_BASE}/test_results.csv"

echo ""
echo "Full log: $LOG_FILE"
echo ""

# Count pass/fail
PASSED=$(grep -c "PASSED" "${OUTPUT_BASE}/test_results.csv" 2>/dev/null || echo "0")
FAILED=$(grep -c "FAILED" "${OUTPUT_BASE}/test_results.csv" 2>/dev/null || echo "0")
TOTAL=$((PASSED + FAILED))

echo "Summary: $PASSED/$TOTAL models passed"

if [ "$FAILED" -gt 0 ]; then
    echo ""
    echo "⚠️  Some models failed. Check the log for details."
    echo "   You may need to pull models first: ollama pull <model_name>"
fi

echo ""
echo "✅ Model testing complete!"

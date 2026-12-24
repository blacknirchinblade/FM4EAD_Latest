#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# ============================================================================
# COMPREHENSIVE LLM EXPERIMENT SCRIPT
# ============================================================================
# Full experiment suite for LLM-based building energy anomaly detection.
# 
# EXPERIMENTS:
#   1. Window Size Analysis (7 window sizes × models)
#   2. Feature Ablation Study (9 feature combos × models)
#   3. Prompt Technique Comparison (4+ techniques × models)
#   4. Prompt × Feature Matrix (selected combos)
#   5. DL-LLM Comparison (last 30% data, all buildings)
#
# MODELS (All Ollama):
#   - Text: qwen2.5:14b, llama3:8b, mistral:7b, falcon3, mistral-small, qwen2-math
#   - Reasoning: deepseek-r1:14b, deepseek-r1:8b, phi4-reasoning:14b
#   - Multimodal: qwen2.5vl:32b, llama3.2-vision:11b, gemma3:27b
#   - Large: qwen2.5:32b
#
# TOP 5 BUILDINGS: 1189, 1110, 1319, 1258, 439
# ============================================================================

set -e
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ============================================================================
# CONFIGURATION
# ============================================================================

# Top 5 buildings by anomaly count
TOP5_BUILDINGS="1189"

# All buildings for DL comparison
ALL_BUILDINGS="all"

# Temporal filter for DL comparison (last 30%)
LAST_PERCENT=30

# Base output directory
OUTPUT_BASE="results_1_building/comprehensive_experiments"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Window sizes
WINDOW_SIZES=(48 72 96 120 144 168)

# Feature combinations (9 total)
FEATURE_COMBOS=(
    "none"                                              # 1. Baseline
    "building_characteristics"                           # 2. Building only
    "temporal"                                           # 3. Temporal only
    "environmental"                                      # 4. Environmental only
    "building_characteristics,temporal"                  # 5. Building + Temporal
    "building_characteristics,environmental"             # 6. Building + Environmental
    "temporal,environmental"                             # 7. Temporal + Environmental
    "building_characteristics,temporal,environmental"    # 8. All categories
    "all"                                               # 9. All + Engineered
)

# Prompt techniques
BASE_PROMPTS=("base" "chain_of_thought")
FEW_SHOT_COUNTS=(1 3 5)
REASONING_VARIANTS=("universal" "compact" "structured")

# ============================================================================
# MODEL DEFINITIONS
# ============================================================================

# Text models (use base, chain_of_thought, few_shot prompts)
TEXT_MODELS=(
    "qwen2.5:14b"
    "llama3:8b"
    "llama3.2:latest"
    "mistral:7b"
    "falcon3:latest"
    "mistral-small:latest"
    "qwen2-math:latest"
    "gpt-oss:20b"
    "chevalblanc/gpt-4o-mini:latest"
)

# Reasoning models (use reasoning prompts)
REASONING_MODELS=(
    "deepseek-r1:14b"
    "phi4-reasoning:14b"
)

# Multimodal models (use multimodal prompts)
MULTIMODAL_MODELS=(
    "llama3.2-vision:11b"
    "gemma3:27b"
    "gemma3:12b"
)

# Large models (use base prompts, need more VRAM)
LARGE_MODELS=(
    "qwen2.5:32b"
)

# ============================================================================
# LOGGING
# ============================================================================

LOG_DIR="${OUTPUT_BASE}/logs"
mkdir -p "$LOG_DIR"
MAIN_LOG="${LOG_DIR}/experiment_${TIMESTAMP}.log"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$MAIN_LOG"
}

log_section() {
    echo "" | tee -a "$MAIN_LOG"
    echo "╔════════════════════════════════════════════════════════════════════════╗" | tee -a "$MAIN_LOG"
    echo "║ $1" | tee -a "$MAIN_LOG"
    echo "╚════════════════════════════════════════════════════════════════════════╝" | tee -a "$MAIN_LOG"
    echo "" | tee -a "$MAIN_LOG"
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

safe_model_name() {
    local model=$1
    echo "${model//:/_}" | sed 's/\//_/g'
}

run_experiment() {
    local model=$1
    local provider=$2
    local prompt_technique=$3
    local features=$4
    local window_size=$5
    local buildings=$6
    local output_suffix=$7
    local extra_args=$8
    
    local model_safe=$(safe_model_name "$model")
    local features_safe="${features//,/_}"
    local output_dir="${OUTPUT_BASE}/${output_suffix}/${model_safe}_ws${window_size}_feat_${features_safe}_${prompt_technique}"
    
    log "Running: model=$model, technique=$prompt_technique, features=$features, window=$window_size"
    
    local cmd="$PROJECT_ROOT/start.sh experiment run -- \
        --model '$model' \
        --provider $provider \
        --window-size $window_size \
        --buildings '$buildings' \
        --features '$features' \
        --prompt-technique $prompt_technique \
        --output-dir '$output_dir' \
        $extra_args"
    
    log "Command: $cmd"
    
    # Use script command to preserve TTY for rich progress bars
    # Falls back to direct execution if script command fails
    if command -v script &> /dev/null; then
        script -q -c "$cmd" /dev/null 2>&1 | tee -a "$MAIN_LOG" || {
            log "⚠️  Experiment failed for $model with $prompt_technique"
            return 1
        }
    else
        eval $cmd 2>&1 | tee -a "$MAIN_LOG" || {
            log "⚠️  Experiment failed for $model with $prompt_technique"
            return 1
        }
    fi
    
    log "✅ Completed: $output_dir"
}

# ============================================================================
# EXPERIMENT 1: WINDOW SIZE ANALYSIS (Top 5 Buildings)
# ============================================================================

run_exp1_window_size() {
    log_section "EXPERIMENT 1: WINDOW SIZE ANALYSIS (Top 5 Buildings)"
    
    local output_suffix="exp1_window_size"
    
    # Text models with base prompt
    for model in "${TEXT_MODELS[@]}"; do
        for ws in "${WINDOW_SIZES[@]}"; do
            run_experiment "$model" "ollama" "base" "none" "$ws" "$TOP5_BUILDINGS" "$output_suffix" "" || true
        done
    done
    
    # Reasoning models
    for model in "${REASONING_MODELS[@]}"; do
        for ws in "${WINDOW_SIZES[@]}"; do
            run_experiment "$model" "ollama" "reasoning" "none" "$ws" "$TOP5_BUILDINGS" "$output_suffix" "" || true
        done
    done
    
    # Multimodal models
    for model in "${MULTIMODAL_MODELS[@]}"; do
        for ws in "${WINDOW_SIZES[@]}"; do
            run_experiment "$model" "ollama" "multimodal" "none" "$ws" "$TOP5_BUILDINGS" "$output_suffix" "" || true
        done
    done
    
    # Large models
    for model in "${LARGE_MODELS[@]}"; do
        for ws in "${WINDOW_SIZES[@]}"; do
            run_experiment "$model" "ollama" "base" "none" "$ws" "$TOP5_BUILDINGS" "$output_suffix" "" || true
        done
    done
    
    log "✅ Experiment 1 completed"
}

# ============================================================================
# EXPERIMENT 2: FEATURE ABLATION (Top 5 Buildings, fixed window=24h)
# ============================================================================

run_exp2_feature_ablation() {
    log_section "EXPERIMENT 2: FEATURE ABLATION STUDY (Top 5 Buildings)"
    
    local output_suffix="exp2_features"
    local ws=24
    
    # Text models
    for model in "${TEXT_MODELS[@]}"; do
        for feat in "${FEATURE_COMBOS[@]}"; do
            run_experiment "$model" "ollama" "base" "$feat" "$ws" "$TOP5_BUILDINGS" "$output_suffix" "" || true
        done
    done
    
    # Reasoning models
    for model in "${REASONING_MODELS[@]}"; do
        for feat in "${FEATURE_COMBOS[@]}"; do
            run_experiment "$model" "ollama" "reasoning" "$feat" "$ws" "$TOP5_BUILDINGS" "$output_suffix" "" || true
        done
    done
    
    # Multimodal models
    for model in "${MULTIMODAL_MODELS[@]}"; do
        for feat in "${FEATURE_COMBOS[@]}"; do
            run_experiment "$model" "ollama" "multimodal" "$feat" "$ws" "$TOP5_BUILDINGS" "$output_suffix" "" || true
        done
    done
    
    log "✅ Experiment 2 completed"
}

# ============================================================================
# EXPERIMENT 3: PROMPT TECHNIQUE COMPARISON (Top 5 Buildings)
# ============================================================================

run_exp3_prompts() {
    log_section "EXPERIMENT 3: PROMPT TECHNIQUE COMPARISON (Top 5 Buildings)"
    
    local output_suffix="exp3_prompts"
    local ws=24
    
    # 3A: Base and Chain-of-Thought for text models
    log "--- 3A: Base and Chain-of-Thought Prompts ---"
    for model in "${TEXT_MODELS[@]}"; do
        for prompt in "${BASE_PROMPTS[@]}"; do
            run_experiment "$model" "ollama" "$prompt" "none" "$ws" "$TOP5_BUILDINGS" "$output_suffix" "" || true
        done
    done
    
    # 3B: Few-shot with varying example counts
    log "--- 3B: Few-Shot Prompts (1, 3, 5 examples) ---"
    for model in "${TEXT_MODELS[@]}"; do
        for num_shot in "${FEW_SHOT_COUNTS[@]}"; do
            run_experiment "$model" "ollama" "few_shot" "none" "$ws" "$TOP5_BUILDINGS" "${output_suffix}/few_shot_${num_shot}" "--num-few-shot $num_shot" || true
        done
    done
    
    # 3C: Reasoning variants
    log "--- 3C: Reasoning Prompt Variants ---"
    for model in "${REASONING_MODELS[@]}"; do
        for variant in "${REASONING_VARIANTS[@]}"; do
            run_experiment "$model" "ollama" "reasoning" "none" "$ws" "$TOP5_BUILDINGS" "${output_suffix}/reasoning_${variant}" "--reasoning-variant $variant" || true
        done
    done
    
    # 3D: Multimodal prompts
    log "--- 3D: Multimodal Prompts ---"
    for model in "${MULTIMODAL_MODELS[@]}"; do
        run_experiment "$model" "ollama" "multimodal" "none" "$ws" "$TOP5_BUILDINGS" "${output_suffix}/multimodal" "" || true
    done
    
    log "✅ Experiment 3 completed"
}

# ============================================================================
# EXPERIMENT 4: COMBINED PROMPT × FEATURE MATRIX (Top 5 Buildings)
# ============================================================================

run_exp4_prompt_feature_matrix() {
    log_section "EXPERIMENT 4: PROMPT × FEATURE MATRIX (Top 5 Buildings)"
    
    local output_suffix="exp4_prompt_feature_matrix"
    local ws=24
    
    # Selected features for matrix (reduce combinations)
    local selected_features=("none" "building_characteristics" "temporal" "all")
    local selected_prompts=("base" "chain_of_thought")
    
    # Text models: all prompt × feature combinations
    for model in "${TEXT_MODELS[@]}"; do
        for prompt in "${selected_prompts[@]}"; do
            for feat in "${selected_features[@]}"; do
                run_experiment "$model" "ollama" "$prompt" "$feat" "$ws" "$TOP5_BUILDINGS" "$output_suffix" "" || true
            done
        done
        
        # Also test few-shot with features
        for num_shot in 3; do
            for feat in "${selected_features[@]}"; do
                run_experiment "$model" "ollama" "few_shot" "$feat" "$ws" "$TOP5_BUILDINGS" "${output_suffix}/few_shot_${num_shot}" "--num-few-shot $num_shot" || true
            done
        done
    done
    
    # Reasoning models with features
    for model in "${REASONING_MODELS[@]}"; do
        for feat in "${selected_features[@]}"; do
            run_experiment "$model" "ollama" "reasoning" "$feat" "$ws" "$TOP5_BUILDINGS" "$output_suffix" "" || true
        done
    done
    
    # Multimodal models with features
    for model in "${MULTIMODAL_MODELS[@]}"; do
        for feat in "${selected_features[@]}"; do
            run_experiment "$model" "ollama" "multimodal" "$feat" "$ws" "$TOP5_BUILDINGS" "$output_suffix" "" || true
        done
    done
    
    log "✅ Experiment 4 completed"
}

# ============================================================================
# EXPERIMENT 5: DL-LLM COMPARISON (All 406 Buildings, Last 30%)
# ============================================================================

run_exp5_dl_comparison() {
    log_section "EXPERIMENT 5: DL-LLM COMPARISON (All 406 Buildings, Last 30%)"
    
    local output_suffix="exp5_dl_comparison"
    local ws=24  # Window size fixed to 24 hours
    
    # ALL MODELS - Text, Reasoning, Multimodal, Large
    # Using ALL models for comprehensive comparison
    
    # 5A: Text models with all prompt techniques and feature contexts
    log "--- 5A: Text Models ---"
    for model in "${TEXT_MODELS[@]}"; do
        for prompt in "${BASE_PROMPTS[@]}"; do
            for feat in "${FEATURE_COMBOS[@]}"; do
                run_experiment "$model" "ollama" "$prompt" "$feat" "$ws" "$ALL_BUILDINGS" "${output_suffix}/text_models" "--last-percent $LAST_PERCENT" || true
            done
        done
    done
    
    # 5B: Reasoning models with reasoning prompts and feature contexts
    log "--- 5B: Reasoning Models ---"
    for model in "${REASONING_MODELS[@]}"; do
        for variant in "${REASONING_VARIANTS[@]}"; do
            for feat in "${FEATURE_COMBOS[@]}"; do
                run_experiment "$model" "ollama" "reasoning" "$feat" "$ws" "$ALL_BUILDINGS" "${output_suffix}/reasoning_models" "--last-percent $LAST_PERCENT --reasoning-variant $variant" || true
            done
        done
    done
    
    # 5C: Multimodal models with multimodal prompts and feature contexts
    log "--- 5C: Multimodal Models ---"
    for model in "${MULTIMODAL_MODELS[@]}"; do
        for feat in "${FEATURE_COMBOS[@]}"; do
            run_experiment "$model" "ollama" "multimodal" "$feat" "$ws" "$ALL_BUILDINGS" "${output_suffix}/multimodal_models" "--last-percent $LAST_PERCENT" || true
        done
    done
    
    # 5D: Large models with base prompts and feature contexts
    log "--- 5D: Large Models ---"
    for model in "${LARGE_MODELS[@]}"; do
        for feat in "${FEATURE_COMBOS[@]}"; do
            run_experiment "$model" "ollama" "base" "$feat" "$ws" "$ALL_BUILDINGS" "${output_suffix}/large_models" "--last-percent $LAST_PERCENT" || true
        done
    done
    
    log "✅ Experiment 5 completed"
}

# ============================================================================
# MAIN EXECUTION
# ============================================================================

main() {
    log_section "COMPREHENSIVE LLM EXPERIMENT SUITE"
    log "Start time: $(date)"
    log "Output directory: $OUTPUT_BASE"
    log "Top 5 buildings: $TOP5_BUILDINGS"
    log ""
    
    # Create output directory
    mkdir -p "$OUTPUT_BASE"
    
    # Parse command line arguments
    local run_all=true
    local experiments=()
    
    while [[ $# -gt 0 ]]; do
        case $1 in
            --exp1) experiments+=("1"); run_all=false; shift ;;
            --exp2) experiments+=("2"); run_all=false; shift ;;
            --exp3) experiments+=("3"); run_all=false; shift ;;
            --exp4) experiments+=("4"); run_all=false; shift ;;
            --exp5) experiments+=("5"); run_all=false; shift ;;
            --all) run_all=true; shift ;;
            --help)
                echo "Usage: $0 [options]"
                echo "Options:"
                echo "  --exp1    Run Experiment 1: Window Size Analysis"
                echo "  --exp2    Run Experiment 2: Feature Ablation"
                echo "  --exp3    Run Experiment 3: Prompt Techniques"
                echo "  --exp4    Run Experiment 4: Prompt × Feature Matrix"
                echo "  --exp5    Run Experiment 5: DL-LLM Comparison (all buildings)"
                echo "  --all     Run all experiments (default)"
                exit 0
                ;;
            *) echo "Unknown option: $1"; exit 1 ;;
        esac
    done
    
    if [ "$run_all" = true ]; then
        experiments=("1" "2" "3" "4" "5")
    fi
    
    # Run selected experiments
    for exp in "${experiments[@]}"; do
        case $exp in
            1) run_exp1_window_size ;;
            2) run_exp2_feature_ablation ;;
            3) run_exp3_prompts ;;
            4) run_exp4_prompt_feature_matrix ;;
            5) run_exp5_dl_comparison ;;
        esac
    done
    
    log_section "EXPERIMENT SUITE COMPLETED"
    log "End time: $(date)"
    log "Results saved to: $OUTPUT_BASE"
    log "Main log: $MAIN_LOG"
}

# Run main
main "$@"

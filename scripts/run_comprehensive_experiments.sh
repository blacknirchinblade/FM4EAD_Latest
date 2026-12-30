#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# COMPREHENSIVE LLM EXPERIMENT SCRIPT
# Full experiment suite for LLM-based building energy anomaly detection.
#
# EXPERIMENTS:
#   1. Window Size Analysis (7 window sizes × models)
#   2. Feature Ablation Study (9 feature combos × models)
#   3. Prompt Technique Comparison (4+ techniques × models)
#   4. Prompt × Feature Matrix (selected combos)
#   5. DL-LLM Comparison (last 30% data, all buildings)
#   6. Meter Index Prompt (24/48/72h, thinking off and on, all buildings)
#
# MODELS: see scripts/models.sh
#
# TOP 5 BUILDINGS: 1189, 1110, 1319, 1258, 439

set -eo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/scripts/models.sh"
source "$PROJECT_ROOT/scripts/ui.sh"

# CONFIGURATION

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

# Meter index prompt settings (experiment 6)
METER_MODELS=("${ALL_MODELS[@]}")
METER_WINDOWS="24 48 72"
METER_MAX_BUILDINGS=""
METER_THINKING="both"
METER_NORMAL_WINDOWS="off"

FAILED_RUNS=()

# LOGGING

LOG_DIR="${OUTPUT_BASE}/logs"
MAIN_LOG="${LOG_DIR}/experiment_${TIMESTAMP}.log"

log_file_only() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" >> "$MAIN_LOG"
}

log() {
    log_file_only "$1"
    ui_note "$1"
}

log_section() {
    log_file_only "$1"
    ui_title "$1"
}

# HELPER FUNCTIONS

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

    local command=("$PROJECT_ROOT/start.sh" experiment run --
        --model "$model" --provider "$provider" --window-size "$window_size"
        --features "$features" --prompt-technique "$prompt_technique"
        --output-dir "$output_dir" --api-sleep 0 --resume)
    # Without --buildings the runner uses every building
    [[ "$buildings" == "all" ]] || command+=(--buildings "$buildings")
    # extra_args holds simple space-separated options
    command+=($extra_args)

    ui_step "$model, $prompt_technique prompt, ${window_size}h, features: $features"
    log_file_only "Command: ${command[*]}"
    if ui_run_logged "$MAIN_LOG" "${command[@]}"; then
        log_file_only "Completed: $output_dir"
    else
        log_file_only "Failed: $output_dir"
        ui_fail "$model did not finish; continuing with the next run"
        FAILED_RUNS+=("$output_dir")
        return 1
    fi
}

# EXPERIMENT 1: WINDOW SIZE ANALYSIS (Top 5 Buildings)

run_exp1_window_size() {
    log_section "Experiment 1: window size"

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

    log "Experiment 1 finished"
}

# EXPERIMENT 2: FEATURE ABLATION (Top 5 Buildings, fixed window=24h)

run_exp2_feature_ablation() {
    log_section "Experiment 2: feature ablation"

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

    log "Experiment 2 finished"
}

# EXPERIMENT 3: PROMPT TECHNIQUE COMPARISON (Top 5 Buildings)

run_exp3_prompts() {
    log_section "Experiment 3: prompt techniques"

    local output_suffix="exp3_prompts"
    local ws=24

    # 3A: Base and Chain-of-Thought for text models
    log "Base and Chain-of-Thought Prompts"
    for model in "${TEXT_MODELS[@]}"; do
        for prompt in "${BASE_PROMPTS[@]}"; do
            run_experiment "$model" "ollama" "$prompt" "none" "$ws" "$TOP5_BUILDINGS" "$output_suffix" "" || true
        done
    done

    # 3B: Few-shot with varying example counts
    log "Few-Shot Prompts (1, 3, 5 examples)"
    for model in "${TEXT_MODELS[@]}"; do
        for num_shot in "${FEW_SHOT_COUNTS[@]}"; do
            run_experiment "$model" "ollama" "few_shot" "none" "$ws" "$TOP5_BUILDINGS" "${output_suffix}/few_shot_${num_shot}" "--num-few-shot $num_shot" || true
        done
    done

    # 3C: Reasoning variants
    log "Reasoning Prompt Variants"
    for model in "${REASONING_MODELS[@]}"; do
        for variant in "${REASONING_VARIANTS[@]}"; do
            run_experiment "$model" "ollama" "reasoning" "none" "$ws" "$TOP5_BUILDINGS" "${output_suffix}/reasoning_${variant}" "--reasoning-variant $variant" || true
        done
    done

    # 3D: Multimodal prompts
    log "Multimodal Prompts"
    for model in "${MULTIMODAL_MODELS[@]}"; do
        run_experiment "$model" "ollama" "multimodal" "none" "$ws" "$TOP5_BUILDINGS" "${output_suffix}/multimodal" "" || true
    done

    log "Experiment 3 finished"
}

# EXPERIMENT 4: COMBINED PROMPT × FEATURE MATRIX (Top 5 Buildings)

run_exp4_prompt_feature_matrix() {
    log_section "Experiment 4: prompts and features"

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

    log "Experiment 4 finished"
}

# EXPERIMENT 5: DL-LLM COMPARISON (All 406 Buildings, Last 30%)

run_exp5_dl_comparison() {
    log_section "Experiment 5: all buildings, last ${LAST_PERCENT}% of data"

    local output_suffix="exp5_dl_comparison"
    local ws=24  # Window size fixed to 24 hours

    # ALL MODELS - Text, Reasoning, Multimodal, Large
    # Using ALL models for comprehensive comparison

    # 5A: Text models with all prompt techniques and feature contexts
    log "Text Models"
    for model in "${TEXT_MODELS[@]}"; do
        for prompt in "${BASE_PROMPTS[@]}"; do
            for feat in "${FEATURE_COMBOS[@]}"; do
                run_experiment "$model" "ollama" "$prompt" "$feat" "$ws" "$ALL_BUILDINGS" "${output_suffix}/text_models" "--last-percent $LAST_PERCENT" || true
            done
        done
    done

    # 5B: Reasoning models with reasoning prompts and feature contexts
    log "Reasoning Models"
    for model in "${REASONING_MODELS[@]}"; do
        for variant in "${REASONING_VARIANTS[@]}"; do
            for feat in "${FEATURE_COMBOS[@]}"; do
                run_experiment "$model" "ollama" "reasoning" "$feat" "$ws" "$ALL_BUILDINGS" "${output_suffix}/reasoning_models" "--last-percent $LAST_PERCENT --reasoning-variant $variant" || true
            done
        done
    done

    # 5C: Multimodal models with multimodal prompts and feature contexts
    log "Multimodal Models"
    for model in "${MULTIMODAL_MODELS[@]}"; do
        for feat in "${FEATURE_COMBOS[@]}"; do
            run_experiment "$model" "ollama" "multimodal" "$feat" "$ws" "$ALL_BUILDINGS" "${output_suffix}/multimodal_models" "--last-percent $LAST_PERCENT" || true
        done
    done

    # 5D: Large models with base prompts and feature contexts
    log "Large Models"
    for model in "${LARGE_MODELS[@]}"; do
        for feat in "${FEATURE_COMBOS[@]}"; do
            run_experiment "$model" "ollama" "base" "$feat" "$ws" "$ALL_BUILDINGS" "${output_suffix}/large_models" "--last-percent $LAST_PERCENT" || true
        done
    done

    log "Experiment 5 finished"
}

# EXPERIMENT 6: METER INDEX PROMPT (All buildings, thinking off and on)

run_exp6_meter_index() {
    log_section "Experiment 6: meter-only prompt, all buildings"

    for model in "${METER_MODELS[@]}"; do
        if ! ui_run_logged "$MAIN_LOG" env THINKING="$METER_THINKING" NORMAL_WINDOWS="$METER_NORMAL_WINDOWS" \
                "$PROJECT_ROOT/experiments/zero_shot_llm/run_all_buildings.sh" \
                "$model" "$METER_WINDOWS" ${METER_MAX_BUILDINGS:+"$METER_MAX_BUILDINGS"}; then
            log_file_only "Failed: experiment 6, $model"
            FAILED_RUNS+=("experiment 6: $model")
        fi
    done

    log "Experiment 6 finished"
}

# MAIN EXECUTION

usage() {
    cat <<'HELP'
Run the LLM experiment suite. Run the same command again to continue after an interruption.

Usage
  run_comprehensive_experiments.sh [experiments] [options]

Experiments (default: all)
  --exp1    Window size
  --exp2    Feature ablation
  --exp3    Prompt techniques
  --exp4    Prompts and features
  --exp5    All buildings, last 30% of data
  --exp6    Meter-only prompt, all buildings, 24/48/72 hours
  --all     Every experiment

Options for experiment 6
  --models "A B"       Models to run (default: every model in scripts/models.sh)
  --windows "24 48"    Window sizes in hours (default: 24 48 72)
  --max-buildings N    First N buildings only (default: all)
  --thinking MODE      off, on, or both (default: both)
  --normal-windows N   Also test normal windows: 10 per building, 10%, or all (default: off)

Example
  run_comprehensive_experiments.sh --exp6 --models "qwen3.8:latest gemma4:12b" --max-buildings 2
HELP
}

main() {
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
            --exp6) experiments+=("6"); run_all=false; shift ;;
            --all) run_all=true; shift ;;
            --models) read -r -a METER_MODELS <<< "$2"; shift 2 ;;
            --windows) METER_WINDOWS="$2"; shift 2 ;;
            --max-buildings) METER_MAX_BUILDINGS="$2"; shift 2 ;;
            --thinking) METER_THINKING="$2"; shift 2 ;;
            --normal-windows) METER_NORMAL_WINDOWS="$2"; shift 2 ;;
            -h|--help) usage; exit 0 ;;
            *) ui_fail "Unknown option: $1 (see --help)"; exit 2 ;;
        esac
    done

    if [ "$run_all" = true ]; then
        experiments=("1" "2" "3" "4" "5" "6")
    fi

    mkdir -p "$LOG_DIR"
    ui_title "LLM experiments"
    ui_field "Experiments" "${experiments[*]}"
    ui_field "Results" "$OUTPUT_BASE/ (experiment 6: results/meter_indices_v2_types_time/)"
    ui_field "Log" "$MAIN_LOG"

    # Run selected experiments
    for exp in "${experiments[@]}"; do
        case $exp in
            1) run_exp1_window_size ;;
            2) run_exp2_feature_ablation ;;
            3) run_exp3_prompts ;;
            4) run_exp4_prompt_feature_matrix ;;
            5) run_exp5_dl_comparison ;;
            6) run_exp6_meter_index ;;
        esac
    done

    echo
    local locations="Results: $PROJECT_ROOT/$OUTPUT_BASE
Experiment 6: $PROJECT_ROOT/results/meter_indices_v2_types_time
Log: $PROJECT_ROOT/$MAIN_LOG"
    if (( ${#FAILED_RUNS[@]} )); then
        send_alert "Experiments ended: ${#FAILED_RUNS[@]} runs did not finish" \
            "Run the same command again to continue."$'\n\n'"$(printf '%s\n' "Did not finish:" "${FAILED_RUNS[@]}")"$'\n\n'"$locations" --status failed
        ui_fail "${#FAILED_RUNS[@]} runs did not finish. Run the same command again to continue them:"
        printf '    %s\n' "${FAILED_RUNS[@]}" >&2
        exit 1
    fi
    send_alert "All selected experiments" "$locations" --status all
    ui_ok "All selected experiments finished."
}

# Run main
main "$@"

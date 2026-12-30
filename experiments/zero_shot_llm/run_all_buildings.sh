#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# Run the meter-only prompt (meter_indices_v2_types_time) on all buildings for one model.

set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${PROJECT_ROOT}/scripts/ui.sh"

usage() {
    cat <<'HELP'
Run the meter-only prompt on all buildings for one model.

Usage
  run_all_buildings.sh [model] ["windows"] [max_buildings]
  run_all_buildings.sh --model NAME [runner options...]

Examples
  run_all_buildings.sh                              qwen3.8:latest, 24 48 72 hours, all buildings
  run_all_buildings.sh gemma4:12b                   Another model
  run_all_buildings.sh gemma4:12b "6 24 96" 2       Any window sizes in hours, first 2 buildings
  THINKING=off run_all_buildings.sh gemma4:12b      One thinking mode: off, on, or both (default)
  NORMAL_WINDOWS=10 run_all_buildings.sh            Also test 10 normal windows per building
                                                    (or 10%, or all; default: off)
  SEED=none run_all_buildings.sh                    No fixed random seed (default: 42)
  PARALLEL=1 run_all_buildings.sh                   One window at a time (or another number; default:
                                                    auto, as many at once as fit on the GPU)
  BUILDINGS="1,18" run_all_buildings.sh             Chosen building IDs
  ALERT_EMAIL=me@example.com run_all_buildings.sh   Email when a window size fails or the model finishes
                                                    (needs a sending account: ./start.sh alerts)
  OUTPUT_ROOT=results/trial run_all_buildings.sh    Another results folder

A window size that crashes is started again, up to 3 attempts in total.
Models run only on the GPU. One that does not fit completely is skipped.
Run the same command again to continue after an interruption.
For every runner option: ./start.sh experiment run -- --help
HELP
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    -*) exec "${PROJECT_ROOT}/start.sh" experiment run -- "$@" ;;
esac
if (( $# > 3 )); then
    ui_fail 'Expected at most 3 arguments. Put window sizes in quotes, such as "24 48 72".'
    exit 2
fi

MODEL="${1:-qwen3.8:latest}"
read -r -a WINDOWS <<< "${2:-24 48 72}"
MAX_BUILDINGS="${3:-}"
THINKING="${THINKING:-both}"
NORMAL_WINDOWS="${NORMAL_WINDOWS:-off}"
BUILDINGS="${BUILDINGS:-}"
SEED="${SEED:-42}"
PARALLEL="${PARALLEL:-auto}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/meter_indices_v2_types_time}"

ui_title "Meter-only prompt on all buildings"
ui_field "Model" "$MODEL"
ui_field "Windows" "${WINDOWS[*]} hours"
ui_field "Buildings" "${BUILDINGS:-${MAX_BUILDINGS:-all}}"
ui_field "Thinking" "$THINKING"
ui_field "Normal windows" "$NORMAL_WINDOWS"
ui_field "Results" "${OUTPUT_ROOT}/"

ATTEMPTS=3
[[ "$OUTPUT_ROOT" == /* ]] && RESTART_LOG="$OUTPUT_ROOT/restarts.log" || RESTART_LOG="$PROJECT_ROOT/$OUTPUT_ROOT/restarts.log"
restarts=0
too_large=0
failed=()
for i in "${!WINDOWS[@]}"; do
    window="${WINDOWS[$i]}"
    ui_step "Window ${window}h ($((i + 1)) of ${#WINDOWS[@]})"
    command=("${PROJECT_ROOT}/start.sh" experiment run --
        --model "$MODEL" --provider ollama --window-size "$window"
        --features none --prompt-technique base --prompt-profile meter_indices_v2_types_time
        --explanation-needed --thinking "$THINKING" --normal-windows "$NORMAL_WINDOWS" --seed "$SEED" --parallel-windows "$PARALLEL" --api-sleep 0 --resume
        --output-dir "${OUTPUT_ROOT}/ws${window}")
    [[ -z "$MAX_BUILDINGS" ]] || command+=(--max-buildings "$MAX_BUILDINGS")
    [[ -z "$BUILDINGS" ]] || command+=(--buildings "$BUILDINGS")
    # A random crash must not skip a window size; --resume keeps the finished buildings.
    # Ctrl+C (130), wrong options (2) and a model too large for the GPU (4) are not tried again.
    for (( attempt = 1; ; attempt++ )); do
        code=0
        RUN_POSITION="${RUN_POSITION:+$RUN_POSITION, }window size $((i + 1)) of ${#WINDOWS[@]}" "${command[@]}" || code=$?
        export ENERGY_CPU_TESTED=1  # The first window size tested the CPU for all of them
        (( code != 0 && code != 130 && code != 2 && code != 4 && attempt < ATTEMPTS )) || break
        restarts=$((restarts + 1))
        if [[ -t 0 && -t 1 ]]; then  # A crash can leave the terminal in full-screen mode
            stty sane || true
            printf '\e[?1049l\e[?25h'
        fi
        mkdir -p "$(dirname "$RESTART_LOG")"
        printf '%s  %s  %sh  attempt %s ended with code %s\n' "$(date '+%F %T')" "$MODEL" "$window" "$attempt" "$code" >> "$RESTART_LOG"
        ui_note "${window}h stopped unexpectedly. Starting it again (attempt $((attempt + 1)) of ${ATTEMPTS}); finished buildings are kept."
        ui_busy "Starting again in a moment" sleep "${RETRY_WAIT:-5}"
    done
    if (( code == 130 )); then
        ui_note "Stopped. Finished buildings are saved; run the same command again to continue."
        exit 130
    fi
    if (( code != 0 )); then
        failed+=("${window}h")
        reason="Run the same command again to continue."
        if (( code == 4 )); then
            too_large=$((too_large + 1))
            reason="The model does not fit completely on the GPU, so it was skipped."
        fi
        send_alert "${MODEL}, ${window}h did not finish" "$reason" --status failed \
            --results "$OUTPUT_ROOT" --model "$MODEL"
    fi
done

echo
if (( restarts )); then
    ui_note "Automatic restarts: ${restarts}, listed in ${RESTART_LOG}"
    ui_note "If the errors differ each time, check the CPU and memory of this computer."
fi
if (( ${#failed[@]} && too_large == ${#failed[@]} )); then
    ui_fail "${MODEL}: ${failed[*]} skipped, because the model does not fit completely on the GPU."
    exit 1
fi
if (( ${#failed[@]} )); then
    ui_fail "${MODEL}: ${failed[*]} did not finish. Run the same command again to continue."
    exit 1
fi
send_alert "${MODEL}, ${WINDOWS[*]/%/h}" --status finished --results "$OUTPUT_ROOT" --model "$MODEL"
ui_ok "${MODEL}: finished ${WINDOWS[*]} hours. Results are in ${OUTPUT_ROOT}/"

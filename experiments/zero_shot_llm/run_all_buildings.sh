#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# Run the meter-only prompt (meter_indices_v1) on all buildings for one model.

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
  BUILDINGS="1,18" run_all_buildings.sh             Chosen building IDs
  ALERT_EMAIL=me@example.com run_all_buildings.sh   Email when a window size fails or the model finishes
                                                    (needs a sending account: ./start.sh alerts)
  OUTPUT_ROOT=results/trial run_all_buildings.sh    Another results folder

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
OUTPUT_ROOT="${OUTPUT_ROOT:-results/meter_indices_v1_explanations}"

ui_title "Meter-only prompt on all buildings"
ui_field "Model" "$MODEL"
ui_field "Windows" "${WINDOWS[*]} hours"
ui_field "Buildings" "${BUILDINGS:-${MAX_BUILDINGS:-all}}"
ui_field "Thinking" "$THINKING"
ui_field "Normal windows" "$NORMAL_WINDOWS"
ui_field "Results" "${OUTPUT_ROOT}/"

failed=()
for i in "${!WINDOWS[@]}"; do
    window="${WINDOWS[$i]}"
    ui_step "Window ${window}h ($((i + 1)) of ${#WINDOWS[@]})"
    command=("${PROJECT_ROOT}/start.sh" experiment run --
        --model "$MODEL" --provider ollama --window-size "$window"
        --features none --prompt-technique base --prompt-profile meter_indices_v1
        --explanation-needed --thinking "$THINKING" --normal-windows "$NORMAL_WINDOWS" --api-sleep 0 --resume
        --output-dir "${OUTPUT_ROOT}/ws${window}")
    [[ -z "$MAX_BUILDINGS" ]] || command+=(--max-buildings "$MAX_BUILDINGS")
    [[ -z "$BUILDINGS" ]] || command+=(--buildings "$BUILDINGS")
    code=0
    RUN_POSITION="${RUN_POSITION:+$RUN_POSITION, }window size $((i + 1)) of ${#WINDOWS[@]}" "${command[@]}" || code=$?
    if (( code == 130 )); then
        ui_note "Stopped. Finished buildings are saved; run the same command again to continue."
        exit 130
    fi
    if (( code != 0 )); then
        failed+=("${window}h")
        send_alert "${MODEL}: ${window}h did not finish" "Run the same command again to continue." \
            --results "$OUTPUT_ROOT" --model "$MODEL"
    fi
done

echo
if (( ${#failed[@]} )); then
    ui_fail "${MODEL}: ${failed[*]} did not finish. Run the same command again to continue."
    exit 1
fi
send_alert "${MODEL}: finished ${WINDOWS[*]} hours" --results "$OUTPUT_ROOT" --model "$MODEL"
ui_ok "${MODEL}: finished ${WINDOWS[*]} hours. Results are in ${OUTPUT_ROOT}/"

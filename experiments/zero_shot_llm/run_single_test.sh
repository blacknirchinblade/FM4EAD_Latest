#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# Single Building Test Runner
# A simple wrapper script for running single building tests with common options
#
# Usage:
#   ./run_single_test.sh <building_id> [options]
#
# Examples:
#   ./run_single_test.sh 1189                    # Basic test
#   ./run_single_test.sh 1189 --quick            # Quick test (20 windows)
#   ./run_single_test.sh 1189 --full             # Full test
#   ./run_single_test.sh 1189 --week             # 1-week windows

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$PROJECT_ROOT/scripts/ui.sh"

if [[ $# -lt 1 || "$1" == -h || "$1" == --help ]]; then
    cat <<'HELP'
Run a single-building test.

Usage
  run_single_test.sh <building_id> [presets] [runner options...]

Presets
  --quick      At most 20 windows
  --full       All windows (default)
  --day        24-hour windows (default)
  --week       168-hour windows
  --explain    Ask for explanations

Example
  run_single_test.sh 1189 --quick --model qwen3.8:latest

For every runner option: ./start.sh experiment single -- --help
HELP
    [[ $# -ge 1 ]] && exit 0 || exit 2
fi

BUILDING_ID=$1
shift

window=24
max_windows=()
options=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --quick) max_windows=(--max-windows 20) ;;
        --full) max_windows=() ;;
        --day) window=24 ;;
        --week) window=168 ;;
        --explain) options+=(--explanation-needed) ;;
        *) options+=("$1") ;;
    esac
    shift
done

ui_title "Single-building test"
ui_field "Building" "$BUILDING_ID"
ui_field "Window" "$window hours"
ui_field "Max windows" "${max_windows[1]:-all}"
ui_field "Options" "${options[*]:-none}"
echo

exec "$PROJECT_ROOT/start.sh" experiment single -- --building "$BUILDING_ID" --window-size "$window" \
    "${max_windows[@]}" "${options[@]}"

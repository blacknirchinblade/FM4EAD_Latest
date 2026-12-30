#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# Terminal style shared by the experiment scripts. Source this file; do not run it.
# The colors are the nearest ones to energy_anomaly_detection/palette.py that every terminal has.
# Colors are used only on a terminal and are disabled by NO_COLOR.

if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
    UI_BOLD=$'\e[1m' UI_DIM=$'\e[38;5;102m' UI_RED=$'\e[38;5;203m' UI_GREEN=$'\e[38;5;35m' UI_CYAN=$'\e[38;5;31m' UI_RESET=$'\e[0m'
else
    UI_BOLD='' UI_DIM='' UI_RED='' UI_GREEN='' UI_CYAN='' UI_RESET=''
fi

ui_title() { printf '\n%s%s%s\n' "$UI_BOLD$UI_CYAN" "$1" "$UI_RESET"; }
ui_step()  { printf '\n%s%s%s\n' "$UI_BOLD" "$1" "$UI_RESET"; }
ui_field() { printf '  %s%-15s%s %s\n' "$UI_DIM" "$1" "$UI_RESET" "$2"; }
ui_note()  { printf '  %s%s%s\n' "$UI_DIM" "$1" "$UI_RESET"; }
ui_ok()    { printf '%s✓%s %s\n' "$UI_GREEN" "$UI_RESET" "$1"; }
ui_fail()  { printf '%s✗%s %s\n' "$UI_RED" "$UI_RESET" "$1" >&2; }

# Show a moving line while a quiet command runs, when it takes longer than a second. Keeps its exit code.
# The command stays in the foreground, so Ctrl+C reaches it. Not for commands that ask for a password.
# Usage: ui_busy <text> <command> [arguments...]
ui_busy() {
    local text=$1 code=0 line
    shift
    if [[ ! -t 2 ]]; then
        "$@"
        return
    fi
    (
        waves=(▁▂▄▆█ ▂▄▆█▆ ▄▆█▆▄ ▆█▆▄▂ █▆▄▂▁ ▆▄▂▁▂ ▄▂▁▂▄ ▂▁▂▄▆) step=0 SECONDS=0
        sleep 1
        while kill -0 $$ 2> /dev/null; do  # Also ends when the script was stopped
            printf '\r%s%s%s %s  %s%s s%s\e[K' "$UI_CYAN" "${waves[step++ % 8]}" "$UI_RESET" "$text" "$UI_DIM" "$SECONDS" "$UI_RESET"
            sleep 0.1
        done
        printf '\r\e[K'
    ) >&2 < /dev/null &
    line=$!
    "$@" || code=$?
    kill "$line" 2> /dev/null || true
    wait "$line" 2> /dev/null || true
    printf '\r\e[K' >&2
    return "$code"
}

# Run a command with its progress bars, add its output to a log file, and keep its exit code.
# Ctrl+C (exit code 130) also stops the calling script, instead of moving on to its next run.
# Usage: ui_run_logged <log file> <command> [arguments...]
ui_run_logged() {
    local log_file=$1 command_line code
    shift
    printf -v command_line '%q ' "$@"
    if [[ -t 1 ]] && script -qec true /dev/null &> /dev/null; then
        SHELL=/bin/bash script -qec "$command_line" /dev/null 2>&1 | tee -a "$log_file"
        code=${PIPESTATUS[0]}
    else
        "$@" 2>&1 | tee -a "$log_file"
        code=${PIPESTATUS[0]}
    fi
    if (( code == 130 )); then
        exit 130
    fi
    return "$code"
}

# Email an alert when ALERT_EMAIL is set here or in .env. Never fails the calling script.
# Usage: send_alert <title> [message] [--results <folder> --model <name>]
send_alert() {
    if [[ -v ALERT_EMAIL ]]; then
        [[ -n "$ALERT_EMAIL" ]] || return 0
    else
        grep -qsE '^(export )?ALERT_EMAIL=.*@' "$PROJECT_ROOT/.env" || return 0
    fi
    "$PROJECT_ROOT/start.sh" notify "$@" || true
}

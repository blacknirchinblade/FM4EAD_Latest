#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# Prepare a computer for the experiments. Whatever is already installed is skipped.
# Usually started with: ./start.sh setup

set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
source scripts/ui.sh
source scripts/models.sh

usage() {
    cat <<'HELP'
Prepare this computer: uv, Python packages, Ollama, and optionally models.
Anything already installed is skipped, so it is safe to run again.

Usage
  ./start.sh setup [options]

Options
  --check            Report what is installed or missing; change nothing
  --update           Also update uv, Ollama and the installed experiment models
  --models "A B"     Also download these models ("all" for every model in scripts/models.sh)
  --update-ollama    Only update Ollama, without asking. Experiments use this when a model needs it.
  --yes              Install what is missing, and update Ollama, without asking first
  -h, --help         Show this help

If administrator rights are needed, sudo asks for your password itself.
The password is never read or saved by this script.
HELP
}

CHECK=false UPDATE=false YES=false ONLY_OLLAMA=false MODELS=()
while (( $# )); do
    case $1 in
        --check) CHECK=true ;;
        --update) UPDATE=true ;;
        --update-ollama) UPDATE=true ONLY_OLLAMA=true ;;
        --yes|-y) YES=true ;;
        --models)
            [[ -n "${2:-}" ]] || { ui_fail '--models needs names, such as --models "gemma4:12b"'; exit 2; }
            if [[ $2 == all ]]; then MODELS=("${ALL_MODELS[@]}"); else read -r -a MODELS <<< "$2"; fi
            shift ;;
        -h|--help) usage; exit 0 ;;
        *) ui_fail "Unknown option: $1 (see --help)"; exit 2 ;;
    esac
    shift
done
if $CHECK && $UPDATE; then ui_fail "Use either --check or --update"; exit 2; fi

export PATH="$PATH:$HOME/.local/bin"
LOG_FILE=/dev/null
DOWNLOADS=""
MISSING=()
trap '[[ -z "$DOWNLOADS" ]] || rm -rf "$DOWNLOADS"' EXIT
if ! $CHECK; then
    mkdir -p results/logs
    LOG_FILE="results/logs/setup_$(date +%Y%m%d_%H%M%S).log"
    DOWNLOADS="$(mktemp -d)"
fi

quietly() { "$@" > /dev/null 2>&1; }
have() { command -v "$1" > /dev/null 2>&1; }

stop() {
    ui_fail "$1"
    [[ -z "${2:-}" ]] || ui_note "$2"
    [[ "$LOG_FILE" == /dev/null ]] || ui_field "Full log" "$LOG_FILE"
    exit 1
}

# Ask before a change. Without a terminal, only --yes counts as agreement.
# Usage: agree <question> [y|n]   The second value is the answer for a plain Enter.
agree() {
    local answer default=${2:-y}
    [[ -t 0 ]] || return 1
    read -r -p "  $1 $([[ $default == y ]] && echo '[Y/n]' || echo '[y/N]') " answer || return 1
    [[ "${answer:-$default}" == [Yy]* ]]
}

# Usage: need <name> <question>   Succeeds when the missing item should be installed now.
need() {
    if $CHECK; then
        ui_fail "Not installed: $1"
        MISSING+=("$1")
        return 1
    fi
    $YES || agree "$2" || stop "$1 is required" "Run ./start.sh setup again, or use --yes to install without questions."
}

run_as_admin() {
    if (( EUID == 0 )); then
        ui_run_logged "$LOG_FILE" "$@"
    elif have sudo; then
        ui_note "Administrator rights are needed; sudo may ask for your password."
        ui_run_logged "$LOG_FILE" sudo "$@"
    else
        stop "Administrator rights are needed for: $*" "Ask your administrator to run that command."
    fi
}

# Download an official installer completely before running it
# Usage: run_installer <name> <url>
run_installer() {
    local file="$DOWNLOADS/${1}.sh"
    ui_busy "Downloading the $1 installer" curl -fsSL --retry 3 --connect-timeout 20 -o "$file" "$2" ||
        stop "Could not download the $1 installer from $2" "Check the internet connection or proxy."
    ui_run_logged "$LOG_FILE" bash "$file" || stop "The $1 installer failed" "Its messages are above."
    hash -r
}

install_packages() {
    if have apt-get; then
        # One command, so that sudo asks for the password once
        run_as_admin sh -c 'apt-get update && apt-get install -y "$@"' sh "$@"
    elif have dnf; then
        run_as_admin dnf install -y "$@"
    elif have pacman; then
        run_as_admin pacman -S --noconfirm "$@"
    else
        stop "Install these first: $*" "No supported package manager was found."
    fi || stop "Could not install: $*"
}

experiment_is_running() {
    local lock
    have flock && [[ -d results ]] || return 1
    while IFS= read -r lock; do
        flock -n -s "$lock" true || return 0
    done < <(find results -name 'building_*' -prune -o -name .run.lock -print 2>/dev/null)
    return 1
}

ollama_version() { ollama --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | tail -1 || true; }
ollama_answers() { ollama list > /dev/null 2>&1; }

wait_for_ollama() {
    local second
    for second in {1..30}; do
        ! ollama_answers || return 0
        sleep 1
    done
    return 1
}

setup_basics() {
    ui_step "1/6  Basic tools"
    local tool missing=()
    for tool in curl zstd; do have "$tool" || missing+=("$tool"); done
    if (( ${#missing[@]} == 0 )); then
        ui_ok "curl and zstd are installed"
    elif need "${missing[*]}" "Install ${missing[*]}?"; then
        install_packages ca-certificates "${missing[@]}"
        ui_ok "Installed ${missing[*]}"
    fi
    # Optional: without it everything works, but closing the terminal stops an experiment
    if have tmux; then
        ui_ok "tmux is installed; experiments keep running when the terminal closes"
    elif $CHECK; then
        ui_note "tmux is not installed. Without it, closing the terminal stops an experiment."
    elif $YES || agree "Install tmux, so experiments keep running when the terminal closes?"; then
        install_packages tmux
        ui_ok "Installed tmux"
    else
        ui_note "Without tmux, closing the terminal stops an experiment."
    fi
}

setup_uv() {
    ui_step "2/6  uv (Python manager)"
    if ! have uv; then
        need uv "Install uv for your user?" || return 0
        run_installer uv https://astral.sh/uv/install.sh
        have uv || stop "uv was installed but was not found" "Open a new terminal and run ./start.sh setup again."
        ui_ok "Installed $(uv --version)"
    elif $UPDATE; then
        # Only the official installer can update itself; other copies belong to pip, conda or the system
        if ui_busy "Updating uv" quietly uv self update; then
            ui_ok "Up to date: $(uv --version)"
        else
            ui_ok "$(uv --version) is installed"
            ui_note "It was not updated here; update it with the tool that installed it ($(command -v uv))."
        fi
    else
        ui_ok "$(uv --version) is installed"
    fi
}

setup_python() {
    ui_step "3/6  Python packages"
    if $CHECK; then
        if have uv && ui_busy "Checking the Python packages" quietly uv sync --locked --check; then
            ui_ok "The environment matches uv.lock"
        else
            ui_fail "The Python environment is missing or out of date"
            MISSING+=("Python packages")
        fi
        return
    fi
    ui_run_logged "$LOG_FILE" ./start.sh sync || stop "Could not install the Python packages"
    ui_ok "The environment matches uv.lock"
}

SERVICE_HOME=${ENERGY_OLLAMA_HOME:-/usr/share/ollama}  # Of the Ollama service; tests use another folder

# Each run starts its own Ollama as this user, which must be able to read the models of the service
models_are_locked() {
    local folder
    for folder in "$SERVICE_HOME" "$SERVICE_HOME/.ollama"; do
        [[ -e "$folder" ]] || return 1
        [[ -x "$folder" ]] || return 0
    done
    for folder in "$SERVICE_HOME/.ollama/models" "$SERVICE_HOME/.ollama/models/blobs"; do
        [[ -e "$folder" ]] || return 1
        [[ -r "$folder" && -x "$folder" ]] || return 0
    done
    return 1
}

unlock_models() {
    models_are_locked || return 0
    if $CHECK; then
        ui_fail "Your user cannot read the models of Ollama"
        MISSING+=("permission to read the models")
        return
    fi
    ui_note "Allowing users of this computer to read the models of Ollama, but not to change them."
    # shellcheck disable=SC2016
    run_as_admin sh -c 'chmod o+x "$1" "$1/.ollama" && chmod -R o+rX "$1/.ollama/models"' sh "$SERVICE_HOME" || true
    ! models_are_locked || stop "The models of Ollama still cannot be read" "See Permission denied in README.md"
    ui_ok "The models of Ollama can be read"
}

setup_ollama() {
    ui_step "4/6  Ollama"
    local current latest
    if ! have ollama; then
        need Ollama "Install Ollama? It downloads about 2 GB and needs administrator rights." || return 0
        (( EUID == 0 )) || ui_note "sudo may ask for your password."
        run_installer ollama https://ollama.com/install.sh
        have ollama || stop "Ollama was installed but was not found"
        ui_ok "Installed Ollama $(ollama_version)"
    else
        current=$(ollama_version)
        latest=$(ui_busy "Looking up the latest Ollama" curl -fsL --max-time 15 https://api.github.com/repos/ollama/ollama/releases/latest |
                 grep -oE '"tag_name": *"v[0-9.]+"' | grep -oE '[0-9]+(\.[0-9]+)+' || true)
        ui_ok "Ollama ${current:-(unknown version)} is installed"
        if [[ -z "$latest" ]]; then
            ui_note "Could not look up the latest version; continuing."
        elif [[ "$(printf '%s\n' "$current" "$latest" | sort -V | tail -1)" == "$current" ]]; then
            ui_note "This is the latest version."
        elif $CHECK; then
            ui_note "Version $latest is available. New models may need it: ./start.sh setup --update"
        elif experiment_is_running; then
            ui_note "Version $latest is available, but an experiment is running. Update after it finishes."
        elif $UPDATE || $YES || agree "Update to $latest? New models may need it."; then
            run_installer ollama https://ollama.com/install.sh
            ui_ok "Updated to Ollama $(ollama_version)"
        else
            ui_note "Version $latest is available: ./start.sh setup --update"
        fi
    fi

    if ollama_answers; then
        ui_ok "The Ollama service is running"
    elif $CHECK; then
        ui_note "The Ollama service is not running. An experiment starts it when needed."
    else
        if [[ -d /run/systemd/system ]] && systemctl cat ollama > /dev/null 2>&1; then
            run_as_admin systemctl start ollama || true
        else
            nohup setsid ollama serve >> results/logs/ollama.log 2>&1 < /dev/null &
        fi
        ui_busy "Waiting for Ollama to start" wait_for_ollama || stop "Ollama did not start" "See results/logs/ollama.log, or run: journalctl -u ollama -n 50"
        ui_ok "Started the Ollama service"
    fi
    unlock_models
}

setup_hardware() {
    ui_step "5/6  GPU and dataset"
    local gpu data=data/final/train_features_cleaned.csv
    if have nvidia-smi && gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null) && [[ -n "$gpu" ]]; then
        while IFS= read -r line; do ui_ok "$line"; done <<< "$gpu"
    else
        ui_note "No working NVIDIA GPU was found. Models would run on the CPU, which is very slow."
        ui_note "Install the NVIDIA driver, restart, and check it with: nvidia-smi"
    fi
    if [[ -f "$data" ]]; then
        ui_ok "Dataset: $data"
    else
        ui_fail "Dataset not found: $data"
        ui_note "It is not on GitHub. Copy it from the computer that has it:"
        ui_note "scp $data $(id -un)@$(hostname):$PROJECT_ROOT/data/final/"
        MISSING+=("dataset")
    fi
    ui_field "Free disk" "$(df -h --output=avail / | tail -1 | tr -d ' ') on /, where Ollama usually keeps models"
}

setup_models() {
    ui_step "6/6  Models"
    local model name installed failed=()
    installed=" $( (ollama list 2>/dev/null || true) | awk 'NR > 1 {print $1}' | tr '\n' ' ') "
    if $UPDATE; then
        if experiment_is_running; then
            ui_note "An experiment is running, so models were not changed."
            return
        fi
        for model in "${ALL_MODELS[@]}"; do
            [[ "$installed" != *" $model "* || " ${MODELS[*]} " == *" $model "* ]] || MODELS+=("$model")
        done
    fi
    if (( ${#MODELS[@]} == 0 )); then
        for model in "${ALL_MODELS[@]}"; do
            [[ "$installed" != *" $model "* ]] || ui_ok "$model"
        done
        ui_note "Other models are downloaded when an experiment first needs them."
        return
    fi
    for model in "${MODELS[@]}"; do
        name=$model
        [[ "$name" == *:* ]] || name="$name:latest"
        if [[ "$installed" == *" $name "* ]] && ! $UPDATE; then
            ui_ok "$model is already installed"
        elif $CHECK; then
            ui_fail "$model is not installed"
            MISSING+=("$model")
        elif ui_run_logged "$LOG_FILE" ollama pull "$model"; then
            ui_ok "$model is ready"
        else
            ui_fail "$model could not be downloaded"
            failed+=("$model")
        fi
    done
    (( ${#failed[@]} == 0 )) ||
        stop "Not downloaded: ${failed[*]}" "Check the name, disk space and connection. An old Ollama may need: ./start.sh setup --update"
}

if $ONLY_OLLAMA; then
    have ollama || stop "Ollama is not installed" "Run: ./start.sh setup"
    ! experiment_is_running || stop "An experiment is running, so Ollama was not updated" "Start again after it finishes."
    # sudo cannot ask for a password without a terminal
    (( EUID == 0 )) || [[ -t 0 ]] || sudo -n true 2> /dev/null ||
        stop "Updating Ollama needs your password" "Run this in a terminal: ./start.sh setup --update"
    before=$(ollama_version)
    run_installer ollama https://ollama.com/install.sh
    ui_ok "Updated Ollama from ${before:-an unknown version} to $(ollama_version)"
    exit 0
fi

ui_title "Setup"
$CHECK && ui_note "Checking only; nothing is changed."
setup_basics
setup_uv
setup_python
setup_ollama
setup_hardware
setup_models

echo
[[ "$LOG_FILE" == /dev/null ]] || ui_field "Log" "$LOG_FILE"
if (( ${#MISSING[@]} )); then
    ui_fail "Still needed: $(printf '%s, ' "${MISSING[@]}" | sed 's/, $//')"
    ! $CHECK || ui_note "Install missing software with: ./start.sh setup"
    exit 1
fi
if have tmux; then
    ui_step "How to use the terminal session"
    ui_field "Open or return" "./start.sh"
    ui_field "Leave running" "Ctrl+B, then D (closing the terminal is also safe)"
    ui_field "Scroll" "Mouse wheel; q returns to the bottom"
    ui_field "Copy" "Drag with the mouse, or Shift+drag for your terminal's own copy"
fi
ui_ok "Everything is ready. Open the menu with: ./start.sh"

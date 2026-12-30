#!/usr/bin/env bash
# Author: Ganesh | Edge Intelligence Lab, IISc
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
if [[ "${1:-}" == "setup" ]]; then
  exec bash scripts/setup.sh "${@:2}"
fi

# The uv installer puts it here; terminals opened earlier do not know that yet
command -v uv >/dev/null 2>&1 || export PATH="$PATH:$HOME/.local/bin"
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. Prepare this computer with: ./start.sh setup" >&2
  exit 127
fi

# Keep every program below off CPU cores that the CPU check found faulty
good_cpus="${XDG_STATE_HOME:-$HOME/.local/state}/energy-anomaly/good_cpus"
if [[ -z "${ENERGY_ALL_CPUS:-}" && -s "$good_cpus" && "$(nproc)" == "$(nproc --all)" ]]; then
  taskset -pc "$(<"$good_cpus")" $$ >/dev/null 2>&1 || true
fi

sync_args=(sync --locked)
if [[ -n "${UV_EXTRAS:-}" ]]; then
  IFS=',' read -r -a extras <<< "$UV_EXTRAS"
  for extra in "${extras[@]}"; do
    sync_args+=(--extra "$extra")
  done
fi
# Keep routine starts quiet; the first setup shows its progress
if [[ -d .venv && "${1:-}" != "sync" ]]; then
  source scripts/ui.sh
  ui_busy "Updating the Python packages" uv "${sync_args[@]}" --quiet
else
  uv "${sync_args[@]}"
fi

if [[ "${1:-}" == "sync" ]]; then
  exit 0
fi

exec uv run --locked python -m energy_anomaly_detection.cli "$@"

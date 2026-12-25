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

sync_args=(sync --locked)
if [[ -n "${UV_EXTRAS:-}" ]]; then
  IFS=',' read -r -a extras <<< "$UV_EXTRAS"
  for extra in "${extras[@]}"; do
    sync_args+=(--extra "$extra")
  done
fi
# Keep routine starts quiet; the first setup shows its progress
if [[ -d .venv && "${1:-}" != "sync" ]]; then
  sync_args+=(--quiet)
fi
uv "${sync_args[@]}"

if [[ "${1:-}" == "sync" ]]; then
  exit 0
fi

exec uv run --locked python -m energy_anomaly_detection.cli "$@"

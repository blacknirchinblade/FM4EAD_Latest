#!/usr/bin/env bash
# Author: Ganesh | Edge Intelligence Lab, IISc
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required. Install it from https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 127
fi

cd "$PROJECT_ROOT"
sync_args=(sync --locked)
if [[ -n "${UV_EXTRAS:-}" ]]; then
  IFS=',' read -r -a extras <<< "$UV_EXTRAS"
  for extra in "${extras[@]}"; do
    sync_args+=(--extra "$extra")
  done
fi
# Keep routine starts quiet; the first setup shows its progress
if [[ -d .venv && "${1:-}" != "setup" ]]; then
  sync_args+=(--quiet)
fi
uv "${sync_args[@]}"

if [[ "${1:-}" == "setup" ]]; then
  echo "Project environment is ready."
  exit 0
fi

exec uv run --locked python -m energy_anomaly_detection.cli "$@"

# Repository instructions

- Never work directly on `main` or `master`. Create or switch to a task-specific branch (`feat/*`, `fix/*`, `refactor/*`, or `exp/*`) before editing.
- After each subtask, run the relevant checks, review the complete diff, and make one atomic Git commit with a clear Conventional Commit message.
- Merge into `main` or `master` only after successful validation and explicit user confirmation.
- Keep research data, verified experiment outputs, and source code. Do not delete or overwrite result data unless it is confirmed to be a generated duplicate or disposable cache.
- Keep credentials in local environment files; never commit them or print their values.
- Run Python commands through `./start.sh` so the uv environment is initialized first.
- Keep the installable `energy_anomaly_detection/` package at the repository root; do not add a redundant `src/` wrapper directory.
- Keep experiment runners under `experiments/zero_shot_llm/`, dataset workflows under `scripts/dataset/`, and package modules grouped by responsibility (`data/`, `prompts/`, `models/`, `evaluation/`, `schemas/`, `utils/`). Store prompt YAML beside the prompt implementation under `energy_anomaly_detection/prompts/templates/`.

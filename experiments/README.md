# Experiment workflows

The maintained experiment runners are in [`01_llm_experiments/`](01_llm_experiments/). Use the project startup CLI from the repository root so the uv environment is initialized first:

```bash
./start.sh experiment run -- --help
./start.sh experiment screen -- --help
./start.sh experiment ablation -- --help
./start.sh experiment single -- --help
```

Results and logs should be written to the output directories configured for each run. Retain raw outputs needed to reproduce research findings.

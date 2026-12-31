# Energy Time Series Anomaly Detection

Research code for evaluating LLM based anomaly detection on building energy time series.

**Author:** Ganesh

**Affiliation:** Edge Intelligence Lab, IISc

## Setup

```bash
./start.sh setup                          # Install what is missing, skip the rest
./start.sh setup --check                  # Only report; change nothing
./start.sh setup --update                 # Also update uv, Ollama and installed models
./start.sh setup --models "gemma4:12b"    # Also download models ("all" for every model)
./start.sh                                # Open the menu
```

Setup covers uv, the Python packages, Ollama and its service, and checks the GPU
and dataset. It asks before each install. When administrator rights are needed,
`sudo` asks for the password itself; the script never reads or saves it. Each
setup writes a log to `results/logs/`. When a newer Ollama exists, setup updates it, and
the menu offers the update when it opens, but never while an experiment runs. The dataset is not on GitHub: copy it to
`data/final/train_features_cleaned.csv`.

The project selects Python 3.11 (`.python-version`) and supports Python 3.10 and 3.11. Python 3.12+ and PyYAML 6.0.5+ are excluded because they triggered intermittent fatal interpreter errors while loading prompt YAML in this environment.

Notebook dependencies are optional: `UV_EXTRAS=notebooks ./start.sh setup`.

Set provider credentials in a local `.env` file. Keep that file private.

## Menu

`./start.sh` opens a menu to run an experiment, add a model to an earlier
experiment, continue a stopped run, follow running experiments, view results and
set up the computer. If the last run stopped before the end, it first asks
whether to continue it. Every choice is explained, typed input is checked, and a
summary with the number of model calls, the results folder and the equivalent
command is shown before anything runs.

- **Models:** tick them, or type one or several names from
  [ollama.com/library](https://ollama.com/library), such as `gemma4:12b, qwen3.6:27b`.
- **Try 1 building first:** checks every chosen model and window size before the
  full run, which then keeps the results of that building.
- **Window sizes:** tick them, or type any number of hours from 2 to 720. Hours
  left over at the end of the data are tested together as one shorter window.
- **Random seed:** always 42, so a repeated run gives nearly the same answers. Runs
  started before this was added are continued without a seed, so results are never mixed.
- **Model names** are looked up at Ollama. For a typing mistake, the menu suggests names that
  exist and asks again for only that model.
- **Add a model:** reuses the settings and folder of an earlier experiment, so its
  results can be compared with the models already there.
- **Email alert:** optional. With an address, you get an email when a model
  finishes, a window size fails, or many answers cannot be read, and a status email
  every 6 hours while something runs. Change the hours or turn it off with
  `./start.sh alerts`. The subject says what happened, for example
  `FM4EAD | RUNNING | gemma4:12b 48h, 53% done | server`. The email shows the progress,
  speed, scores and status of all runs, failed windows, problems and the results folder.
  Without an address, nothing is sent. The first time, the menu asks for the account that
  sends the email (for Gmail, an app password) and saves it in the private `.env` file.
  The sender and receiver can be the same address.

Shortcuts: `./start.sh run`, `add`, `resume`, `redo`, `queue`, `import`, `dashboard`, `results` and `alerts`.
Ctrl+C goes back, or stops a running experiment; finished buildings are saved.

A window size that crashes is started again by itself, up to 3 attempts in total,
and continues after its finished buildings. Restarts are listed in `restarts.log`
in the results folder. A run that hangs while starting is ended after 3 minutes and
started again too.

### Several GPUs

With two or more GPUs, the menu asks before the first run how to use them:

- **One model on each GPU:** all GPUs work at the same time. A GPU that finishes takes
  the next waiting model by itself. With fewer models than GPUs, the window sizes of a
  model are shared out instead.
- **Choose the GPUs:** for example when someone else uses one of them.
- **One model after another:** Ollama places each model, over several GPUs if needed.

Each chosen GPU gets a private Ollama server that sees only that GPU and ends with the
run. Models too large for one GPU run afterwards, one after another. The output of each
GPU is in `gpu_0.log`, `gpu_1.log` and so on in the results folder. Ctrl+C stops all
GPUs. Models on single GPUs use a context length of 32,768 tokens unless
`OLLAMA_CONTEXT_LENGTH` is set. With thinking on, each model uses the longest context
that it supports and that fits in GPU memory, so long thinking is not cut off. Thinking
that only repeats the same text is stopped and asked again.

### Change a run

**Continue with other settings:** stop the run with Ctrl+C and open the menu again.
**Change GPUs or models first** lets you use other GPUs, add or remove models, and change
window sizes or the email address. Thinking, buildings, seed and prompt stay the same, so
all results can still be compared. Only what is missing runs.

**Leave out waiting models while it runs:** press `e` in the dashboard, or choose
**Edit the queue** in the menu (`./start.sh queue`). Models without a tick do not start on
this computer, for example because they run on another one. Tick them again to bring them
back. The model that runs now goes on, and saved results stay. The plan shows these models
as `left out` and does not count them in the time left.

### Results from another computer

Copy the results folder of the other computer to a place outside `results/`, for example:

```bash
scp -r user@server:FM4EAD_Latest/results/my_run ~/from_server
```

**Add results from another computer** in the menu (`./start.sh import`) shows this command
with the folder and address already filled in. After copying, press Enter there to accept
`~/from_server`, or type another folder. The copied folder is only read; accepted runs are copied into the
results and appear in the dashboard, tables and scores.

- A run is accepted only when prompt, seed, scoring version, buildings, dataset size,
  temperature and the other settings match the experiment here. Otherwise the list says why.
- All scores are calculated again from the model's answers. A run with a wrong number is refused.
- If both computers have the same model, thinking mode and window size, you choose which
  results count. The others move to `.replaced/` in the results folder; nothing is deleted.
- If a model has two names, such as `qwen3.8:27b` and `qwen3.8:latest`, the menu asks whether
  they are the same. The first name stays in `experiment_config.json` under `imported`.
- An unfinished run can go on here with **Continue a stopped run**.

### Permission denied for Ollama's models

Each run starts its own Ollama, which reads the models that the Ollama service downloaded.
On some computers other users may not read that folder. `./start.sh setup` and the menu notice
this and allow it by themselves; sudo may ask for your password. By hand:

```bash
sudo chmod o+x /usr/share/ollama /usr/share/ollama/.ollama
sudo chmod -R o+rX /usr/share/ollama/.ollama/models
```

### Checks for wrong numbers

A faulty CPU or memory can crash a run or, worse, save a wrong number without an error.

- **Every time you start or continue a run**, all CPU cores are tested, which takes about
  2 minutes. The fastest cores are tested most, because weak cores mostly fail at top speed.
  Only a core that fails this test is switched off. A core that failed earlier and passes
  now is used again; it gets as many tries as the fastest cores.
- **Failed cores are not used until the next test.** This covers the menu, its experiments and the
  private Ollama servers. For the Ollama system service, the menu asks for `sudo`.
- **After a crash** at the start of a run, or one like a segmentation fault, the cores
  are tested again before the next attempt.
- **After a repair**, choose **Set up this computer**, **Check the CPU for errors**, then
  **Use all cores again**. The list is kept in `~/.local/state/energy-anomaly/`, so a new
  copy of the project knows it too. `ENERGY_ALL_CPUS=1 ./start.sh` ignores it once.
- **After a run**, every score is recalculated from the saved model answers. If a
  building is wrong, you choose whether to run it again; the wrong files are kept in
  `interrupted/`. **View results** can check all earlier runs too.

A rare fault can pass the CPU test, and the second check cannot see a wrong answer
from the GPU itself.

### Failed windows

A window fails when the model gives no usable answer. Each window gets up to 3 attempts,
plus one more that explains the mistake to the model. A window that still fails counts as
"nothing found", which lowers the scores.

**Redo failed windows** (`./start.sh redo`, also under **Continue a stopped run**, and
offered when a run ends with failed windows) asks the model again for only those windows:

- Good answers are reused, not asked again, and all scores are calculated again.
- The seed and all other settings stay the same. This helps most when something outside the
  model went wrong, such as Ollama stopping; a model that cannot answer a window will often
  fail on it again.
- A building is replaced only when it has fewer failed windows than before. The old files
  are kept in `interrupted/`.
- `experiment_config.json` lists under `redone` which windows were redone. Mention this in
  a report.

Without the menu, add `--redo-failed` to the command of the experiment.

### Stop, start fresh or clean up

**Stop or clean up** in the menu (`./start.sh clean`) has:

- **Stop the running experiment** (`./start.sh stop`, from any terminal): finished
  buildings are kept, so it can be continued.
- **Free the GPU:** removes models from GPU memory; they stay installed. This also
  happens by itself when a model finishes or is stopped.
- **Delete results:** tick runs you no longer need. The list shows their size, and
  finished runs need the typed word `delete`. Deleted results cannot be brought back.
- **Close the terminal session:** ends tmux, after stopping a running experiment.

Each asks Yes or No first, and a plain Enter means No. When results of the same
settings already exist, starting a run asks whether to continue them, start fresh in
a new folder, or start fresh and delete them.

### Dashboard

`./start.sh dashboard` fills the terminal with running experiments and their time
left, the best scores, stopped runs, free disk space, and the usage, memory,
temperature and power of every GPU. **Whole plan** shows
every model with every window size, how many runs are finished and a rough time for all of
them. A finished run shows `F1 / Range F1`, or only F1 when the terminal is too narrow. **Problems** appears for restarts, failed answers, a model that seems stuck, heat or
a nearly full disk. The CPU is shown too, with one mark for each
fast and small core if there is room; a red `×` is a faulty core that is not used. The graphs show the last few minutes. It
updates by itself and adapts to the size of the terminal. While an experiment runs, press `m`
for the menu or `d` for the dashboard; the run goes on in its own window, and `w` in
the dashboard or **Watch the running experiment** in the menu returns to it.

A running experiment shows a moving sign, how long the model has worked on the
current answer, and the speed of the latest 20 answers. A warning appears when an
answer takes unusually long, because the moving sign alone does not prove progress.

### Terminal session

The menu opens inside `tmux`, so experiments continue when the terminal closes or
the connection drops. The instructions are always shown at the bottom.

| To | Do |
|---|---|
| Leave it running | Ctrl+B, then D, or just close the terminal |
| Return | `./start.sh` |
| Scroll | Mouse wheel; `q` returns to the bottom |
| Copy | Drag with the mouse. If your terminal does not receive it, use Shift+drag and its own copy key |
| Switch windows | Click a name in the bottom line, or Ctrl+B, then N |
| Open the menu without tmux | `ENERGY_NO_TMUX=1 ./start.sh` |
| Keep the background of your terminal instead of navy | `ENERGY_BACKGROUND=terminal ./start.sh` |

The session has its own settings (`scripts/tmux.conf`); your other tmux sessions
and `~/.tmux.conf` are not affected. Without `tmux` everything still works, but
closing the terminal stops an experiment. `./start.sh setup` offers to install it.

## Commands

```bash
# Full experiment; options are passed to the existing experiment runner
./start.sh experiment run -- --model llama3:8b --window-size 24 --max-buildings 2
./start.sh experiment screen -- --quick
./start.sh experiment ablation -- --quick
./start.sh experiment single -- --building 1189 --model llama3:8b
./start.sh experiment single -- --building 1 --model qwen3.8:latest --features none --prompt-profile meter_indices_v2_types_time --no-explanation
./start.sh experiment run -- --model qwen3.8:latest --window-size 24 --prompt-profile meter_indices_v2_types_time --explanation-needed --thinking both --api-sleep 0 --resume
./start.sh experiment validate -- --help
./start.sh commands                         # Browse workflow descriptions
./start.sh menu                             # The menu described above
./start.sh --debug experiment validate -- --quick

# Data checks/preparation and evaluation
./start.sh data validate -- --help
./start.sh data build -- --help
./start.sh data split -- --help
./start.sh evaluate -- --help

# Run a project command inside the initialized environment
./start.sh exec -- python -m pytest
```

Experiments from the menu and `run_all_buildings.sh` answer several windows at the same time, as many as fit on the GPU with the whole model, up to 16 (`PARALLEL=1` for one at a time, `PARALLEL=8` for at most 8). A place that a building no longer needs already works on the next building, so the GPU stays busy; if a run is stopped, the few buildings in progress are asked again when it continues. `experiment run` does the same with `--parallel-windows auto`. A few answers can differ from a run with one window at a time, so use the same setting for every model that you compare. The first try uses a temperature of 0.6 with thinking on and 0.1 without; a run that is continued keeps the temperature it started with. When the thinking of a model never ends, the same prompt is asked again with a higher temperature; the temperature of each answer is saved. With thinking on, every next token is also chosen on the GPU instead of by one CPU thread, which the GPU otherwise waits for (about 40% faster for gemma4:12b on an RTX 5090). Models run only on the GPU: a model that does not fit completely, even with one window at a time, is skipped with a message, and the next model starts. After every building the program checks that the model is still on the GPU. With thinking on, every window gets room for 65,536 tokens, or 32,768 when a large model then answers more windows at once. A window whose thinking needs more room is asked again alone with the largest context that fits. With thinking on, Ollama can get stuck; if nothing arrives for 5 minutes, the program restarts its own Ollama server and asks the interrupted windows again. The settings used are saved in `experiment_config.json`. If a model needs a newer Ollama, it is updated first; `sudo` may ask for your password.

The project uses zero-shot LLM inference and has no training workflow. `evaluate` updates the scores of saved experiments to the metric definitions of today.
Experiment runners display building/window progress where work has a known count. `--debug` prints dispatcher diagnostics and the exact subprocess command; runner output and logs remain visible in the terminal.
The single-building runner keeps per-window parsing details and full model responses in its log files by default. Add `--verbose` after `--` to print those details in the terminal as well.

### Experiment scripts

```bash
./scripts/test_all_models.sh                              # Check every model on a few windows
./scripts/quick_test_model.sh gemma4:e2b                  # Check one model
./experiments/zero_shot_llm/run_all_buildings.sh          # Meter-only prompt, 24/48/72 h, one model
./scripts/run_comprehensive_experiments.sh --exp6         # Meter-only prompt, every model
./scripts/run_comprehensive_experiments.sh --help         # All experiments and options
```

Edit `scripts/models.sh` to change the models. The list fits a GPU with 32 GB and
needs about 250 GB of disk. Each model is checked for thinking support: a model
with both modes runs twice, and a model with one mode runs once in that mode.
Repeat a command to continue an interrupted experiment.

### Result files

Each run has its own folder under `results/`:

| File | Content |
| --- | --- |
| `all_buildings_metrics.csv` | One row per building with every score |
| `experiment_summary.json` | Averages over all buildings |
| `experiment_config.json` | The settings, and the version of the code |
| `building_<ID>/predictions_detailed.csv` | One row per hour |
| `building_<ID>/windows.csv` | One row per window: status, scores, rejected attempts, time and tokens |
| `building_<ID>/failed_windows.txt` | Every attempt of the failed windows, with the problem and the model's text; only if any failed |
| `building_<ID>/llm_interactions.jsonl` | Full prompts and answers, also the rejected ones |
| `building_<ID>/window_predictions.jsonl` | Every window for programs; used to continue and redo runs |

The run log has one line for each window and building. Add `--verbose` to see how
each answer was read.

To calculate another metric, use `predictions_detailed.csv`: it has the timestamp,
meter reading, true label and predicted label of every hour. `status` tells how to
read a prediction of 0:

- `answered`: the model's own answer
- `failed`: the model gave no usable answer; the scores count this as nothing found
- `skipped`: the window has no labelled anomaly, so the model was not asked

Runs from before this change have no `meter_reading`, `status` or `explanation`
column, and mark skipped windows with `is_skipped`.

### Metric definitions

Every building is scored twice: over the whole year, where windows that were not asked
count as correctly normal, and over the asked windows only (`llm_processed_...`).

| Score | Meaning |
| --- | --- |
| `f1_score`, `precision`, `recall`, `mcc` | Hour by hour. MCC also counts the normal hours |
| `range_f_score` | F1 of periods. Recall: half for finding an anomaly, half for the share of it that is found. Precision: the share of each flagged period that is right |
| `event_recall`, `event_f1` | Share of anomalous periods with at least one flagged hour, and its F1 with the hourly precision |
| `auc_pr`, `auc_roc` | Average precision and ROC area. A model answers yes or no, so the curve has one point |
| `range_auc_pr`, `range_auc_roc` | The same for periods, with a tolerance of 24 hours |
| `vus_pr`, `vus_roc` | Range AUC averaged over all tolerances from 0 to 24 hours |
| `affiliation_f1` | How near flagged hours are to anomalies. Random hours already get about 0.5 or more |

They follow the TSB-AD benchmark, except Range F1, which has no penalty for a period found
in pieces. `experiment_summary.json` also has the F1 of all hours together (`pooled`) and a
95% range of the mean F1 (`mean_ci95`).

Before metrics version 3 (`metrics_version` in `experiment_config.json`), VUS used a
tolerance of up to a tenth of the year, so its values were far too high. Before version 4,
range precision gave half the points for only touching an anomaly, which the original
definition (Tatbul et al., 2018) does not; Range F1 was a little too high. `./start.sh evaluate`
updates saved experiments without asking a model; a run that is continued is updated by itself.

## Tests on GitHub

Every push and pull request runs the shell script checks and the test suite
(`.github/workflows/tests.yml`). They need no GPU, model or dataset.

## Project layout

```text
energy_anomaly_detection/       installable package
  data/                         data loading, filtering, and feature selection
  prompts/                      prompt code and bundled YAML templates
    templates/                  zero-shot, reasoning, and feature prompt data
    experiments/                versioned research prompt profiles
  models/                       LLM provider adapters
  evaluation/                   anomaly metrics and evaluation
  schemas/                      response validation
  utils/                        logging and result utilities
experiments/zero_shot_llm/      zero-shot experiment runners
scripts/dataset/                dataset build, split, and validation tools
scripts/                        evaluation and result utilities
tests/                          automated project checks
notebooks/                      exploratory analysis
notebooks/archive/              preserved legacy notebooks
data/                           local research data (not tracked)
results/                        local experiment outputs (not tracked)
logs/                           local runtime logs (not tracked)
```

Generated datasets and splits are stored under ignored `data/derived/` and `data/splits/`.

`run_all_buildings.sh` and the menu use the `meter_indices_v2_types_time` prompt: the meter readings
with their time of the day, a wide list of anomaly types, and no sample answer. Its text is in
[prompt.yaml](energy_anomaly_detection/prompts/experiments/meter_indices_v2/prompt.yaml).
The earlier `meter_indices_v1` prompt with a sample answer stays available for comparison. See [its experiment notes](energy_anomaly_detection/prompts/experiments/meter_indices_v1/README.md)
for the protocol and comparison metrics. Ollama model categories include text,
reasoning, lightweight, and multimodal models. Run
`./start.sh experiment single -- --list-models` to inspect the configured names.

Experiment results are written to the output path selected by each runner. The old local validation smoke outputs were cleared; future validation and experiment results are retained under their configured output paths. Keep research results with the research record; do not commit credentials or generated caches.

All tracked Python modules and notebooks identify Ganesh and the Edge Intelligence Lab, IISc. The same author details are also recorded in package metadata and prompt templates.

## Dependencies and checks

`pyproject.toml` and `uv.lock` define the Python environment. Normal startup installs the default project and development dependencies. Run the available validation suite with `./start.sh test`.

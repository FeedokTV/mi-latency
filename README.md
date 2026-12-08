# mi-latency

Code, results and figures for the paper *How short can the window be? Accuracy–latency trade-offs of classical
and deep motor-imagery decoders for real-time control*. Four decoders (CSP+LDA, Riemannian tangent space,
EEGNet, ShallowConvNet) are compared on public motor-imagery EEG at decision windows from 0.5 to 3 s, offline and
in a pseudo-online replay.

## Install

Requires [uv](https://docs.astral.sh/uv/). uv installs the pinned Python (`.python-version`) and the exact package
versions from `uv.lock`; everything runs on CPU.

```bash
git clone https://github.com/FeedokTV/mi-latency.git
cd mi-latency
uv sync --locked
uv run pytest
```

Tests that need the real recordings are skipped until the data is downloaded.

## Data

Two public datasets, downloaded into `data/` (git-ignored).

| Dataset | MOABB class | Download config |
| --- | --- | --- |
| BCI Competition IV 2a | `BNCI2014_001` | `configs/sanity_2a.yaml` |
| BCI Competition IV 2b | `BNCI2014_004` | `configs/classical_2b.yaml` |

```bash
uv run python -m mi_latency.scripts.download_data --config configs/sanity_2a.yaml --seed 0
uv run python -m mi_latency.scripts.download_data --config configs/classical_2b.yaml --seed 0
```

SHA-256 checksums of the files are in `configs/checksums/` and are checked by `uv run pytest`.

The test sessions (2a: `1test`; 2b: `3test`, `4test`) are never used for fitting, scaling, filter or window
choices, hyperparameters or early stopping; validation data for the deep models come from the training sessions.

## Rebuild the paper's numbers, tables and figures

These commands read only `results/`:

```bash
uv run python -m mi_latency.scripts.paper_numbers      --config configs/paper.yaml     --seed 0
uv run python -m mi_latency.scripts.supplement_numbers --config configs/paper.yaml     --seed 0
uv run python -m mi_latency.scripts.make_figures       --config configs/paper.yaml     --seed 0
uv run python -m mi_latency.scripts.make_figures       --config configs/replay_2a.yaml --seed 0
```

They write `results/paper/` (LaTeX macros and table bodies) and `figures/`. `configs/paper.yaml` lists the results
file behind every number.

## Re-run the experiments

Every script is run as `uv run python -m mi_latency.scripts.<script> --config <config> --seed <seed>`. Each results
row records the seed, config, git commit and whether the working tree was modified. Run the steps in order: later
steps read earlier results and model files. Fitted models go to `models/` (git-ignored) with a SHA-256 manifest in
`results/`. Timing runs depend on the machine; each row records the machine state.

| Config | Scripts (extra arguments) | Results |
| --- | --- | --- |
| `sanity_2a.yaml` | `dataset_facts`, `check_event_timing`, `filter_delay`, `plot_erd`, `plot_erd_map`, `check_erd_reference`, `erd_lateralization` | `results/sanity_2a/` |
| `classical_2a.yaml` | `run_offline`, `eog_check`, `loro_permutation_null`, `eog_diagnostics`, `run_offline_eogreg` | `results/classical_2a/` |
| `deep_2a.yaml` | `pilot_deep`, `learning_curve`, `run_offline` (seeds 0, 1, 2), `run_offline_eogreg`, `checkpoint_report`, `run_stats`, `make_figures` | `results/deep_2a/lr1e-3/` |
| `deep_2a_fixed_epochs.yaml` | `run_offline` (seeds 0, 1, 2), `checkpoint_report`, `run_stats` | `results/deep_2a/lr1e-3/fixed_epochs_exact_bn/` |
| `latency_2a.yaml` | `run_latency` (`--pilot`, `--fit`, `--launch 1`, `--launch 2`), `latency_h3`, `check_timed_path`, `make_figures` | `results/latency_2a/` |
| `replay_2a.yaml` | `run_replay` (`--pilot`, `--fast`, `--realtime --night 1..3`), `replay_budget`, `check_call_pacing`, `make_figures` | `results/replay_2a/` |
| `classical_2b.yaml` | `dataset_facts`, `check_event_timing` (`--section ...`), `run_offline`, `eog_check`, `loro_permutation_null` | `results/dataset_2b/` |
| `deep_2b.yaml` | `pilot_deep`, `run_offline` (seeds 0, 1, 2), `checkpoint_report`, `run_stats`, `make_figures` | `results/dataset_2b/` |
| `latency_2b.yaml` | `run_latency` (`--fit`, `--launch 1`, `--launch 2`), `latency_h3` | `results/dataset_2b/` |
| `replay_2b.yaml` | `run_replay --fast` | `results/dataset_2b/` |

Files directly under `results/deep_2a/` and `results/deep_2a/lr1e-3/` that are not listed above come from earlier
runs (a different EEGNet learning rate; an earlier fixed-epoch implementation) and are kept for transparency.

## Layout

```
configs/        one YAML per experiment, checksums/ for the data files, paper.yaml for the paper's numbers
src/mi_latency/ library code; scripts/ holds the runnable entry points
tests/          unit tests
results/        CSVs written by the scripts
figures/        figures written by the scripts
```

## License

Code, configurations and tests: MIT (`LICENSE`). Files in `results/` and `figures/`: CC BY 4.0
(`LICENSE-DATA.md`). The EEG datasets are not included and keep their own terms.

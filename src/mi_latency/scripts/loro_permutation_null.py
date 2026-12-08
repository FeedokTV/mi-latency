"""Within-run label-permutation null for the leave-one-run-out EOG check, whose accuracies spread wider than the
binomial chance threshold assumes. p = (1 + #{null >= observed}) / (1 + n_permutations). Training sessions only.

    uv run python -m mi_latency.scripts.loro_permutation_null --config configs/classical_2a.yaml --seed 0
"""

from collections.abc import Callable, Mapping
from typing import Any

import mne
import numpy as np
import pandas as pd

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.data import (DatasetConfig, Trials, WindowConfig, extract_windows, get_dataset, load_runs,
                             require_train_sessions)
from mi_latency.decoders import make_decoder
from mi_latency.evaluation import accuracy, chance_threshold, leave_one_run_out
from mi_latency.preprocessing import preprocess_raw
from mi_latency.scripts.eog_check import decoder_params

CELL_KEYS = ("subject", "window_s", "source", "decoder")
ACCURACY_TOLERANCE = 1e-12  # float guard for comparisons of exact accuracies


def permute_within_runs(y: np.ndarray, run: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Labels shuffled within each run, so every run keeps its class counts."""
    y, run = np.asarray(y), np.asarray(run)
    if y.shape != run.shape:
        raise ValueError(f"y and run differ in shape: {y.shape} vs {run.shape}")
    out = y.copy()
    for r in np.unique(run):
        idx = np.flatnonzero(run == r)
        out[idx] = y[idx][rng.permutation(len(idx))]
    return out


def null_accuracies(make_model: Callable[[], Any], trials: Trials, n_permutations: int,
                    rng: np.random.Generator) -> np.ndarray:
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be positive, got {n_permutations}")
    values = np.empty(n_permutations)
    for b in range(n_permutations):
        shuffled = Trials(X=trials.X, y=permute_within_runs(trials.y, trials.run, rng), artifact=trials.artifact,
                          run=trials.run)
        values[b] = accuracy(shuffled.y, leave_one_run_out(make_model, shuffled))
    return values


def null_row(observed: float, null: np.ndarray, quantile: float) -> dict[str, float]:
    """p-value of the observed accuracy and the null's mean, SD and `quantile`."""
    if not 0 < quantile < 1:
        raise ValueError(f"quantile must lie in (0, 1), got {quantile}")
    n_at_least = int(np.sum(null >= observed - ACCURACY_TOLERANCE))
    return {"n_permutations": len(null), "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
            f"null_q{round(quantile * 100):d}": float(np.quantile(null, quantile)),
            "n_null_at_least_observed": n_at_least, "p_value": (1 + n_at_least) / (1 + len(null))}


def cell_rng(seed: int, subject: int, window_s: float, source: str, decoder: str) -> np.random.Generator:
    """One generator per cell, so a cell's shuffles do not depend on the order cells are computed in."""
    return np.random.default_rng([seed, subject, round(window_s * 1000), hash_name(source), hash_name(decoder)])


def hash_name(name: str) -> int:
    """A stable non-negative integer for a config name (Python's `hash` is salted per process)."""
    return int.from_bytes(name.encode("utf-8")[:8].ljust(8, b"\0"), "little")


def subject_rows(runs: list[mne.io.BaseRaw], event_id: Mapping[str, int], config: Mapping[str, Any],
                 subject: int, seed: int) -> list[dict[str, Any]]:
    """Observed LORO accuracy and its permutation null for every window x source x decoder."""
    dataset = DatasetConfig.from_dict(config["dataset"])
    windows = WindowConfig.from_dict(config["windows"])
    order = config["preprocessing"]["filter_order"]
    settings = config["loro_permutation_null"]
    sources = config["eog_check"]["sources"]
    if unknown := set(settings["sources"]) - set(sources):
        raise ValueError(f"sources not in eog_check: {sorted(unknown)}")
    alpha, labels = config["evaluation"]["chance_alpha"], list(event_id)

    rows = []
    for name in settings["sources"]:
        source = sources[name]
        ch_type = source["ch_type"]
        filtered = [preprocess_raw(raw, *source["band_hz"], order, ch_type=ch_type) for raw in runs]
        for length_s in windows.lengths_s:
            trials = extract_windows(filtered, event_id, windows.start_s(dataset.cue_s), length_s,
                                     (dataset.cue_s, dataset.imagery_end_s), config["artifacts"]["annotation"],
                                     picks=ch_type)
            for decoder, params in decoder_params(config, ch_type).items():
                make_model = lambda: make_decoder(decoder, params, seed)  # noqa: E731
                observed = accuracy(trials.y, leave_one_run_out(make_model, trials))
                null = null_accuracies(make_model, trials, settings["n_permutations"],
                                       cell_rng(seed, subject, length_s, name, decoder))
                rows.append({"subject": subject, "window_s": length_s, "source": name, "decoder": decoder,
                             "n_trials": len(trials), "n_runs": len(np.unique(trials.run)), "accuracy": observed,
                             "chance_threshold": chance_threshold(len(trials), len(labels), alpha)}
                            | null_row(observed, null, settings["null_quantile"]))
    return rows


def check_against_recorded(table: pd.DataFrame, recorded: pd.DataFrame) -> None:
    """Every recomputed observed accuracy must equal the EOG check's recorded one."""
    merged = table.merge(recorded[[*CELL_KEYS, "accuracy"]], on=list(CELL_KEYS), how="left",
                         suffixes=("", "_recorded"))
    if merged["accuracy_recorded"].isna().any():
        missing = merged.loc[merged["accuracy_recorded"].isna(), list(CELL_KEYS)]
        raise ValueError(f"cells not in the recorded EOG check:\n{missing.to_string(index=False)}")
    off = (merged["accuracy"] - merged["accuracy_recorded"]).abs() > ACCURACY_TOLERANCE
    if off.any():
        raise ValueError(f"observed accuracies differ from the recorded EOG check in {int(off.sum())} cells:\n"
                         f"{merged.loc[off, [*CELL_KEYS, 'accuracy', 'accuracy_recorded']].to_string(index=False)}")


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    cfg = DatasetConfig.from_dict(config["dataset"])
    check, settings = config["eog_check"], config["loro_permutation_null"]
    require_train_sessions(check["sessions"], cfg)
    dataset = get_dataset(cfg.name)

    rows = []
    for subject in cfg.subjects:
        sessions = load_runs(dataset, subject, cfg)
        runs = [raw for name in check["sessions"] for raw in sessions[name]]
        rows += subject_rows(runs, dataset.event_id, config, subject, seed)
        print(f"subject {subject}: {len(rows)} cells so far")

    table = pd.DataFrame(rows)
    check_against_recorded(table, pd.read_csv(resolve_path(settings["observed"])))
    out = resolve_path(settings["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.assign(**provenance).to_csv(out, index=False)
    print(table.pivot_table(index=["source", "decoder"], columns="window_s", values="p_value",
                            aggfunc=lambda p: int(np.sum(p <= config["evaluation"]["chance_alpha"])))
          .rename_axis(columns="subjects with p <= alpha at window (s)"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

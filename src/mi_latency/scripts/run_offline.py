"""Main offline run: decoders trained on the training session and tested on the test session over the window grid.
Writes one row per subject x decoder x window and one row per test trial.

    uv run python -m mi_latency.scripts.run_offline --config configs/classical_2a.yaml --seed 0   # classical
    uv run python -m mi_latency.scripts.run_offline --config configs/deep_2a.yaml --seed 1        # deep, one call per seed
"""

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import mne
import pandas as pd
from moabb.datasets.base import BaseDataset

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.data import (DatasetConfig, Sessions, Trials, WindowConfig, extract_windows, get_dataset,
                             load_runs, split_sessions)
from mi_latency.decoders import make_decoder
from mi_latency.evaluation import evaluate_subject
from mi_latency.preprocessing import preprocess_raw

Correction = Callable[[mne.io.BaseRaw], mne.io.BaseRaw]
# Builds a per-subject correction of the continuous runs (e.g. EOG regression) from the subject's data.
CorrectionFactory = Callable[[BaseDataset, int, Sessions], Correction]
OnFitted = Callable[[str, float, Any, Trials], None]  # (decoder, window length, fitted model, test trials)


def session_windows(sessions: Sessions, event_id: Mapping[str, int], config: Mapping[str, Any],
                    correct: Correction | None = None) -> Iterator[tuple[float, Trials, Trials]]:
    """(window length, training trials, test trials) per window length; `correct` is applied before the band-pass."""
    dataset = DatasetConfig.from_dict(config["dataset"])
    windows = WindowConfig.from_dict(config["windows"])
    pre = config["preprocessing"]
    split = split_sessions(sessions, dataset.train_sessions, dataset.test_sessions)
    train_runs, test_runs = ([preprocess_raw(correct(raw) if correct else raw, *pre["band_hz"], pre["filter_order"])
                              for raw in runs] for runs in (split.train, split.test))
    trial_span_s = (dataset.cue_s, dataset.imagery_end_s)
    for length_s in windows.lengths_s:
        train, test = (extract_windows(runs, event_id, windows.start_s(dataset.cue_s), length_s, trial_span_s,
                                       config["artifacts"]["annotation"]) for runs in (train_runs, test_runs))
        yield length_s, train, test


def subject_results(sessions: Sessions, event_id: Mapping[str, int], config: Mapping[str, Any],
                    make_model: Callable[[str], Any], correct: Correction | None = None,
                    on_fitted: OnFitted | None = None) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Score rows and per-trial predictions of one subject for every window x decoder.

    `make_model(name)` returns a new, unfitted decoder. `on_fitted(name, length_s, model, test)`, if given, receives
    every fitted model with its test trials.
    """
    labels = list(event_id)
    rows, predictions = [], []
    for length_s, train, test in session_windows(sessions, event_id, config, correct):
        for name in config["decoders"]:
            model = make_model(name)
            row, trials = evaluate_subject(model, train, test, labels, length_s, config["evaluation"]["chance_alpha"])
            rows.append({"decoder": name, "window_s": length_s, "n_train": len(train)} | row | training_summary(model))
            predictions.append(trials.assign(decoder=name, window_s=length_s))
            if on_fitted is not None:
                on_fitted(name, length_s, model, test)
    return rows, pd.concat(predictions, ignore_index=True)


def training_summary(model: Any) -> dict[str, Any]:
    """Training columns of a fitted model that reports them (deep decoders), else none."""
    return model.training_summary() if hasattr(model, "training_summary") else {}


def seeded_outputs(settings: Mapping[str, Any], seed: int) -> tuple[str, str]:
    """(score table, per-trial table) paths for `seed`; a `seeds` list in the section restricts the allowed seeds."""
    if "seeds" in settings and seed not in settings["seeds"]:
        raise ValueError(f"seed {seed} is not in this run's seeds {settings['seeds']}")
    return settings["output"].format(seed=seed), settings["predictions"].format(seed=seed)


def run_all_subjects(config: Mapping[str, Any], seed: int, provenance: Mapping[str, Any], output: str,
                     predictions_output: str, make_correction: CorrectionFactory | None = None) -> None:
    """Loop over subjects; writes the score table and the per-trial table."""
    cfg = DatasetConfig.from_dict(config["dataset"])
    dataset = get_dataset(cfg.name, **cfg.dataset_options)

    def make_model(name: str) -> Any:
        return make_decoder(name, config["decoders"][name], seed)

    rows, predictions = [], []
    for subject in cfg.subjects:
        sessions = load_runs(dataset, subject, cfg)
        correct = make_correction(dataset, subject, sessions) if make_correction else None
        subject_rows, subject_predictions = subject_results(sessions, dataset.event_id, config, make_model, correct)
        rows += [{"subject": subject} | row | provenance for row in subject_rows]
        predictions.append(subject_predictions.assign(subject=subject, **provenance))

    for table, path in ((pd.DataFrame(rows), output), (pd.concat(predictions, ignore_index=True), predictions_output)):
        out = resolve_path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        print(f"wrote {out}")


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    run_all_subjects(config, seed, provenance, *seeded_outputs(config["offline"], seed))


if __name__ == "__main__":
    main()

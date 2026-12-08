"""Learning curve within the training session: every decoder trained on runs 1..k and tested on the last run.

    uv run python -m mi_latency.scripts.learning_curve --config configs/deep_2a.yaml --seed 0
"""

from collections.abc import Mapping
from typing import Any

import mne
import pandas as pd

from mi_latency.cli import load_run
from mi_latency.config import load_config, resolve_path
from mi_latency.data import (DatasetConfig, WindowConfig, extract_windows, get_dataset, load_runs,
                             require_train_sessions)
from mi_latency.decoders import make_decoder
from mi_latency.evaluation import fit_predict, score
from mi_latency.preprocessing import preprocess_raw
from mi_latency.scripts.pilot_deep import check_windows_in_grid
from mi_latency.scripts.run_offline import training_summary

SCORE_COLUMNS = ("n_trials", "accuracy", "kappa", "chance_threshold", "above_chance")


def curve_decoders(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Classical decoders of `classical_config` plus this config's deep decoders with the learning-curve overrides."""
    curve = config["learning_curve"]
    classical = load_config(resolve_path(curve["classical_config"]))["decoders"]
    deep = {name: params | curve["deep_overrides"] for name, params in config["decoders"].items()}
    if clash := set(classical) & set(deep):
        raise ValueError(f"decoders in both configs: {sorted(clash)}")
    return classical | deep


def check_train_runs(n_train_runs: list[int], n_runs: int) -> None:
    if not n_train_runs or min(n_train_runs) < 1 or max(n_train_runs) > n_runs - 1:
        raise ValueError(f"n_train_runs must lie in 1..{n_runs - 1} (the last of {n_runs} runs is the test run), "
                         f"got {n_train_runs}")


def subject_curve(runs: list[mne.io.BaseRaw], event_id: Mapping[str, int], config: Mapping[str, Any],
                  decoders: Mapping[str, Mapping[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Rows per window x k x decoder, tested on the last run."""
    dataset = DatasetConfig.from_dict(config["dataset"])
    windows = WindowConfig.from_dict(config["windows"])
    pre = config["preprocessing"]
    curve = config["learning_curve"]
    check_train_runs(curve["n_train_runs"], len(runs))
    filtered = [preprocess_raw(raw, *pre["band_hz"], pre["filter_order"]) for raw in runs]
    labels = list(event_id)

    rows = []
    for length_s in curve["windows_s"]:
        trials = extract_windows(filtered, event_id, windows.start_s(dataset.cue_s), length_s,
                                 (dataset.cue_s, dataset.imagery_end_s), config["artifacts"]["annotation"])
        test_run = trials.run.max()
        test = trials.select(trials.run == test_run)
        for k in curve["n_train_runs"]:
            train = trials.select(trials.run < k)  # runs 1..k (indices 0..k-1)
            for name, params in decoders.items():
                model = make_decoder(name, params, seed)
                predicted = fit_predict(model, train, test)
                scores = score(test.y, predicted, labels, length_s, config["evaluation"]["chance_alpha"])
                rows.append({"window_s": length_s, "n_train_runs": k, "decoder": name, "n_train": len(train),
                             "test_run": int(test_run) + 1}
                            | {key: scores[key] for key in SCORE_COLUMNS} | training_summary(model))
    return rows


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    cfg = DatasetConfig.from_dict(config["dataset"])
    curve = config["learning_curve"]
    require_train_sessions(curve["sessions"], cfg)
    check_windows_in_grid(curve["windows_s"], config)
    if seed not in curve["seeds"]:
        raise ValueError(f"seed {seed} is not in this run's seeds {curve['seeds']}")
    decoders = curve_decoders(config)
    dataset = get_dataset(cfg.name, **cfg.dataset_options)

    rows = []
    for subject in cfg.subjects:
        sessions = load_runs(dataset, subject, cfg)
        runs = [raw for name in curve["sessions"] for raw in sessions[name]]
        rows += [{"subject": subject} | row | provenance
                 for row in subject_curve(runs, dataset.event_id, config, decoders, seed)]

    out = resolve_path(curve["output"].format(seed=seed))
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)
    print(table.pivot_table(index=["window_s", "n_train_runs"], columns="decoder", values="accuracy",
                            aggfunc="mean").round(3).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

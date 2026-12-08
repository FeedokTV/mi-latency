"""EOG diagnostics (training session only): per-class signed means of bipolar EOG derivations and their decoding,
and time-resolved decoding in sliding windows (pre-cue windows are the null check).

    uv run python -m mi_latency.scripts.eog_diagnostics --config configs/classical_2a.yaml --seed 0
"""

from collections.abc import Mapping, Sequence
from typing import Any

import mne
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.data import (MICROVOLT, DatasetConfig, Trials, WindowConfig, extract_windows, get_dataset,
                             load_runs, require_train_sessions)
from mi_latency.decoders import make_decoder
from mi_latency.evaluation import leave_one_run_out, score
from mi_latency.preprocessing import preprocess_raw
from mi_latency.scripts.eog_check import SCORE_COLUMNS, decoder_params

BIPOLAR_SOURCE = "eog_bipolar_mean"
TIME_DECIMALS = 6  # strips float noise from the np.arange window-start grid


def derivation_index(ch_names: Sequence[str], derivations: Mapping[str, Sequence[str]]) -> list[tuple[int, int]]:
    """(anode, cathode) channel indices of each derivation."""
    return [(list(ch_names).index(anode), list(ch_names).index(cathode)) for anode, cathode in derivations.values()]


def bipolar_means(X: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Mean over samples of each bipolar derivation, trials x derivations."""
    return np.stack([(X[:, a] - X[:, c]).mean(axis=-1) for a, c in pairs], axis=1)


def make_direction_decoder(pairs: list[tuple[int, int]], lda: Mapping[str, Any]) -> Pipeline:
    """Signed bipolar means -> shrinkage LDA with the main-run LDA settings."""
    return Pipeline([("means", FunctionTransformer(bipolar_means, kw_args={"pairs": pairs})),
                     ("lda", LinearDiscriminantAnalysis(solver=lda["lda_solver"], shrinkage=lda["lda_shrinkage"]))])


def scored(trials: Trials, make_model, labels: Sequence[str], window_s: float, alpha: float) -> dict[str, Any]:
    predicted = leave_one_run_out(make_model, trials)
    scores = score(trials.y, predicted, labels, window_s, alpha)
    return {key: scores[key] for key in SCORE_COLUMNS}


def subject_diagnostics(runs: list[mne.io.BaseRaw], event_id: Mapping[str, int], config: Mapping[str, Any],
                        seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(direction rows, time-resolved rows) for one subject's training runs."""
    dataset = DatasetConfig.from_dict(config["dataset"])
    windows = WindowConfig.from_dict(config["windows"])
    diag = config["eog_diagnostics"]
    order = config["preprocessing"]["filter_order"]
    alpha = config["evaluation"]["chance_alpha"]
    labels = list(event_id)
    span = (dataset.cue_s, dataset.imagery_end_s)
    label = config["artifacts"]["annotation"]
    sources = config["eog_check"]["sources"]

    def cut(source_runs, ch_type, start_s, length_s):
        return extract_windows(source_runs, event_id, start_s, length_s, span, label, picks=ch_type)

    low_eog = [preprocess_raw(raw, *diag["direction"]["band_hz"], order, ch_type="eog") for raw in runs]
    eog_names = [low_eog[0].ch_names[i] for i in mne.pick_types(low_eog[0].info, eog=True)]
    pairs = derivation_index(eog_names, diag["direction"]["derivations"])
    lda = config["decoders"]["csp_lda"]

    def class_means(trials: Trials, where: Mapping[str, Any]) -> list[dict[str, Any]]:
        means = bipolar_means(trials.X, pairs) / MICROVOLT
        return [where | {"derivation": derivation, "class": name, "mean_uv": float(means[trials.y == name, j].mean())}
                for j, derivation in enumerate(diag["direction"]["derivations"]) for name in labels]

    direction = []
    for length_s in windows.lengths_s:
        start_s = windows.start_s(dataset.cue_s)
        where = {"kind": "class_mean", "start_s": start_s, "window_s": length_s}
        trials = cut(low_eog, "eog", start_s, length_s)
        direction += class_means(trials, where)
        direction.append(where | {"kind": "decoding", "derivation": "all", "class": "all"}
                         | scored(trials, lambda: make_direction_decoder(pairs, lda), labels, length_s, alpha))

    resolved = diag["time_resolved"]
    filtered = {name: (sources[name]["ch_type"],
                       [preprocess_raw(raw, *sources[name]["band_hz"], order, ch_type=sources[name]["ch_type"])
                        for raw in runs])
                for name in resolved["covariance_sources"]}
    length_s, (pre_lo, pre_hi) = resolved["length_s"], resolved["pre_cue_s"]
    starts = np.arange(resolved["first_start_s"], resolved["last_start_s"] + resolved["step_s"] / 2, resolved["step_s"])
    time_rows = []
    for start_s in starts:
        start_s = round(float(start_s), TIME_DECIMALS)
        where = {"start_s": start_s, "end_s": start_s + length_s, "start_after_cue_s": start_s - dataset.cue_s,
                 "pre_cue": pre_lo <= start_s and start_s + length_s <= pre_hi}
        for name, (ch_type, source_runs) in filtered.items():
            params = decoder_params(config, ch_type)["tangent_space"]
            time_rows.append(where | {"source": name, "decoder": "tangent_space"}
                             | scored(cut(source_runs, ch_type, start_s, length_s),
                                      lambda: make_decoder("tangent_space", params, seed), labels, length_s, alpha))
        bipolar = cut(low_eog, "eog", start_s, length_s)
        time_rows.append(where | {"source": BIPOLAR_SOURCE, "decoder": "bipolar_mean_lda"}
                         | scored(bipolar, lambda: make_direction_decoder(pairs, lda), labels, length_s, alpha))
        direction += class_means(bipolar, {"kind": "class_mean_time", "start_s": start_s, "window_s": length_s})
    return direction, time_rows


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    cfg = DatasetConfig.from_dict(config["dataset"])
    diag = config["eog_diagnostics"]
    require_train_sessions(diag["sessions"], cfg)
    dataset = get_dataset(cfg.name)

    direction, time_rows = [], []
    for subject in cfg.subjects:
        sessions = load_runs(dataset, subject, cfg)
        runs = [raw for name in diag["sessions"] for raw in sessions[name]]
        d, t = subject_diagnostics(runs, dataset.event_id, config, seed)
        direction += [{"subject": subject} | row | provenance for row in d]
        time_rows += [{"subject": subject} | row | provenance for row in t]

    for rows, path in ((direction, diag["direction"]["output"]), (time_rows, diag["time_resolved"]["output"])):
        out = resolve_path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()

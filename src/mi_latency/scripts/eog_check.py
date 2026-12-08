"""EOG-confound check: leave-one-run-out decoding of the class from EEG or the EOG channels, training session only.
The cue arrow can draw glances that correlate with the class, and EOG is not corrected.

    uv run python -m mi_latency.scripts.eog_check --config configs/classical_2a.yaml --seed 0
"""

from collections.abc import Mapping
from typing import Any

import mne
import pandas as pd

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.data import (DatasetConfig, WindowConfig, extract_windows, get_dataset, load_runs,
                             require_train_sessions)
from mi_latency.decoders import make_decoder
from mi_latency.evaluation import leave_one_run_out, score
from mi_latency.preprocessing import preprocess_raw

SCORE_COLUMNS = ("n_trials", "accuracy", "kappa", "chance_threshold", "above_chance")


def decoder_params(config: Mapping[str, Any], ch_type: str) -> dict[str, dict[str, Any]]:
    """Main-run decoder settings with the check's overrides for this channel type."""
    overrides = config["eog_check"].get("decoder_overrides", {}).get(ch_type, {})
    return {name: params | overrides.get(name, {}) for name, params in config["decoders"].items()}


def subject_rows(runs: list[mne.io.BaseRaw], event_id: Mapping[str, int], config: Mapping[str, Any],
                 seed: int) -> list[dict[str, Any]]:
    """Leave-one-run-out scores for every window x source x decoder."""
    dataset = DatasetConfig.from_dict(config["dataset"])
    windows = WindowConfig.from_dict(config["windows"])
    order = config["preprocessing"]["filter_order"]
    alpha = config["evaluation"]["chance_alpha"]
    labels = list(event_id)

    filtered = {name: (source["ch_type"], [preprocess_raw(raw, *source["band_hz"], order, ch_type=source["ch_type"])
                                           for raw in runs])
                for name, source in config["eog_check"]["sources"].items()}
    rows = []
    for length_s in windows.lengths_s:
        for name, (ch_type, source_runs) in filtered.items():
            trials = extract_windows(source_runs, event_id, windows.start_s(dataset.cue_s), length_s,
                                     (dataset.cue_s, dataset.imagery_end_s), config["artifacts"]["annotation"],
                                     picks=ch_type)
            for decoder, params in decoder_params(config, ch_type).items():
                predicted = leave_one_run_out(lambda: make_decoder(decoder, params, seed), trials)
                scores = score(trials.y, predicted, labels, length_s, alpha)
                rows.append({"window_s": length_s, "source": name, "decoder": decoder,
                             "n_channels": trials.X.shape[1], "n_runs": len(set(trials.run))}
                            | {key: scores[key] for key in SCORE_COLUMNS})
    return rows


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    cfg = DatasetConfig.from_dict(config["dataset"])
    check = config["eog_check"]
    require_train_sessions(check["sessions"], cfg)
    dataset = get_dataset(cfg.name)

    rows = []
    for subject in cfg.subjects:
        sessions = load_runs(dataset, subject, cfg)
        runs = [raw for name in check["sessions"] for raw in sessions[name]]
        rows += [{"subject": subject} | row | provenance for row in subject_rows(runs, dataset.event_id, config, seed)]

    table = pd.DataFrame(rows)
    out = resolve_path(check["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.pivot_table(index=["source", "decoder"], columns="window_s", values="above_chance", aggfunc="sum")
          .rename_axis(columns="subjects above chance at window (s)"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

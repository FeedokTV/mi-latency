"""Structure of the recordings, one row per subject x session: runs, trials, expert-marked artifact trials and, for
training sessions only (test sessions must not inform choices), trial onset and spacing facts.

    uv run python -m mi_latency.scripts.dataset_facts --config configs/sanity_2a.yaml --seed 0
"""

import mne
import numpy as np
import pandas as pd

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.data import ARTIFACT_LABEL, DatasetConfig, event_times_s, get_dataset, load_runs, trial_counts


def count_annotations(runs: list[mne.io.BaseRaw], label: str) -> int:
    return int(sum(np.sum(raw.annotations.description == label) for raw in runs))


def onset_and_spacing(onsets_per_run: list[np.ndarray], gap_threshold_s: float | None = None) -> dict[str, float]:
    """Earliest first-trial onset and min/median/max trial spacing (s); with `gap_threshold_s`, the spacings above it."""
    runs = [onsets for onsets in onsets_per_run if onsets.size]
    if not runs:
        raise ValueError("no trials in any run")
    gaps = np.concatenate([np.diff(onsets) for onsets in runs])
    facts = {
        "first_trial_onset_min_s": float(min(onsets[0] for onsets in runs)),
        "trial_spacing_min_s": float(gaps.min()) if gaps.size else np.nan,
        "trial_spacing_median_s": float(np.median(gaps)) if gaps.size else np.nan,
        "trial_spacing_max_s": float(gaps.max()) if gaps.size else np.nan,
    }
    if gap_threshold_s is not None:
        if gap_threshold_s <= 0:
            raise ValueError(f"gap_threshold_s must be positive, got {gap_threshold_s}")
        facts[f"n_gaps_over_{gap_threshold_s:g}s"] = int(np.sum(gaps > gap_threshold_s))
    return facts


def main(argv: list[str] | None = None) -> None:
    config, _, provenance = load_run(__doc__, argv)
    cfg = DatasetConfig.from_dict(config["dataset"])
    dataset = get_dataset(cfg.name, **cfg.dataset_options)
    gap_threshold_s = config["dataset_facts"].get("gap_threshold_s")

    rows = []
    for subject in cfg.subjects:
        for session, runs in load_runs(dataset, subject, cfg).items():
            row = {"subject": subject, "session": session, "split": "train" if session in cfg.train_sessions else "test",
                   "n_runs": len(runs), "n_trials": sum(trial_counts(runs, dataset.event_id).values()),
                   "n_artifact_trials": count_annotations(runs, ARTIFACT_LABEL)}
            if session in cfg.train_sessions:
                row |= onset_and_spacing([event_times_s(raw, dataset.event_id) for raw in runs], gap_threshold_s)
            rows.append(row | provenance)

    table = pd.DataFrame(rows)
    out = resolve_path(config["dataset_facts"]["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.drop(columns=list(provenance)).round(3).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

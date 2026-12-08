"""EOG-regression sensitivity run: the main offline run on EEG corrected with coefficients fitted on the training
session's eye-movement calibration run. Also writes EEG-EOG correlations before and after the correction.

    uv run python -m mi_latency.scripts.run_offline_eogreg --config configs/classical_2a.yaml --seed 0   # classical
    uv run python -m mi_latency.scripts.run_offline_eogreg --config configs/deep_2a.yaml --seed 0        # deep
"""

from collections.abc import Mapping
from typing import Any

import mne
import numpy as np
import pandas as pd
from moabb.datasets.base import BaseDataset

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.data import DatasetConfig, Sessions, calibration_file, load_calibration_run
from mi_latency.preprocessing import (Derivations, apply_eog_regression, bipolar_eog, design_bandpass,
                                      filter_continuous, fit_eog_regression)
from mi_latency.scripts.run_offline import Correction, run_all_subjects, seeded_outputs


def eeg_eog_correlation(runs: list[mne.io.BaseRaw], derivations: Derivations,
                        sos: np.ndarray | None = None) -> np.ndarray:
    """Correlation (EEG channels x derivations) over the concatenated runs; with `sos`, causally filtered first."""
    def signals(raw):
        eeg, eog = raw.get_data(picks="eeg"), bipolar_eog(raw, derivations)
        return (eeg, eog) if sos is None else (filter_continuous(eeg, sos), filter_continuous(eog, sos))

    eeg, eog = (np.concatenate(parts, axis=1) for parts in zip(*(signals(raw) for raw in runs)))
    n_eeg = len(eeg)
    return np.corrcoef(np.vstack([eeg, eog]))[:n_eeg, n_eeg:]


def correction_check_rows(train_runs: list[mne.io.BaseRaw], correct: Correction, derivations: Derivations,
                          config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Correlation rows per channel x derivation x band, before and after the correction."""
    pre = config["preprocessing"]
    sos = design_bandpass(*pre["band_hz"], pre["filter_order"], train_runs[0].info["sfreq"])
    corrected = [correct(raw) for raw in train_runs]
    channels = [train_runs[0].ch_names[i] for i in mne.pick_types(train_runs[0].info, eeg=True)]
    rows = []
    for band, band_sos in (("recorded", None), ("decoding", sos)):
        before = eeg_eog_correlation(train_runs, derivations, band_sos)
        after = eeg_eog_correlation(corrected, derivations, band_sos)
        for i, channel in enumerate(channels):
            for j, derivation in enumerate(derivations):
                rows.append({"channel": channel, "derivation": derivation, "band": band,
                             "corr_before": before[i, j], "corr_after": after[i, j]})
    return rows


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    cfg = DatasetConfig.from_dict(config["dataset"])
    settings = config["eog_regression"]
    outputs = seeded_outputs(settings, seed)  # checks the seed before any data is read
    derivations = settings["bipolar_eog"]
    (calibration_session,) = settings["calibration_files"]  # one training session (2a)
    check_rows = []

    def make_correction(dataset: BaseDataset, subject: int, sessions: Sessions) -> Correction:
        path = calibration_file(dataset, cfg, settings["calibration_files"], calibration_session, subject)
        train_runs = sessions[calibration_session]
        info = mne.pick_info(train_runs[0].info, mne.pick_types(train_runs[0].info, eeg=True, eog=True))
        coef = fit_eog_regression(load_calibration_run(path, info), derivations)

        def correct(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
            return apply_eog_regression(raw, coef, derivations)

        check_rows.extend({"subject": subject} | row | provenance
                          for row in correction_check_rows(train_runs, correct, derivations, config))
        return correct

    run_all_subjects(config, seed, provenance, *outputs, make_correction)
    out = resolve_path(settings["check_output"])
    pd.DataFrame(check_rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

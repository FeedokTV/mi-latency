"""Download every subject of the configured dataset and print runs, sampling rate, channels and trials per session.

    uv run python -m mi_latency.scripts.download_data --config configs/sanity_2a.yaml --seed 0
"""

import mne

from mi_latency.cli import load_run
from mi_latency.data import DatasetConfig, get_dataset, load_runs, split_sessions, trial_counts


def main() -> None:
    config, _, _ = load_run(__doc__)
    cfg = DatasetConfig.from_dict(config["dataset"])
    dataset = get_dataset(cfg.name)
    print(f"{cfg.name}: data in {cfg.data_dir}; event_id {dataset.event_id}; interval {dataset.interval}")
    for subject in cfg.subjects:
        sessions = load_runs(dataset, subject, cfg)
        split_sessions(sessions, cfg.train_sessions, cfg.test_sessions)  # fails loudly on unexpected session names
        for name, runs in sessions.items():
            info = runs[0].info
            eeg = len(mne.pick_types(info, eeg=True))
            counts = dict(sorted(trial_counts(runs, dataset.event_id).items()))
            print(f"subject {subject} session {name}: {len(runs)} runs, {info['sfreq']:g} Hz, {eeg} EEG ch, {counts}")


if __name__ == "__main__":
    main()

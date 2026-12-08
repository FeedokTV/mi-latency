"""Training-session pilot of the deep decoders: per-epoch history and fit time, fitted as in the main run.

    uv run python -m mi_latency.scripts.pilot_deep --config configs/deep_2a.yaml --seed 0
"""

import time
from collections.abc import Mapping
from typing import Any

import mne
import pandas as pd

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.data import (DatasetConfig, WindowConfig, extract_windows, get_dataset, load_runs,
                             require_train_sessions)
from mi_latency.decoders import make_decoder
from mi_latency.preprocessing import preprocess_raw
from mi_latency.sysinfo import collect_sysinfo

HISTORY_KEYS = ("train_loss", "valid_loss", "valid_acc", "dur")  # skorch history columns kept per epoch
LR_KEY = "event_lr"  # written by skorch's LRScheduler; absent without a scheduler
MACHINE_KEYS = ("cpu_model", "cpu_physical_cores", "power_plan", "on_ac_power")


def check_windows_in_grid(windows_s: list[float], config: Mapping[str, Any]) -> None:
    """Diagnostic windows must be a non-empty subset of the main-run grid."""
    grid = WindowConfig.from_dict(config["windows"]).lengths_s
    if not windows_s or set(map(float, windows_s)) - set(grid):
        raise ValueError(f"windows must be a non-empty subset of the grid {grid}, got {windows_s}")


def subject_pilot(runs: list[mne.io.BaseRaw], event_id: Mapping[str, int], config: Mapping[str, Any],
                  seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fit every deep decoder at the pilot windows; returns (summary rows, history rows)."""
    dataset = DatasetConfig.from_dict(config["dataset"])
    windows = WindowConfig.from_dict(config["windows"])
    pre = config["preprocessing"]
    filtered = [preprocess_raw(raw, *pre["band_hz"], pre["filter_order"]) for raw in runs]

    summary, history = [], []
    for length_s in config["pilot"]["windows_s"]:
        trials = extract_windows(filtered, event_id, windows.start_s(dataset.cue_s), length_s,
                                 (dataset.cue_s, dataset.imagery_end_s), config["artifacts"]["annotation"])
        for name, params in config["decoders"].items():
            start = time.perf_counter()
            model = make_decoder(name, params, seed).fit(trials.X, trials.y, trials.run)
            fit_s = time.perf_counter() - start
            key = {"decoder": name, "window_s": length_s}
            constant_lr = model.net_.optimizer_.param_groups[0]["lr"]  # what the optimizer used, not the config
            epochs = [key | {"epoch": row["epoch"], "lr": row.get(LR_KEY, constant_lr)}
                      | {k: row[k] for k in HISTORY_KEYS}
                      for row in model.net_.history]
            best = epochs[model.best_epoch_ - 1]
            n_valid = int((trials.run == trials.run.max()).sum())
            summary.append(key | {
                "n_train": len(trials) - n_valid, "n_valid": n_valid, "fit_s": fit_s,
                "n_epochs": model.n_epochs_, "max_epochs": params["max_epochs"], "best_epoch": model.best_epoch_,
                "best_valid_loss": best["valid_loss"], "best_valid_acc": best["valid_acc"],
                "mean_epoch_s": fit_s / model.n_epochs_, "n_threads": params["n_threads"],
            })
            history += epochs
    return summary, history


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    cfg = DatasetConfig.from_dict(config["dataset"])
    pilot = config["pilot"]
    require_train_sessions(pilot["sessions"], cfg)
    check_windows_in_grid(pilot["windows_s"], config)
    if outside := set(pilot["subjects"]) - set(cfg.subjects):
        raise ValueError(f"pilot subjects not in the dataset config: {sorted(outside)}")
    dataset = get_dataset(cfg.name, **cfg.dataset_options)
    machine = {key: value for key, value in collect_sysinfo().items() if key in MACHINE_KEYS}

    summary, history = [], []
    for subject in pilot["subjects"]:
        sessions = load_runs(dataset, subject, cfg)
        runs = [raw for name in pilot["sessions"] for raw in sessions[name]]
        subject_summary, subject_history = subject_pilot(runs, dataset.event_id, config, seed)
        summary += [{"subject": subject} | row | machine | provenance for row in subject_summary]
        history += [{"subject": subject} | row | provenance for row in subject_history]

    for rows, path in ((summary, pilot["summary_output"]), (history, pilot["history_output"])):
        out = resolve_path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"wrote {out}")
    print(pd.DataFrame(summary)[["subject", "decoder", "window_s", "fit_s", "n_epochs", "best_epoch",
                                 "best_valid_loss", "best_valid_acc"]].to_string(index=False))


if __name__ == "__main__":
    main()

"""Check whether MOABB events sit at trial start (t = 0) or at the cue (t = 2 s, desc_2a.pdf) from bursts of global
field power after the tone and the cue (training sessions; zero-phase filter, not part of the decoder).
Peak-to-baseline ratios exceed 1 even for noise, so compare windows with each other.

    uv run python -m mi_latency.scripts.check_event_timing --config configs/sanity_2a.yaml --seed 0 [--section NAME]
"""

import argparse

import numpy as np
import pandas as pd

from mi_latency.cli import load_run_args
from mi_latency.config import resolve_path
from mi_latency.data import DatasetConfig, epoch_runs, get_dataset, load_runs, require_train_sessions
from mi_latency.erd import time_mask


def global_field_power(evoked: np.ndarray) -> np.ndarray:
    """Standard deviation across channels at each time point; `evoked` is channels x times."""
    return evoked.std(axis=0)


def window_peaks(
    gfp: np.ndarray, times: np.ndarray, windows: dict[str, list[float]], baseline: list[float]
) -> dict[str, tuple[float, float]]:
    """For each named [start, end] window: (time of the GFP peak, peak / mean baseline GFP)."""
    baseline_level = gfp[time_mask(times, *baseline)].mean()
    if baseline_level <= 0:
        raise ValueError("baseline GFP is zero; ratios are undefined")
    peaks = {}
    for name, (start, end) in windows.items():
        mask = time_mask(times, start, end)
        i = int(np.argmax(gfp[mask]))
        peaks[name] = (float(times[mask][i]), float(gfp[mask][i] / baseline_level))
    return peaks


DEFAULT_SECTION = "event_timing_check"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--section", default=DEFAULT_SECTION, help="config section with the check's settings")


def main(argv: list[str] | None = None) -> None:
    config, _, provenance, args = load_run_args(__doc__, argv, add_arguments)
    cfg = DatasetConfig.from_dict(config["dataset"])
    if args.section not in config:
        raise KeyError(f"config has no section {args.section!r}")
    check = config[args.section]
    require_train_sessions(check["sessions"], cfg)
    dataset = get_dataset(cfg.name)

    rows = []
    for subject in cfg.subjects:
        sessions = load_runs(dataset, subject, cfg)
        runs = [raw.copy().filter(*check["band_hz"], picks="eeg", verbose=False)
                for name in check["sessions"] for raw in sessions[name]]
        epochs = epoch_runs(runs, dataset.event_id, check["tmin_s"], check["tmax_s"], tuple(check["baseline_s"]))
        gfp = global_field_power(epochs.average().get_data())
        for window, (peak_time, ratio) in window_peaks(gfp, epochs.times, check["windows_s"], check["baseline_s"]).items():
            start, end = check["windows_s"][window]
            rows.append({"subject": subject, "window": window, "window_start_s": start, "window_end_s": end,
                         "peak_time_s": peak_time, "peak_to_baseline": ratio, "n_epochs": len(epochs),
                         "band_low_hz": check["band_hz"][0], "band_high_hz": check["band_hz"][1],
                         "baseline_start_s": check["baseline_s"][0], "baseline_end_s": check["baseline_s"][1],
                         **provenance})

    table = pd.DataFrame(rows)
    out = resolve_path(check["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.pivot(index="subject", columns="window", values="peak_to_baseline").round(1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

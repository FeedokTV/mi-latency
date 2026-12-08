"""ERD lateralisation: C3 - C4 difference of summary-window ERD% with a trial bootstrap interval (training session;
descriptive, not corrected for multiple comparisons).

    uv run python -m mi_latency.scripts.erd_lateralization --config configs/sanity_2a.yaml --seed 0
"""

from typing import Any

import numpy as np
import pandas as pd

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.erd import (
    SubjectERD,
    bootstrap_window_erd,
    erd_percent,
    percentile_interval,
    trial_averaged_power,
    window_mean,
)
from mi_latency.scripts.plot_erd import subject_erd, training_runs

# Sign of (first - second channel) expected for contralateral ERD with channels [C3, C4].
EXPECTED_SIGN = {"right_hand": -1, "left_hand": 1}


def lateralization(res: SubjectERD, channels: list[str], reference: tuple[float, float],
                   window: tuple[float, float], n_resamples: int, ci_percent: float,
                   rng: np.random.Generator) -> list[dict[str, Any]]:
    """Per class: first minus second channel of the window-mean ERD%, with a bootstrap percentile interval.
    The reference is recomputed in every resample; point estimates use unsmoothed power, as the bootstrap does."""
    first, second = res.channels.index(channels[0]), res.channels.index(channels[1])
    rows = []
    for name, epochs in res.epochs.items():
        point = window_mean(erd_percent(trial_averaged_power(epochs), res.times, reference), res.times, window)
        boot = bootstrap_window_erd(epochs, res.times, reference, window, n_resamples, rng)
        low, high = percentile_interval(boot[:, first] - boot[:, second], ci_percent)
        rows.append({"class": name, "difference": f"{channels[0]} - {channels[1]}",
                     "erd_first_percent": float(point[first]), "erd_second_percent": float(point[second]),
                     "erd_difference_percent": float(point[first] - point[second]), "ci_low": low, "ci_high": high,
                     "ci_percent": ci_percent, "n_resamples": n_resamples, "n_trials": res.n_trials[name]})
    return rows


def verdict(row: dict[str, Any]) -> str:
    """'contralateral' / 'ipsilateral' if the interval excludes 0 (by its sign), else 'unclear'."""
    if row["ci_low"] > 0 or row["ci_high"] < 0:
        sign = 1 if row["ci_low"] > 0 else -1
        expected = EXPECTED_SIGN.get(row["class"])
        if expected is None:
            return "no expectation"
        return "contralateral" if sign == expected else "ipsilateral"
    return "unclear"


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    erd_cfg, lat_cfg = config["erd"], config["erd_lateralization"]
    order = config["preprocessing"]["filter_order"]
    _, dataset, runs = training_runs(config, lat_cfg["subjects"])
    window = tuple(erd_cfg["summary_window_s"])
    rng = np.random.default_rng(seed)

    rows = []
    for subject, raws in runs.items():
        for band_name, band in lat_cfg["bands_hz"].items():
            res = subject_erd(raws, dataset.event_id, erd_cfg, tuple(band), order, tmin_s=lat_cfg["tmin_s"])
            for ref_name, reference in lat_cfg["references_s"].items():
                for row in lateralization(res, erd_cfg["channels"], tuple(reference), window,
                                          lat_cfg["n_resamples"], lat_cfg["ci_percent"], rng):
                    rows.append({"subject": subject, "band": band_name, "band_low_hz": band[0], "band_high_hz": band[1],
                                 "reference": ref_name, "reference_start_s": reference[0],
                                 "reference_end_s": reference[1], **row, "verdict": verdict(row), **provenance})

    table = pd.DataFrame(rows)
    out = resolve_path(lat_cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.pivot_table(index=["band", "reference", "class"], columns="verdict", values="subject",
                            aggfunc="count", fill_value=0).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

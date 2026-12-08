"""ERD reference-interval check (training session): evoked share of power in each candidate reference and ERD% from
total vs induced power. A reference is clean when its evoked share is small and both ERD% agree.

    uv run python -m mi_latency.scripts.check_erd_reference --config configs/sanity_2a.yaml --seed 0
"""

import pandas as pd

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.erd import erd_percent, evoked_share, induced_power, time_mask, trial_averaged_power, window_mean
from mi_latency.scripts.plot_erd import subject_erd, training_runs


def main(argv: list[str] | None = None) -> None:
    config, _, provenance = load_run(__doc__, argv)
    erd_cfg, check = config["erd"], config["erd_reference_check"]
    order = config["preprocessing"]["filter_order"]
    _, dataset, runs = training_runs(config)
    window = tuple(erd_cfg["summary_window_s"])

    rows = []
    for subject, raws in runs.items():
        res = subject_erd(raws, dataset.event_id, erd_cfg, tuple(erd_cfg["band_hz"]), order, tmin_s=check["tmin_s"])
        for name, epochs in res.epochs.items():
            total, induced, share = trial_averaged_power(epochs), induced_power(epochs), evoked_share(epochs)
            for ref_name, reference in check["references_s"].items():
                reference = tuple(reference)
                erd_total = window_mean(erd_percent(total, res.times, reference), res.times, window)
                erd_induced = window_mean(erd_percent(induced, res.times, reference), res.times, window)
                in_reference = share[:, time_mask(res.times, *reference)]
                for ch, channel in enumerate(res.channels):
                    rows.append({"subject": subject, "class": name, "channel": channel, "reference": ref_name,
                                 "reference_start_s": reference[0], "reference_end_s": reference[1],
                                 "erd_total_percent": erd_total[ch], "erd_induced_percent": erd_induced[ch],
                                 "evoked_share_mean": in_reference[ch].mean(), "evoked_share_max": in_reference[ch].max(),
                                 "n_trials": res.n_trials[name], **provenance})

    table = pd.DataFrame(rows)
    out = resolve_path(check["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.pivot_table(index=["subject", "class", "channel"], columns="reference",
                            values=["erd_total_percent", "erd_induced_percent", "evoked_share_max"]).round(2).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

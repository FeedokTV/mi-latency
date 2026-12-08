"""Time x frequency ERD maps at C3/C4 (training session): the `plot_erd` method repeated over narrow bands.
Each band's curve lags by its own filter's group delay (written to the CSV).

    uv run python -m mi_latency.scripts.plot_erd_map --config configs/sanity_2a.yaml --seed 0
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.data import DatasetConfig
from mi_latency.erd import SubjectERD, time_mask, window_mean
from mi_latency.scripts.plot_erd import band_delay_ms, mark_trial_events, plt, subject_erd, training_runs

# Diverging: blue = power decrease (ERD), red = increase (ERS), gray midpoint = no change.
ERD_CMAP = LinearSegmentedColormap.from_list("erd", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#b52f2e"])


def frequency_bands(low_hz: float, high_hz: float, width_hz: float) -> list[tuple[float, float]]:
    """Adjacent bands of `width_hz`; the last band is cut at `high_hz`."""
    if width_hz <= 0 or low_hz >= high_hz:
        raise ValueError(f"need width > 0 and low < high, got {width_hz}, [{low_hz}, {high_hz}]")
    edges = np.append(np.arange(low_hz, high_hz, width_hz), high_hz)
    return [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:])]


def plot_maps(maps: dict[int, list[SubjectERD]], bands: list[tuple[float, float]], erd_cfg: dict[str, Any],
              cfg: DatasetConfig, path: Path) -> None:
    """Rows: subject x class; columns: channels. The colour scale is set inside the summary window, so the large
    responses right after the tone clip instead of washing it out."""
    channels, classes = erd_cfg["channels"], erd_cfg["classes"]
    rows = [(subject, name) for subject in maps for name in classes]
    window = tuple(erd_cfg["summary_window_s"])
    limit = max(np.abs(res.curves[name][..., time_mask(res.times, *window)]).max()
                for per_band in maps.values() for res in per_band for name in classes)
    norm = TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit)
    centers = [np.mean(band) for band in bands]
    fig, axes = plt.subplots(len(rows), len(channels), figsize=(4.2 * len(channels), 2.3 * len(rows)),
                             sharex=True, sharey=True, squeeze=False)
    for r, (subject, name) in enumerate(rows):
        per_band = maps[subject]
        times = per_band[0].times
        for c, channel in enumerate(channels):
            ax = axes[r, c]
            ch = per_band[0].channels.index(channel)
            grid = np.vstack([res.curves[name][ch] for res in per_band])  # bands x times
            mesh = ax.pcolormesh(times, centers, grid, cmap=ERD_CMAP, norm=norm, shading="nearest")
            mark_trial_events(ax, erd_cfg, cfg)
            ax.set_title(f"Subject {subject} · {name.replace('_', ' ')} · {channel}", fontsize=10, loc="left")
            if c == 0:
                ax.set_ylabel("Frequency (Hz)")
            if r == len(rows) - 1:
                ax.set_xlabel(f"Time from trial start (s); cue at {cfg.cue_s:g} s")
    bar = fig.colorbar(mesh, ax=axes, shrink=0.6, pad=0.02, extend="both")
    bar.set_label(f"Power change vs {erd_cfg['reference_s']} s (%)\nblue = decrease (ERD), red = increase (ERS)")
    fig.suptitle("ERD/ERS maps, training session; shaded = summary window", fontsize=10, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    config, _, provenance = load_run(__doc__, argv)
    erd_cfg, map_cfg, order = config["erd"], config["erd_map"], config["preprocessing"]["filter_order"]
    cfg, dataset, runs = training_runs(config)
    bands = frequency_bands(*map_cfg["freq_range_hz"], map_cfg["band_width_hz"])
    sfreq = next(iter(runs.values()))[0].info["sfreq"]
    delays = {band: band_delay_ms(band, order, sfreq) for band in bands}
    reference = {"reference_start_s": erd_cfg["reference_s"][0], "reference_end_s": erd_cfg["reference_s"][1]}

    maps, rows = {}, []
    for subject, raws in runs.items():
        maps[subject] = [subject_erd(raws, dataset.event_id, erd_cfg, band, order) for band in bands]
        for band, res in zip(bands, maps[subject]):
            for name, curve in res.curves.items():
                summary = window_mean(curve, res.times, tuple(erd_cfg["summary_window_s"]))
                for channel, value in zip(res.channels, summary):
                    rows.append({"subject": subject, "channel": channel, "class": name, "band_low_hz": band[0],
                                 "band_high_hz": band[1], "erd_percent": value, "n_trials": res.n_trials[name],
                                 **reference, "group_delay_ms": delays[band], **provenance})

    table = pd.DataFrame(rows)
    out, figure = resolve_path(map_cfg["output"]), resolve_path(map_cfg["figure"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    plot_maps(maps, bands, erd_cfg, cfg, figure)
    print(table.pivot_table(index=["subject", "class", "channel"], columns="band_low_hz", values="erd_percent").round(0))
    print(f"wrote {out} and {figure}")


if __name__ == "__main__":
    main()

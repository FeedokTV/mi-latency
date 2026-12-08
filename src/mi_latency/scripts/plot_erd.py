"""ERD sanity check: mu-band power change at C3/C4 for left- vs right-hand imagery (training session), for the
post-tone and the pre-tone reference interval. Curves lag by the causal filter's group delay (written to the CSV).

    uv run python -m mi_latency.scripts.plot_erd --config configs/sanity_2a.yaml --seed 0
"""

from pathlib import Path
from typing import Any

import matplotlib
import mne
import numpy as np
import pandas as pd

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.data import DatasetConfig, get_dataset, load_runs, require_train_sessions
from mi_latency.erd import SubjectERD, compute_subject_erd, window_mean
from mi_latency.preprocessing import design_bandpass, group_delay_s

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

# Line style as well as colour, so colour is not the only cue.
CLASS_STYLE = {"left_hand": ("#2a78d6", "-"), "right_hand": ("#eb6834", "--")}
INK_MUTED, GRID = "#6b6a63", "#e5e4df"
MS_PER_S = 1000


def subject_erd(raws: list[mne.io.BaseRaw], event_id: dict[str, int], erd_cfg: dict[str, Any],
                band_hz: tuple[float, float], order: int, tmin_s: float | None = None,
                reference_s: tuple[float, float] | None = None) -> SubjectERD:
    """`compute_subject_erd` with the config's `erd` settings; epoch start and reference may be overridden."""
    tmin = erd_cfg["tmin_s"] if tmin_s is None else tmin_s
    reference = tuple(erd_cfg["reference_s"]) if reference_s is None else tuple(reference_s)
    return compute_subject_erd(
        raws, event_id, erd_cfg["classes"], erd_cfg["channels"], band_hz, order,
        (tmin, erd_cfg["tmax_s"]), reference, erd_cfg["smoothing_s"],
    )


def training_runs(config: dict[str, Any], subjects: list[int] | None = None
                  ) -> tuple[DatasetConfig, Any, dict[int, list[mne.io.BaseRaw]]]:
    """Dataset config, MOABB dataset and each subject's training-session runs; refuses test sessions."""
    cfg = DatasetConfig.from_dict(config["dataset"])
    erd_cfg = config["erd"]
    require_train_sessions(erd_cfg["sessions"], cfg)
    dataset = get_dataset(cfg.name)
    runs = {}
    for subject in erd_cfg["subjects"] if subjects is None else subjects:
        sessions = load_runs(dataset, subject, cfg)
        runs[subject] = [raw for name in erd_cfg["sessions"] for raw in sessions[name]]
    return cfg, dataset, runs


def band_delay_ms(band_hz: tuple[float, float], order: int, sfreq: float) -> float:
    """Group delay of the causal band-pass at the band center, in ms."""
    center = float(np.mean(band_hz))
    return float(group_delay_s(design_bandpass(*band_hz, order, sfreq), sfreq, [center])[0] * MS_PER_S)


def mark_trial_events(ax, erd_cfg: dict[str, Any], cfg: DatasetConfig) -> None:
    ax.axvspan(*erd_cfg["summary_window_s"], color=INK_MUTED, alpha=0.08, linewidth=0)
    for t in (cfg.cue_s, cfg.imagery_end_s):
        ax.axvline(t, color=INK_MUTED, linewidth=0.8, linestyle=":")


def plot(results: dict[int, SubjectERD], erd_cfg: dict[str, Any], cfg: DatasetConfig,
         reference_s: list[float], path: Path) -> None:
    channels = erd_cfg["channels"]
    fig, axes = plt.subplots(len(results), len(channels), figsize=(4.2 * len(channels), 2.8 * len(results)),
                             sharex=True, sharey=True, squeeze=False)
    for row, (subject, res) in enumerate(results.items()):
        for col, channel in enumerate(channels):
            ax = axes[row, col]
            mark_trial_events(ax, erd_cfg, cfg)
            ax.axhline(0, color=INK_MUTED, linewidth=0.8)
            for name, curve in res.curves.items():
                color, style = CLASS_STYLE[name]
                ax.plot(res.times, curve[res.channels.index(channel)], color=color, linestyle=style,
                        linewidth=2, label=name.replace("_", " "))
            ax.set_title(f"Subject {subject} · {channel}", fontsize=10, loc="left")
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel("Mu power change (%)")
            if row == len(results) - 1:
                ax.set_xlabel(f"Time from trial start (s); cue at {cfg.cue_s:g} s")
    axes[0, -1].legend(frameon=False, fontsize=9, loc="lower left")
    low, high = erd_cfg["band_hz"]
    fig.suptitle(f"Mu ({low:g}–{high:g} Hz) power change vs {list(reference_s)} s, training session; "
                 "shaded = summary window", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    config, _, provenance = load_run(__doc__, argv)
    erd_cfg, order = config["erd"], config["preprocessing"]["filter_order"]
    cfg, dataset, runs = training_runs(config)
    band = tuple(erd_cfg["band_hz"])
    pre = erd_cfg["pre_tone_reference"]
    variants = {  # name -> (epoch start, reference, figure)
        "post_tone": (erd_cfg["tmin_s"], erd_cfg["reference_s"], erd_cfg["figure"]),
        "pre_tone": (pre["tmin_s"], pre["reference_s"], pre["figure"]),
    }

    rows = []
    for ref_name, (tmin, reference, figure) in variants.items():
        results = {}
        for subject, raws in runs.items():
            res = results[subject] = subject_erd(raws, dataset.event_id, erd_cfg, band, order, tmin, reference)
            delay = band_delay_ms(band, order, raws[0].info["sfreq"])
            for name, curve in res.curves.items():
                summary = window_mean(curve, res.times, tuple(erd_cfg["summary_window_s"]))
                for channel, value in zip(res.channels, summary):
                    rows.append({"reference": ref_name, "reference_start_s": reference[0],
                                 "reference_end_s": reference[1], "subject": subject, "channel": channel,
                                 "class": name, "erd_percent": value, "n_trials": res.n_trials[name],
                                 "group_delay_ms": delay, **provenance})
        plot(results, erd_cfg, cfg, reference, resolve_path(figure))

    table = pd.DataFrame(rows)
    out = resolve_path(erd_cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.pivot_table(index=["reference", "subject", "channel"], columns="class", values="erd_percent").round(1))
    print(f"mu filter group delay at band center: {table['group_delay_ms'].iloc[0]:.0f} ms")
    print(f"wrote {out} and {len(variants)} figures")


if __name__ == "__main__":
    main()

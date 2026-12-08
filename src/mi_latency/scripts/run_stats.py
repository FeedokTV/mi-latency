"""Statistics of the window x decoder results (Friedman, Wilcoxon-Holm, Page, H2, H4), deep decoders averaged over
seeds. With configs/deep_2a_fixed_epochs.yaml: the post-hoc fixed-epoch set.

    uv run python -m mi_latency.scripts.run_stats --config configs/deep_2a.yaml --seed 0
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from mi_latency import stats
from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.scripts.run_offline import seeded_outputs


def load_scores(config: Mapping[str, Any]) -> pd.DataFrame:
    """Classical and deep score rows (every seed of the `offline` run) in one table."""
    deep = [pd.read_csv(resolve_path(seeded_outputs(config["offline"], seed)[0])) for seed in config["offline"]["seeds"]]
    classical = pd.read_csv(resolve_path(config["statistics"]["classical_results"]))
    if overlap := set(classical[stats.DECODER]) & set(pd.concat(deep)[stats.DECODER]):
        raise ValueError(f"decoders in both the classical and the deep results: {sorted(overlap)}")
    return pd.concat([classical, *deep], ignore_index=True)


def analyse(scores: pd.DataFrame, settings: Mapping[str, Any], rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    alpha, metric = settings["alpha"], settings["comparison_metric"]
    values = stats.subject_means(scores, metric)
    windows = sorted(values[stats.WINDOW].unique())

    friedman, wilcoxon = [], []
    for window in windows:
        table = stats.wide(values[values[stats.WINDOW] == window], metric, stats.DECODER)
        friedman.append({stats.WINDOW: window, "metric": metric} | stats.friedman(table))
        wilcoxon.append(stats.pairwise_wilcoxon(table, alpha).assign(**{stats.WINDOW: window, "metric": metric}))

    # A child generator, so the permutation draws leave the bootstrap stream below unchanged.
    page_rng = rng.spawn(1)[0]
    page = pd.DataFrame([{stats.DECODER: decoder, "metric": metric}
                         | stats.page_trend(stats.wide(group, metric, stats.WINDOW)[windows],
                                            settings["permutation_resamples"], page_rng)
                         for decoder, group in values.groupby(stats.DECODER)])
    page["reject"], page["p_holm"] = stats.holm(page["p"], alpha)

    first, second = settings["h2_pair"]
    h2_values = stats.subject_means(scores, settings["h2_metric"])
    h2 = []
    for window in (w for w in windows if w <= settings["h2_max_window_s"]):
        table = stats.wide(h2_values[h2_values[stats.WINDOW] == window], settings["h2_metric"], stats.DECODER)
        mean, lower, upper = stats.paired_bootstrap((table[first] - table[second]).to_numpy(),
                                                    settings["bootstrap_resamples"], settings["bootstrap_level"], rng)
        h2.append({stats.WINDOW: window, "difference": f"{first} - {second}", "metric": settings["h2_metric"],
                   "mean_diff": mean, "ci_lower": lower, "ci_upper": upper, "level": settings["bootstrap_level"],
                   "margin": settings["equivalence_margin"]}
                  | stats.margin_verdict(mean, lower, upper, settings["equivalence_margin"]))

    h4 = stats.best_windows(stats.subject_means(scores, settings["h4_metric"]), settings["h4_metric"])
    return {"friedman": pd.DataFrame(friedman), "wilcoxon": pd.concat(wilcoxon, ignore_index=True), "page": page,
            "h2": pd.DataFrame(h2), "h4": h4.assign(metric=settings["h4_metric"])}


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    settings = config["statistics"]
    tables = analyse(load_scores(config), settings, np.random.default_rng(seed))
    out_dir = resolve_path(settings["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.assign(**provenance).to_csv(out_dir / f"{name}.csv", index=False)
        print(f"\n{name}:\n{table.round(4).to_string(index=False)}")
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()

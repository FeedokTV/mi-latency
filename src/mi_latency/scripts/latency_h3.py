"""Hypothesis H3 (deep vs classical latency ratios, tail latency vs the step) from the main-run latency rows of
every launch. Nothing is timed here.

    uv run python -m mi_latency.scripts.latency_h3 --config configs/latency_2a.yaml --seed 0
"""

from collections.abc import Mapping
from typing import Any

import pandas as pd

from mi_latency import h3
from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.scripts.run_latency import (CELL_KEYS, check_main_seed, main_outputs, p99_spread, refuse_existing,
                                            write_table)


def load_launches(main: Mapping[str, Any], seed: int) -> pd.DataFrame:
    """Summary rows of every launch, checked to cover the same cells once each."""
    rows = pd.concat([pd.read_csv(main_outputs(main, seed, launch)["output"])
                      for launch in range(1, main["launches"] + 1)], ignore_index=True)
    h3.check_complete(rows, list(CELL_KEYS))
    return rows


def launch_spread(rows: pd.DataFrame, statistics: list[str]) -> pd.DataFrame:
    """Per cell: (max - min) / min over the launches of each statistic, with the per-launch values."""
    keys = list(CELL_KEYS)
    wide = rows.pivot(index=keys, columns=h3.LAUNCH, values=statistics)
    wide.columns = [f"{statistic}_launch{launch}" for statistic, launch in wide.columns]
    for statistic in statistics:
        wide[f"{statistic}_spread"] = rows.groupby(keys)[statistic].agg(p99_spread)
    return wide.reset_index()


def evaluate(rows: pd.DataFrame, settings: Mapping[str, Any], primary_path: str,
             primary_threads: str) -> dict[str, pd.DataFrame]:
    """Every H3 table of `h3.outputs`, by output key; H3 itself uses the primary path only."""
    decide = rows[rows[h3.PATH] == primary_path]
    ratios = h3.h3a_ratios(decide, settings["deep_decoders"], settings["reference_decoder"],
                           settings["ratio_statistic"])
    h3a = h3.h3a_summary(ratios, settings["min_ratio"])
    h3b = h3.h3b_summary(decide, settings["tail_statistic"], settings["step_ms"], settings["dominance_factor"])
    verdict = h3.verdict(h3a, h3b)
    verdict.insert(1, "role", verdict[h3.THREADS].map(lambda t: "primary" if t == primary_threads else "secondary"))
    return {"h3a": h3a, "h3b": h3b, "verdict": verdict,
            "spread": launch_spread(rows, settings["spread_statistics"]),
            "window_summary": h3.window_summary(rows, settings["ratio_statistic"], settings["tail_statistic"])}


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    check_main_seed(config["main"], seed)
    settings = config["h3"]
    outputs = {key: resolve_path(path.format(seed=seed)) for key, path in settings["outputs"].items()}
    refuse_existing(outputs.values())
    rows = load_launches(config["main"], seed)
    timing = config["timing"]
    tables = evaluate(rows, settings, timing["primary_path"], timing["primary_thread_setting"])
    for key, table in tables.items():
        write_table(table, outputs[key], provenance)
    print(tables["verdict"].to_string(index=False))


if __name__ == "__main__":
    main()

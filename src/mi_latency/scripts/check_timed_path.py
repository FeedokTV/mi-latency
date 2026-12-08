"""Timed-path check of the classical decoders: times the saved sklearn pipelines' `predict` (batch of one) with
`timeit` instead of the benchmark harness, and each pipeline step alone, and compares the total with the main run.

    uv run python -m mi_latency.scripts.check_timed_path --config configs/latency_2a.yaml --seed 0
"""

import itertools
import timeit
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.data import DatasetConfig, get_dataset, load_runs
from mi_latency.latency import thread_setting, thread_state
from mi_latency.scripts.latency_h3 import load_launches
from mi_latency.scripts.run_latency import (check_ac_power, check_loaded_labels, check_main_seed, load_subject_models,
                                            main_outputs, reference_labels, refuse_existing, source_configs,
                                            write_table)
from mi_latency.scripts.run_offline import session_windows
from mi_latency.sysinfo import collect_sysinfo, processor_performance, runtime_state

MS_PER_S = 1000
TOTAL, OTHER = "total", "other"


def cycling(items: Sequence[Any], call: Callable[[Any], Any]) -> Callable[[], Any]:
    items = itertools.cycle(items)
    return lambda: call(next(items))


def timeit_ms(call: Callable[[], Any], n_warmup: int, n_timed: int) -> np.ndarray:
    """Durations (ms) of `n_timed` single calls after `n_warmup` discarded ones, measured by `timeit`."""
    if n_warmup < 0 or n_timed < 1:
        raise ValueError(f"need n_warmup >= 0 and n_timed >= 1, got {n_warmup} and {n_timed}")
    return np.asarray(timeit.repeat(call, number=1, repeat=n_warmup + n_timed)[n_warmup:]) * MS_PER_S


def step_calls(pipeline: Pipeline, windows: np.ndarray) -> list[tuple[str, Callable[[], Any]]]:
    """(part, call) for the whole pipeline's `predict` and for each step alone on its own batch-of-one input."""
    batches = [windows[i:i + 1] for i in range(len(windows))]
    calls = [(TOTAL, cycling(batches, pipeline.predict))]
    for name, step in pipeline.steps[:-1]:
        calls.append((name, cycling(batches, step.transform)))
        batches = [step.transform(batch) for batch in batches]
    name, last = pipeline.steps[-1]
    return calls + [(name, cycling(batches, last.predict))]


def time_parts(pipeline: Pipeline, windows: np.ndarray, n_warmup: int, n_timed: int) -> list[dict[str, Any]]:
    """p50 and mean (ms) of the whole pipeline and of each step, plus `other` = p50(total) - sum of the step p50s
    (pipeline overhead; a difference of medians, not a median)."""
    rows = []
    for part, call in step_calls(pipeline, windows):
        times = timeit_ms(call, n_warmup, n_timed)
        rows.append({"part": part, "n_timed": n_timed, "p50_ms": float(np.median(times)),
                     "mean_ms": float(times.mean())})
    steps = sum(row["p50_ms"] for row in rows[1:])
    return rows + [{"part": OTHER, "n_timed": n_timed, "p50_ms": rows[0]["p50_ms"] - steps, "mean_ms": np.nan}]


def compare(check: pd.DataFrame, main_rows: pd.DataFrame, check_decoders: Iterable[str], thread: str, path: str,
            tolerance: float) -> pd.DataFrame:
    """Add to the `total` rows the main run's p50 per launch, the ratio check / main and whether every launch is
    within `tolerance` (only for `check_decoders`, None for the others)."""
    keys = ["subject", "decoder", "window_s"]
    main = main_rows[(main_rows["thread_setting"] == thread) & (main_rows["path"] == path)]
    main = main.pivot(index=keys, columns="launch", values="p50_ms")
    main.columns = [f"main_p50_ms_launch{launch}" for launch in main.columns]
    out = check.merge(main.reset_index(), on=keys, how="left", validate="many_to_one")
    launches = list(main.columns)
    total = out["part"] == TOTAL
    if out.loc[total, launches].isna().any().any():
        raise ValueError("a checked cell has no main-run row")
    within = pd.Series(True, index=out.index)
    for column in launches:
        ratio = column.replace("main_p50_ms", "ratio")
        out[ratio] = np.where(total, out["p50_ms"] / out[column], np.nan)
        within &= (out[ratio] - 1).abs() <= tolerance
    out.loc[~total, launches] = np.nan
    checked = total & out["decoder"].isin(list(check_decoders))
    out["within_tolerance"] = pd.Series(None, index=out.index, dtype="object")
    out.loc[checked, "within_tolerance"] = within[checked].astype(object)
    return out


def run_check(config: Mapping[str, Any], seed: int, provenance: Mapping[str, Any]) -> pd.DataFrame:
    settings, timing = config["timed_path_check"], config["timing"]
    check_main_seed(config["main"], seed)
    output = resolve_path(settings["output"].format(seed=seed))
    refuse_existing([output])
    check_ac_power(timing)
    main_rows = load_launches(config["main"], seed)
    data_config, _, _ = source_configs(config)
    cfg = DatasetConfig.from_dict(data_config["dataset"])
    lengths_s = data_config["windows"]["lengths_s"]
    setting = timing["thread_settings"][settings["thread_setting"]]
    manifest = pd.read_csv(main_outputs(config["main"], seed)["manifest"])
    reference = reference_labels(config, seed)
    dataset = get_dataset(cfg.name, **cfg.dataset_options)
    machine = {key: value for key, value in collect_sysinfo().items() if key not in provenance}
    rows = []
    for subject in cfg.subjects:
        sessions = load_runs(dataset, subject, cfg)
        inputs = {length_s: test.X for length_s, _, test in session_windows(sessions, dataset.event_id, data_config)}
        models, hashes = load_subject_models(manifest, subject, settings["decoders"], lengths_s)
        check_loaded_labels(models, inputs, reference[reference["subject"] == subject])
        for (name, length_s), model in models.items():
            with thread_setting(setting["n_threads"], setting["pinned_cpu"]):
                state = thread_state() | runtime_state()
                with processor_performance(setting["pinned_cpu"]) as performance:
                    parts = time_parts(model, inputs[length_s], settings["warmup_calls"], settings["timed_calls"])
            key = {"subject": subject, "decoder": name, "window_s": length_s, "thread_setting":
                   settings["thread_setting"], "n_warmup": settings["warmup_calls"], "model_sha256": hashes[name, length_s]}
            rows += [key | part | state | performance for part in parts]
        print(f"subject {subject} checked", flush=True)
    table = compare(pd.DataFrame(rows), main_rows, settings["check_decoders"], settings["thread_setting"],
                    timing["primary_path"], settings["tolerance"])
    write_table(table.assign(**machine), output, provenance)
    return table


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    table = run_check(config, seed, provenance)
    checked = table["within_tolerance"].dropna()
    print(f"{int(checked.sum())} / {len(checked)} checked cells within tolerance")


if __name__ == "__main__":
    main()

"""Call-pacing check: does the gap between the replay's in-loop inference and the latency benchmark come from how
the calls are paced? Times `decide()` back to back, after a sleep of one step, and after a busy wait of one step.

    uv run python -m mi_latency.scripts.check_call_pacing --config configs/replay_2a.yaml --seed 0
"""

import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.data import DatasetConfig, get_dataset, load_runs
from mi_latency.latency import sleep_pause, spin_pause, summarize, thread_setting, thread_state, time_calls
from mi_latency.scripts.run_latency import (DECIDE, check_ac_power, check_loaded_labels, decision_function,
                                            load_subject_models, main_outputs, reference_labels, refuse_existing,
                                            source_configs, timed_window_indices)
from mi_latency.scripts.run_offline import session_windows
from mi_latency.scripts.run_replay import check_seed, latency_benchmark_config
from mi_latency.sysinfo import collect_sysinfo, processor_performance, runtime_state

BACK_TO_BACK, SLEEP, SPIN = "back_to_back", "sleep", "spin"
CONDITIONS = (BACK_TO_BACK, SLEEP, SPIN)
MS_PER_S = 1000.0


def pause_for(condition: str, gap_s: float) -> Callable[[], None] | None:
    """The pause before every call under `condition` (outside the timed span): none, a sleep or a busy wait."""
    if condition == BACK_TO_BACK:
        return None
    if condition == SLEEP:
        return sleep_pause(gap_s)
    if condition == SPIN:
        return spin_pause(gap_s)
    raise ValueError(f"unknown condition {condition!r}; known: {list(CONDITIONS)}")


def check_conditions(conditions: list[str]) -> None:
    if unknown := set(conditions) - set(CONDITIONS):
        raise ValueError(f"unknown conditions {sorted(unknown)}; known: {list(CONDITIONS)}")
    if len(set(conditions)) != len(conditions):
        raise ValueError("a condition is listed twice")


def time_conditions(models: Mapping[tuple[str, float], Any], inputs: Mapping[float, np.ndarray],
                    settings: Mapping[str, Any], consumer: Mapping[str, Any], percentiles: list[float],
                    rng: np.random.Generator) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    """Time every (decoder, window) block under every condition, blocks and conditions in an order drawn from `rng`
    so that a drift of the machine state is spread over conditions. Returns (summary rows, raw timing frames)."""
    conditions = list(settings["conditions"])
    check_conditions(conditions)
    gap_s = settings["gap_ms"] / MS_PER_S
    blocks = list(models)
    rows, raw = [], []
    for block_index, block in enumerate(rng.permutation(len(blocks))):
        name, length_s = blocks[block]
        decide = decision_function(models[name, length_s], DECIDE)
        for condition in (conditions[i] for i in rng.permutation(len(conditions))):
            order = rng.permutation(len(inputs[length_s]))
            with thread_setting(consumer["n_threads"], consumer["pinned_cpu"]):
                state = thread_state() | runtime_state()
                with processor_performance(consumer["pinned_cpu"]) as performance:
                    started = time.perf_counter()
                    times = time_calls(decide, inputs[length_s], order, settings["warmup_calls"],
                                       settings["timed_calls"], pause=pause_for(condition, gap_s))
                    wall_s = time.perf_counter() - started
            key = {"decoder": name, "window_s": length_s, "condition": condition, "gap_ms": settings["gap_ms"]}
            rows.append(key | {"block": block_index, "n_windows": len(order), "n_warmup": settings["warmup_calls"],
                               "wall_time_s": wall_s} | summarize(times, percentiles) | state | performance)
            raw.append(pd.DataFrame(key | {"call": np.arange(times.size), "window": timed_window_indices(
                order, settings["warmup_calls"], settings["timed_calls"]), "time_ns": times}))
    return rows, raw


def outputs(settings: Mapping[str, Any], seed: int) -> dict[str, Any]:
    return {key: resolve_path(settings[key].format(seed=seed)) for key in ("output", "raw_output")}


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    check_seed(config, seed)
    settings, realtime = config["call_pacing"], config["realtime"]
    check_conditions(list(settings["conditions"]))
    paths = outputs(settings, seed)
    refuse_existing(paths.values())
    check_ac_power(realtime)
    latency_cfg = latency_benchmark_config(config)
    data_config, decoders, _ = source_configs(latency_cfg)
    cfg = DatasetConfig.from_dict(data_config["dataset"])
    if outside := set(settings["subjects"]) - set(cfg.subjects):
        raise ValueError(f"subjects not in the dataset config: {sorted(outside)}")
    if outside := set(settings["windows_s"]) - set(data_config["windows"]["lengths_s"]):
        raise ValueError(f"windows not in the grid: {sorted(outside)}")
    manifest = pd.read_csv(main_outputs(latency_cfg["main"], seed)["manifest"])
    reference = reference_labels(latency_cfg, seed)
    torch.use_deterministic_algorithms(True)  # as in the latency benchmark

    dataset = get_dataset(cfg.name, **cfg.dataset_options)
    machine = {key: value for key, value in collect_sysinfo().items() if key not in provenance}
    rng = np.random.default_rng(seed)
    rows, raw = [], []
    for subject in settings["subjects"]:
        sessions = load_runs(dataset, subject, cfg)
        inputs = {length_s: test.X for length_s, _, test in session_windows(sessions, dataset.event_id, data_config)
                  if length_s in settings["windows_s"]}
        models, hashes = load_subject_models(manifest, subject, decoders, settings["windows_s"])
        check_loaded_labels(models, inputs, reference[reference["subject"] == subject])
        subject_rows, subject_raw = time_conditions(models, inputs, settings, realtime["consumer"],
                                                    config["budget"]["percentiles"], rng)
        rows += [{"subject": subject} | row | {"model_sha256": hashes[row["decoder"], row["window_s"]]} | machine
                 | provenance for row in subject_rows]
        raw += [frame.assign(subject=subject) for frame in subject_raw]
        print(f"subject {subject} timed: {len(subject_rows)} cells", flush=True)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(paths["output"], index=False)
    pd.concat(raw, ignore_index=True).to_csv(paths["raw_output"], index=False, compression="gzip")
    print(f"wrote {paths['output']} and {paths['raw_output']}")
    print(table[["subject", "decoder", "window_s", "condition", "p50_ms", "p99_ms", "cpu_perf_pinned_pct"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()

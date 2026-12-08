"""Latency benchmark: CPU time of one decision (batch 1) per decoder x window. `--pilot` times the session-T pilot
in separate processes and decides the call counts; `--fit` refits and saves the models after checking their labels;
`--launch N` times the saved models on the test-session windows.

    uv run python -m mi_latency.scripts.run_latency --config configs/latency_2a.yaml --seed 0 --pilot
    uv run python -m mi_latency.scripts.run_latency --config configs/latency_2a.yaml --seed 0 --fit
    uv run python -m mi_latency.scripts.run_latency --config configs/latency_2a.yaml --seed 0 --launch 1
"""

import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from mi_latency.cli import load_run_args
from mi_latency.config import load_config, resolve_path
from mi_latency.data import (DatasetConfig, Trials, WindowConfig, extract_windows, get_dataset, load_runs,
                             require_train_sessions)
from mi_latency.decoders import make_decide, make_decoder
from mi_latency.decoders.deep import validation_mask
from mi_latency.latency import summarize, thread_setting, thread_state, time_calls
from mi_latency.model_files import load_one_model, save_model
from mi_latency.preprocessing import preprocess_raw
from mi_latency.scripts.pilot_deep import check_windows_in_grid
from mi_latency.scripts.run_offline import session_windows, subject_results, training_summary
from mi_latency.sysinfo import collect_sysinfo, on_ac_power, processor_performance, runtime_state

DECIDE, WRAPPER = "decide", "wrapper"
CELL_KEYS = ("subject", "decoder", "window_s", "thread_setting", "path")
MODEL_KEYS = ("subject", "decoder", "window_s")
LABEL_KEYS = (*MODEL_KEYS, "trial")
NS_PER_MS = 1e6
MS_PER_HOUR = 3.6e6


# --- models and paths --------------------------------------------------------------------------------------------

def source_configs(config: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]], set[str]]:
    """(data config, decoder name -> settings, deep decoder names) from the source configs of the refitted models.
    Dataset, preprocessing and windows are those of the deep config (identical in both)."""
    models = config["models"]
    classical = load_config(resolve_path(models["classical_config"]))
    deep = load_config(resolve_path(models["deep_config"]))
    if clash := set(classical["decoders"]) & set(deep["decoders"]):
        raise ValueError(f"decoders in both source configs: {sorted(clash)}")
    available = classical["decoders"] | deep["decoders"]
    if missing := set(models["decoders"]) - set(available):
        raise ValueError(f"decoders not in the source configs: {sorted(missing)}")
    return deep, {name: available[name] for name in models["decoders"]}, set(deep["decoders"])


def applicable_paths(name: str, deep_names: set[str], paths: Iterable[str]) -> list[str]:
    """The timed paths for decoder `name`: `decide` for every decoder, the skorch `wrapper` for deep ones."""
    known = {DECIDE, WRAPPER}
    if unknown := set(paths) - known:
        raise ValueError(f"unknown timing paths: {sorted(unknown)}; known: {sorted(known)}")
    return [path for path in paths if path == DECIDE or name in deep_names]


def decision_function(model: Any, path: str) -> Callable[[np.ndarray], Any]:
    """One window -> one label along `path`: `decide` or the skorch `predict` on a batch of one."""
    if path == DECIDE:
        return make_decide(model)
    if path == WRAPPER:
        return lambda window: model.predict(window[None])[0]
    raise ValueError(f"unknown timing path {path!r}")


def fit_pilot_model(name: str, params: Mapping[str, Any], X: np.ndarray, y: np.ndarray, run: np.ndarray,
                    timed: np.ndarray, deep_names: set[str], seed: int) -> Any:
    """Classical: fitted on the trials outside the timed run. Deep: fitted on all trials with the timed run as the
    validation run (never trained on); the caller checks that the two coincide."""
    model = make_decoder(name, params, seed)
    if name in deep_names:
        return model.fit(X, y, run)
    return model.fit(X[~timed], y[~timed])


# --- timing ------------------------------------------------------------------------------------------------------

def check_ac_power(timing: Mapping[str, Any]) -> None:
    """Refuse to time when the laptop is not known to be on mains power."""
    if timing["require_ac_power"] and on_ac_power() is not True:
        raise RuntimeError("not on mains power (or the power state is unknown); timing requires AC power")


def warmup_check(times_ns: np.ndarray, n_first: int) -> dict[str, float]:
    """Warm-up check: medians of the first `n_first` timed calls and of the rest, |first - rest| / rest and the
    signed (first - rest) / rest."""
    times_ns = np.asarray(times_ns)
    if not 0 < n_first < times_ns.size:
        raise ValueError(f"need 0 < n_first < {times_ns.size} timed calls, got {n_first}")
    first, rest = np.median(times_ns[:n_first]) / NS_PER_MS, np.median(times_ns[n_first:]) / NS_PER_MS
    if rest <= 0:
        raise ValueError("median of the later calls is not positive")
    return {"warmup_median_first_ms": float(first), "warmup_median_rest_ms": float(rest),
            "warmup_rel_diff": float(abs(first - rest) / rest), "warmup_signed_diff": float((first - rest) / rest)}


def time_cell(decide: Callable[[np.ndarray], Any], windows: np.ndarray, order: np.ndarray,
              setting: Mapping[str, Any], timing: Mapping[str, Any], n_first: int) -> tuple[dict[str, Any], np.ndarray]:
    """Time one cell under a thread setting: (summary row, timed durations in ns)."""
    with thread_setting(setting["n_threads"], setting["pinned_cpu"]):
        state = thread_state() | runtime_state()
        with processor_performance(setting["pinned_cpu"]) as performance:  # averaged over warm-up and timed calls
            times = time_calls(decide, windows, order, timing["warmup_calls"], timing["timed_calls"])
    row = ({"n_warmup": timing["warmup_calls"]} | summarize(times, timing["percentiles"])
           | warmup_check(times, n_first) | state | performance)
    return row, times


def timed_window_indices(order: np.ndarray, n_warmup: int, n_timed: int) -> np.ndarray:
    """Index of the window used by each timed call (calls cycle through `order`, warm-up calls first)."""
    return np.asarray(order)[(n_warmup + np.arange(n_timed)) % len(order)]


def time_blocks(models: Mapping[tuple[str, float], Any], inputs: Mapping[float, np.ndarray], deep_names: set[str],
                timing: Mapping[str, Any], n_first: int,
                rng: np.random.Generator) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    """Time every cell of one subject: (decoder, window) blocks in an order drawn from `rng`, inside a block every
    thread setting and path over the windows in shuffled order. Returns (summary rows, raw timing frames)."""
    blocks = list(models)
    rows, raw = [], []
    for block_index, block in enumerate(rng.permutation(len(blocks))):
        name, length_s = blocks[block]
        for setting_name, setting in timing["thread_settings"].items():
            for path in applicable_paths(name, deep_names, timing["paths"]):
                order = rng.permutation(len(inputs[length_s]))
                row, times = time_cell(decision_function(models[name, length_s], path), inputs[length_s], order,
                                       setting, timing, n_first)
                key = {"decoder": name, "window_s": length_s, "thread_setting": setting_name, "path": path}
                rows.append(key | {"block": block_index, "n_windows": len(order)} | row)
                raw.append(pd.DataFrame(key | {"call": np.arange(times.size), "window": timed_window_indices(
                    order, timing["warmup_calls"], timing["timed_calls"]), "time_ns": times}))
    return rows, raw


# --- pilot worker ------------------------------------------------------------------------------------------------

def pilot_outputs(pilot: Mapping[str, Any], timing: Mapping[str, Any], repeat: int | None = None) -> dict[str, Path]:
    fields = {"warmup": timing["warmup_calls"], "timed": timing["timed_calls"]}
    keys = ("output", "raw_output") if repeat is not None else ("report_output", "decision_output")
    return {key: resolve_path(pilot[key].format(**fields, repeat=repeat)) for key in keys}


def refuse_existing(paths: Iterable[Path]) -> None:
    """Results are never overwritten."""
    if existing := [str(path) for path in paths if path.exists()]:
        raise FileExistsError(f"refusing to overwrite: {existing}")


def subject_pilot(runs: list, event_id: Mapping[str, int], data_config: Mapping[str, Any],
                  decoders: Mapping[str, Mapping[str, Any]], deep_names: set[str], config: Mapping[str, Any],
                  rng: np.random.Generator, seed: int) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    pilot, timing = config["pilot"], config["timing"]
    models, inputs = fit_pilot_models(runs, event_id, data_config, decoders, deep_names, pilot["decoders"],
                                      pilot["windows_s"], pilot["timed_runs"], seed)
    return time_blocks(models, inputs, deep_names, timing, pilot["warmup_check_calls"], rng)


def fit_pilot_models(runs: list, event_id: Mapping[str, int], data_config: Mapping[str, Any],
                     decoders: Mapping[str, Mapping[str, Any]], deep_names: set[str], names: Iterable[str],
                     windows_s: Iterable[float], held_out_runs: int, seed: int
                     ) -> tuple[dict[tuple[str, float], Any], dict[float, np.ndarray]]:
    """Every pilot model of one subject's training-session runs, fitted before anything is timed or replayed; the
    last `held_out_runs` runs are held out (classical: not trained on; deep: the validation run). Returns (models,
    held-out windows per window length)."""
    dataset = DatasetConfig.from_dict(data_config["dataset"])
    windows = WindowConfig.from_dict(data_config["windows"])
    pre = data_config["preprocessing"]
    filtered = [preprocess_raw(raw, *pre["band_hz"], pre["filter_order"]) for raw in runs]

    models, inputs = {}, {}
    for length_s in windows_s:
        trials = extract_windows(filtered, event_id, windows.start_s(dataset.cue_s), length_s,
                                 (dataset.cue_s, dataset.imagery_end_s), data_config["artifacts"]["annotation"])
        held_out = validation_mask(trials.run, held_out_runs)
        inputs[length_s] = trials.X[held_out]
        for name in names:
            if name in deep_names and decoders[name]["validation_runs"] != held_out_runs:
                raise ValueError(f"{name}: the held-out run must be its validation run")
            models[name, length_s] = fit_pilot_model(name, decoders[name], trials.X, trials.y, trials.run, held_out,
                                                     deep_names, seed)
    return models, inputs


def run_pilot_repeat(config: Mapping[str, Any], seed: int, repeat: int, provenance: Mapping[str, Any]) -> None:
    pilot, timing = config["pilot"], config["timing"]
    data_config, decoders, deep_names = source_configs(config)
    cfg = DatasetConfig.from_dict(data_config["dataset"])
    require_train_sessions(pilot["sessions"], cfg)
    check_windows_in_grid(pilot["windows_s"], data_config)
    if outside := set(pilot["subjects"]) - set(cfg.subjects):
        raise ValueError(f"pilot subjects not in the dataset config: {sorted(outside)}")
    if not set(pilot["decoders"]) <= set(decoders):
        raise ValueError(f"pilot decoders not in models.decoders: {pilot['decoders']}")
    outputs = pilot_outputs(pilot, timing, repeat)
    refuse_existing(outputs.values())
    check_ac_power(timing)

    dataset = get_dataset(cfg.name, **cfg.dataset_options)
    machine = {key: value for key, value in collect_sysinfo().items() if key not in provenance}
    rng = np.random.default_rng(seed)
    rows, raw = [], []
    for subject in pilot["subjects"]:
        sessions = load_runs(dataset, subject, cfg)
        runs = [run for name in pilot["sessions"] for run in sessions[name]]
        subject_rows, subject_raw = subject_pilot(runs, dataset.event_id, data_config, decoders, deep_names,
                                                  config, rng, seed)
        rows += [{"subject": subject, "repeat": repeat} | row | machine | provenance for row in subject_rows]
        raw += [frame.assign(subject=subject, repeat=repeat) for frame in subject_raw]

    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(outputs["output"], index=False)
    pd.concat(raw, ignore_index=True).to_csv(outputs["raw_output"], index=False, compression="gzip")
    print(f"wrote {outputs['output']} and {outputs['raw_output']}")


# --- pilot report ------------------------------------------------------------------------------------------------

def main_run_cells(data_config: Mapping[str, Any], decoders: Iterable[str], deep_names: set[str],
                   timing: Mapping[str, Any]) -> int:
    pairs = sum(len(applicable_paths(name, deep_names, timing["paths"])) for name in decoders)
    return (len(data_config["dataset"]["subjects"]) * len(data_config["windows"]["lengths_s"])
            * len(timing["thread_settings"]) * pairs)


def estimated_hours(n_cells: int, calls_per_cell: int, ms_per_call: float) -> float:
    return n_cells * calls_per_cell * ms_per_call / MS_PER_HOUR


def p99_spread(values: Iterable[float]) -> float:
    """(max - min) / min over the repeats: the spread of the strictest pair."""
    values = np.asarray(list(values), dtype=float)
    if values.size < 2:
        raise ValueError(f"need at least 2 repeats, got {values.size}")
    if values.min() <= 0:
        raise ValueError("p99 must be positive")
    return float((values.max() - values.min()) / values.min())


def pilot_report(rows: pd.DataFrame, pilot: Mapping[str, Any], timing: Mapping[str, Any],
                 n_main_cells: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Per-cell checks over the repeats, and the decision on the call counts.

    Warm-up within `warmup_tolerance`: if `warmup_check_gates`, a failure doubles the warm-up calls (checked first,
    as the timed calls depend on it), else it is only reported. p99 spread within `p99_repeat_tolerance`: otherwise
    the timed calls are doubled, unless the main run would then exceed `max_main_run_hours` (an upper bound from the
    pilot's slowest mean call, refitting not included)."""
    p_top = f"p{max(timing['percentiles']):g}_ms"
    if rows["repeat"].nunique() != pilot["repeats"]:
        raise ValueError(f"expected {pilot['repeats']} repeats, got {sorted(rows['repeat'].unique())}")
    report = rows.groupby(list(CELL_KEYS), sort=True).agg(
        n_repeats=("repeat", "nunique"), warmup_rel_diff_max=("warmup_rel_diff", "max"),
        warmup_signed_min=("warmup_signed_diff", "min"), warmup_signed_max=("warmup_signed_diff", "max"),
        p_top_min_ms=(p_top, "min"), p_top_max_ms=(p_top, "max"), mean_ms_max=("mean_ms", "max"),
    ).reset_index()
    if (report["n_repeats"] != pilot["repeats"]).any():
        raise ValueError("a cell is missing from some repeat")
    report["p_top_spread"] = [p99_spread(rows.loc[(rows[list(CELL_KEYS)] == cell).all(axis=1), p_top])
                              for cell in report[list(CELL_KEYS)].itertuples(index=False)]
    report["warmup_ok"] = report["warmup_rel_diff_max"] <= pilot["warmup_tolerance"]
    report["p_top_ok"] = report["p_top_spread"] <= pilot["p99_repeat_tolerance"]

    warmup, timed = timing["warmup_calls"], timing["timed_calls"]
    slowest = float(rows["mean_ms"].max())
    hours = estimated_hours(n_main_cells, warmup + timed, slowest)
    hours_doubled = estimated_hours(n_main_cells, warmup + 2 * timed, slowest)
    if pilot["warmup_check_gates"] and not report["warmup_ok"].all():
        action, new_warmup, new_timed = "double warmup_calls and repeat the pilot", 2 * warmup, timed
    elif not report["p_top_ok"].all():
        if hours_doubled <= pilot["max_main_run_hours"]:
            action, new_warmup, new_timed = "double timed_calls and repeat the pilot", warmup, 2 * timed
        else:
            action, new_warmup, new_timed = "keep the counts: doubling would exceed max_main_run_hours", warmup, timed
    else:
        action, new_warmup, new_timed = "keep the counts and freeze them", warmup, timed
    decision = {"warmup_calls": warmup, "timed_calls": timed, "warmup_ok": bool(report["warmup_ok"].all()),
                "warmup_check_gates": bool(pilot["warmup_check_gates"]),
                "p_top_ok": bool(report["p_top_ok"].all()), "percentile": p_top, "slowest_mean_ms": slowest,
                "main_cells": n_main_cells, "main_hours_est": hours, "main_hours_est_doubled_timed": hours_doubled,
                "action": action, "next_warmup_calls": new_warmup, "next_timed_calls": new_timed}
    return report, decision


# --- main run, stage 1: refit, label checks, model files ---------------------------------------------------------

def check_main_seed(main: Mapping[str, Any], seed: int) -> None:
    if seed not in main["seeds"]:
        raise ValueError(f"seed {seed} is not in the main run's seeds {main['seeds']}")


def main_outputs(main: Mapping[str, Any], seed: int, launch: int | None = None) -> dict[str, Path]:
    """Stage-1 outputs (manifest, label check), or one timing launch's outputs."""
    keys = ("manifest", "refit_check") if launch is None else ("output", "raw_output")
    return {key: resolve_path(main[key].format(seed=seed, launch=launch)) for key in keys}


def model_file(config: Mapping[str, Any], subject: int, name: str, length_s: float, seed: int) -> str:
    """Path of one model file, relative to the repository unless configured absolute."""
    name = config["main"]["model_file"].format(subject=subject, decoder=name, window_s=length_s, seed=seed)
    return (Path(config["models"]["output_dir"]) / name).as_posix()


def reference_labels(config: Mapping[str, Any], seed: int) -> pd.DataFrame:
    """The reported offline test-session predictions (classical and deep) of `models.decoders`, for `seed`."""
    refs = config["models"]["reference_predictions"]
    reference = pd.concat([pd.read_csv(resolve_path(refs[kind].format(seed=seed))) for kind in ("classical", "deep")],
                          ignore_index=True)
    if (reference["seed"] != seed).any():
        raise ValueError(f"reference predictions contain rows of another seed than {seed}")
    reference = reference[reference["decoder"].isin(config["models"]["decoders"])]
    return reference[[*LABEL_KEYS, "y_true", "y_pred"]].reset_index(drop=True)


def label_check(refit: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Per subject x decoder x window: are the refit trials the reported ones, with the same true and predicted
    labels, and does `decide()` (column `y_decide`) give the refit `predict()` label on every trial?"""
    merged = refit.merge(reference, on=list(LABEL_KEYS), how="outer", suffixes=("", "_reported"), indicator=True,
                         validate="one_to_one")
    both = merged["_merge"] == "both"
    merged["equal"] = both & (merged["y_true"] == merged["y_true_reported"]) & (merged["y_pred"] == merged["y_pred_reported"])
    merged["decide_equal"] = both & (merged["y_decide"] == merged["y_pred"])
    merged["in_refit"], merged["in_reported"] = merged["_merge"] != "right_only", merged["_merge"] != "left_only"
    check = merged.groupby(list(MODEL_KEYS), sort=True).agg(
        n_refit=("in_refit", "sum"), n_reported=("in_reported", "sum"), n_equal=("equal", "sum"),
        n_decide_equal=("decide_equal", "sum")).reset_index()
    check["all_equal"] = ((check["n_refit"] == check["n_reported"]) & (check["n_equal"] == check["n_reported"])
                          & (check["n_decide_equal"] == check["n_reported"]))
    return check


def fit_subject(sessions: Mapping[str, list], event_id: Mapping[str, int], data_config: Mapping[str, Any],
                decoders: Mapping[str, Mapping[str, Any]], seed: int) -> tuple[dict[tuple[str, float], Any], pd.DataFrame]:
    """Refit every decoder x window of one subject through `run_offline.subject_results`: (fitted models, per-trial
    test labels from `predict` and, in `y_decide`, from `decide`)."""
    fitted, decided = {}, {}

    def keep(name: str, length_s: float, model: Any, test: Trials) -> None:
        decide = make_decide(model)
        fitted[name, length_s] = model
        decided[name, length_s] = [decide(window) for window in test.X]

    config = dict(data_config) | {"decoders": decoders}
    _, predictions = subject_results(sessions, event_id, config, lambda name: make_decoder(name, decoders[name], seed),
                                     on_fitted=keep)
    predictions["y_decide"] = None
    for (name, length_s), labels in decided.items():
        cell = (predictions["decoder"] == name) & (predictions["window_s"] == length_s)
        predictions.loc[cell, "y_decide"] = pd.Series(labels, index=predictions.index[cell][
            np.argsort(predictions.loc[cell, "trial"].to_numpy())])  # decide labels in trial order
    return fitted, predictions


def write_table(table: pd.DataFrame, path: Path, provenance: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.assign(**provenance).to_csv(path, index=False)
    print(f"wrote {path}", flush=True)


def run_fit(config: Mapping[str, Any], seed: int, provenance: Mapping[str, Any]) -> None:
    """Stage 1: refit every model, check its labels, and save the models only if every check holds."""
    main = config["main"]
    check_main_seed(main, seed)
    data_config, decoders, _ = source_configs(config)
    cfg = DatasetConfig.from_dict(data_config["dataset"])
    outputs = main_outputs(main, seed)
    files = {(subject, name, length_s): model_file(config, subject, name, length_s, seed)
             for subject in cfg.subjects for length_s in data_config["windows"]["lengths_s"] for name in decoders}
    refuse_existing([*outputs.values(), *map(resolve_path, files.values())])
    reference = reference_labels(config, seed)

    dataset = get_dataset(cfg.name, **cfg.dataset_options)
    models, checks = {}, []
    for subject in cfg.subjects:
        fitted, predictions = fit_subject(load_runs(dataset, subject, cfg), dataset.event_id,
                                          data_config, decoders, seed)
        checks.append(label_check(predictions.assign(subject=subject), reference[reference["subject"] == subject]))
        print(f"subject {subject}: {int(checks[-1]['all_equal'].sum())} / {len(checks[-1])} models give the "
              "reported labels", flush=True)
        if not checks[-1]["all_equal"].all():
            write_table(pd.concat(checks, ignore_index=True), outputs["refit_check"], provenance)
            raise RuntimeError(f"subject {subject}: refit labels differ from the reported ones; nothing saved, "
                               f"nothing timed; see {outputs['refit_check']}")
        models |= {(subject, name, length_s): model for (name, length_s), model in fitted.items()}

    manifest = [dict(zip(MODEL_KEYS, key)) | {"model_file": files[key],
                                              "sha256": save_model(model, resolve_path(files[key]))}
                | training_summary(model) for key, model in models.items()]
    write_table(pd.concat(checks, ignore_index=True), outputs["refit_check"], provenance)
    write_table(pd.DataFrame(manifest), outputs["manifest"], provenance)


# --- main run, stage 2: one timing launch ------------------------------------------------------------------------

def load_subject_models(manifest: pd.DataFrame, subject: int, decoders: Iterable[str],
                        lengths_s: Iterable[float]) -> tuple[dict[tuple[str, float], Any], dict[tuple[str, float], str]]:
    """One subject's models, each loaded only if its SHA-256 equals the manifest's: (models, hashes)."""
    models, hashes = {}, {}
    for length_s in lengths_s:
        for name in decoders:
            models[name, length_s], hashes[name, length_s] = load_one_model(manifest, subject, name, length_s)
    return models, hashes


def check_loaded_labels(models: Mapping[tuple[str, float], Any], inputs: Mapping[float, np.ndarray],
                        reported: pd.DataFrame) -> None:
    """Raise unless every loaded model's `decide()` labels equal its reported labels (one subject)."""
    for (name, length_s), model in models.items():
        expected = reported[(reported["decoder"] == name) & (reported["window_s"] == length_s)].sort_values("trial")
        decide = make_decide(model)
        labels = [decide(window) for window in inputs[length_s]]
        if len(labels) != len(expected) or list(expected["y_pred"]) != labels:
            raise RuntimeError(f"loaded {name}, {length_s} s: decide() labels differ from the reported ones")


def run_launch(config: Mapping[str, Any], seed: int, launch: int, provenance: Mapping[str, Any]) -> None:
    main, timing = config["main"], config["timing"]
    check_main_seed(main, seed)
    if not 1 <= launch <= main["launches"]:
        raise ValueError(f"--launch must lie in 1..{main['launches']}, got {launch}")
    data_config, decoders, deep_names = source_configs(config)
    cfg = DatasetConfig.from_dict(data_config["dataset"])
    lengths_s = data_config["windows"]["lengths_s"]
    outputs = main_outputs(main, seed, launch)
    refuse_existing(outputs.values())
    check_ac_power(timing)
    manifest = pd.read_csv(main_outputs(main, seed)["manifest"])
    reference = reference_labels(config, seed)
    torch.use_deterministic_algorithms(True)  # as in the pilot, where the deep fit had set it

    dataset = get_dataset(cfg.name, **cfg.dataset_options)
    machine = {key: value for key, value in collect_sysinfo().items() if key not in provenance}
    rng = np.random.default_rng(seed)
    rows, raw = [], []
    for subject in cfg.subjects:
        sessions = load_runs(dataset, subject, cfg)
        inputs = {length_s: test.X for length_s, _, test in session_windows(sessions, dataset.event_id, data_config)}
        models, hashes = load_subject_models(manifest, subject, decoders, lengths_s)
        check_loaded_labels(models, inputs, reference[reference["subject"] == subject])
        subject_rows, subject_raw = time_blocks(models, inputs, deep_names, timing,
                                                config["pilot"]["warmup_check_calls"], rng)
        rows += [{"subject": subject, "launch": launch} | row | {"model_sha256": hashes[row["decoder"], row["window_s"]]}
                 | machine | provenance for row in subject_rows]
        raw += [frame.assign(subject=subject, launch=launch) for frame in subject_raw]
        print(f"subject {subject} timed: {len(subject_rows)} cells", flush=True)

    if len(rows) != (expected := main_run_cells(data_config, decoders, deep_names, timing)):
        raise RuntimeError(f"timed {len(rows)} cells, expected {expected}")
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(outputs["output"], index=False)
    pd.concat(raw, ignore_index=True).to_csv(outputs["raw_output"], index=False, compression="gzip")
    print(f"wrote {outputs['output']} and {outputs['raw_output']}")


# --- launcher ----------------------------------------------------------------------------------------------------

def run_pilot(config: Mapping[str, Any], seed: int, config_arg: str, provenance: Mapping[str, Any],
              launch: Callable[[list[str]], None] | None = None) -> dict[str, Any]:
    """Run every repeat in its own process, then apply the pilot rules; returns the decision."""
    pilot, timing = config["pilot"], config["timing"]
    data_config, decoders, deep_names = source_configs(config)
    repeats = range(1, pilot["repeats"] + 1)
    reports = pilot_outputs(pilot, timing)
    refuse_existing([*reports.values(), *(p for r in repeats for p in pilot_outputs(pilot, timing, r).values())])
    check_ac_power(timing)
    launch = launch or (lambda argv: subprocess.run(argv, check=True))
    for repeat in repeats:
        launch([sys.executable, "-m", "mi_latency.scripts.run_latency", "--config", config_arg, "--seed", str(seed),
                "--pilot-repeat", str(repeat)])

    rows = pd.concat([pd.read_csv(pilot_outputs(pilot, timing, r)["output"]) for r in repeats], ignore_index=True)
    report, decision = pilot_report(rows, pilot, timing, main_run_cells(data_config, decoders, deep_names, timing))
    reports["report_output"].parent.mkdir(parents=True, exist_ok=True)
    report.assign(**provenance).to_csv(reports["report_output"], index=False)
    pd.DataFrame([decision | dict(provenance)]).to_csv(reports["decision_output"], index=False)
    print(report.to_string(index=False))
    print(pd.Series(decision).to_string())
    print(f"wrote {reports['report_output']} and {reports['decision_output']}")
    return decision


def add_arguments(parser) -> None:
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true", help="run the session-T pilot in separate processes")
    mode.add_argument("--pilot-repeat", type=int, help="internal: one pilot process, repeat number (1-based)")
    mode.add_argument("--fit", action="store_true", help="main run, stage 1: refit, label checks, model files")
    mode.add_argument("--launch", type=int, help="main run, stage 2: timing launch number (1 = main, 2 = repeat)")


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance, args = load_run_args(__doc__, argv, add_arguments)
    if args.pilot_repeat is not None:
        if not 1 <= args.pilot_repeat <= config["pilot"]["repeats"]:
            raise ValueError(f"--pilot-repeat must lie in 1..{config['pilot']['repeats']}, got {args.pilot_repeat}")
        run_pilot_repeat(config, seed, args.pilot_repeat, provenance)
    elif args.pilot:
        run_pilot(config, seed, args.config, provenance)
    elif args.fit:
        run_fit(config, seed, provenance)
    else:
        run_launch(config, seed, args.launch, provenance)


if __name__ == "__main__":
    main()

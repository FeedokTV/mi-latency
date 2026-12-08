"""Pseudo-online replay of the test session: fast mode (no LSL, equivalence check with the offline windows and
pseudo-online accuracy), real-time mode (LSL processes, one night of subjects) and the session-T pilot.

    uv run python -m mi_latency.scripts.run_replay --config configs/replay_2a.yaml --seed 0 --fast
    uv run python -m mi_latency.scripts.run_replay --config configs/replay_2a.yaml --seed 0 --pilot
    uv run python -m mi_latency.scripts.run_replay --config configs/replay_2a.yaml --seed 0 --realtime --night 1
"""

import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
import torch

from mi_latency.cli import load_run_args
from mi_latency.config import load_config, resolve_path
from mi_latency.data import DatasetConfig, Sessions, Trials, WindowConfig, class_events, get_dataset, load_runs, \
    require_train_sessions, split_sessions, window_samples
from mi_latency.decoders import make_decide
from mi_latency.evaluation import accuracy, cohen_kappa
from mi_latency.latency import thread_state
from mi_latency.model_files import load_one_model, save_model
from mi_latency.preprocessing import design_bandpass
from mi_latency.replay.pipeline import PROBE, TICK, Decision, DecisionHead, Replay, window_end_samples
from mi_latency.replay.process import RealtimeSettings, tmp_dir
from mi_latency.replay.realtime import (CELL_KEYS, TICK_KEYS, Cell, Runner, cell_jobs, cell_timeout_s, label_check,
                                        log_paths, merge_logs, replay_cell, spawn_process, summarize_run)
from mi_latency.scripts.pilot_deep import check_windows_in_grid
from mi_latency.scripts.run_latency import check_ac_power, fit_pilot_models, load_subject_models, main_outputs, \
    reference_labels, refuse_existing, source_configs
from mi_latency.scripts.run_offline import session_windows
from mi_latency.sysinfo import collect_sysinfo

UNSCORED = -1  # trial index of a tick whose window does not end inside any imagery period
MS_PER_S = 1000.0


# --- settings ---------------------------------------------------------------------------------------------------------

def latency_benchmark_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return load_config(resolve_path(config["models"]["latency_config"]))


def check_seed(config: Mapping[str, Any], seed: int) -> None:
    if seed != config["models"]["seed"]:
        raise ValueError(f"--seed {seed} is not the replayed latency-benchmark seed {config['models']['seed']}")


def fast_outputs(config: Mapping[str, Any], seed: int) -> dict[str, Path]:
    fast = config["fast_mode"]
    return {key: resolve_path(fast[key].format(seed=seed)) for key in ("output", "decisions_output", "accuracy_output")}


def step_samples(step_ms: float, sfreq: float) -> int:
    """The tick step in samples; it must be a whole number of samples."""
    step = step_ms * sfreq / MS_PER_S
    if step < 1 or step != int(step):
        raise ValueError(f"a step of {step_ms} ms is {step} samples at {sfreq} Hz, not a whole number >= 1")
    return int(step)


def head_name(decoder: str, length_s: float) -> str:
    return f"{decoder}@{length_s:g}"


def build_heads(models: Mapping[tuple[str, float], Any], commands: Mapping[str, str], sfreq: float,
                step_ms: float) -> list[DecisionHead]:
    step = step_samples(step_ms, sfreq)
    return [DecisionHead(name=head_name(name, length_s), decide=make_decide(model),
                         window_samples=window_samples(length_s, sfreq), step_samples=step, commands=commands)
            for (name, length_s), model in models.items()]


# --- one run -------------------------------------------------------------------------------------------------------------

def run_onsets(raw: mne.io.BaseRaw, event_id: Mapping[str, int]) -> tuple[np.ndarray, np.ndarray]:
    events = class_events(raw, event_id)
    names = {code: name for name, code in event_id.items()}
    return events[:, 0] - raw.first_samp, np.array([names[code] for code in events[:, 2]])


def probe_samples(onsets: np.ndarray, windows: WindowConfig, cue_s: float, heads: Iterable[DecisionHead],
                  sfreq: float) -> dict[str, np.ndarray]:
    """Head name -> end sample of every offline window of the run (where the equivalence probes go)."""
    offset = round(windows.start_s(cue_s) * sfreq)
    return {head.name: window_end_samples(onsets, offset, head.window_samples) for head in heads}


def stream_run(replay: Replay, raw: mne.io.BaseRaw, chunk_samples: int, probes: Mapping[str, np.ndarray]
               ) -> list[Decision]:
    if chunk_samples < 1:
        raise ValueError(f"chunk_samples must be >= 1, got {chunk_samples}")
    data = raw.get_data(picks="eeg")
    replay.start_run(probes)
    decisions: list[Decision] = []
    for start in range(0, data.shape[1], chunk_samples):
        decisions += replay.push(data[:, start:start + chunk_samples])
    return decisions


def equivalence_check(decisions: Iterable[Decision], offline: Trials, run: int, reference: pd.DataFrame,
                      decoder: str, length_s: float, atol: float, rtol: float) -> dict[str, Any]:
    """One head x run: do the probe windows equal the offline windows (within tolerance) and the probe labels the
    reported offline predictions (exactly)?"""
    probes = [d for d in decisions if d.kind == PROBE and d.head == head_name(decoder, length_s)]
    in_run = np.flatnonzero(offline.run == run)
    expected = reference[(reference["decoder"] == decoder) & (reference["window_s"] == length_s)
                         & (reference["trial"].isin(in_run))].sort_values("trial")
    row = {"decoder": decoder, "window_s": length_s, "run": run, "n_offline": len(in_run), "n_probes": len(probes),
           "n_reported": len(expected)}
    if not len(probes) == len(in_run) == len(expected):
        return row | {"n_windows_equal": 0, "max_abs_diff": np.nan, "n_labels_equal": 0, "all_equal": False}
    windows = np.stack([d.window for d in probes])
    diff = np.abs(windows - offline.X[in_run])
    within = np.all(diff <= atol + rtol * np.abs(offline.X[in_run]), axis=(1, 2))
    labels_equal = np.array([d.label for d in probes]) == expected["y_pred"].to_numpy()
    return row | {"n_windows_equal": int(within.sum()), "max_abs_diff": float(diff.max()),
                  "n_labels_equal": int(labels_equal.sum()), "all_equal": bool(within.all() and labels_equal.all())}


def score_ticks(decisions: Iterable[Decision], onsets: np.ndarray, classes: np.ndarray, first_trial: int,
                cue_s: float, imagery_end_s: float, sfreq: float) -> pd.DataFrame:
    """One row per tick: the trial whose imagery period [cue, imagery end] its window ends in (else UNSCORED), the
    time since that cue, the true label and correctness. `first_trial` is the session-wide index of the run's first
    trial."""
    cue = onsets + round(cue_s * sfreq)
    end = onsets + round(imagery_end_s * sfreq)
    rows = []
    for d in decisions:
        if d.kind != TICK:
            continue
        hit = np.flatnonzero((cue <= d.end_sample) & (d.end_sample <= end))
        if len(hit) > 1:
            raise ValueError(f"sample {d.end_sample} lies in the imagery period of {len(hit)} trials")
        decoder, length_s = d.head.split("@")
        row = {"decoder": decoder, "window_s": float(length_s), "end_sample": d.end_sample, "y_pred": d.label,
               "command": d.command, "trial": UNSCORED, "time_since_cue_s": np.nan, "y_true": None, "correct": None}
        if len(hit):
            i = int(hit[0])
            row |= {"trial": first_trial + i, "time_since_cue_s": (d.end_sample - cue[i]) / sfreq,
                    "y_true": classes[i], "correct": bool(d.label == classes[i])}
        rows.append(row)
    return pd.DataFrame(rows)


# --- one subject -------------------------------------------------------------------------------------------------------

def fast_subject(sessions: Sessions, event_id: Mapping[str, int], data_config: Mapping[str, Any],
                 models: Mapping[tuple[str, float], Any], reference: pd.DataFrame, config: Mapping[str, Any]
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fast-mode replay of one subject's test runs: (equivalence rows per head x run, scored ticks). Raises
    EquivalenceError, carrying the rows so far, after the first run whose check fails."""
    dataset = DatasetConfig.from_dict(data_config["dataset"])
    windows = WindowConfig.from_dict(data_config["windows"])
    pre, replay_cfg, fast = data_config["preprocessing"], config["replay"], config["fast_mode"]
    test_runs = split_sessions(sessions, dataset.train_sessions, dataset.test_sessions).test
    if fast["sessions"] != dataset.test_sessions:
        raise ValueError(f"fast mode replays {fast['sessions']}, the data config's test sessions are "
                         f"{dataset.test_sessions}")
    sfreq = test_runs[0].info["sfreq"]
    offline = {length_s: test for length_s, _, test in session_windows(sessions, event_id, data_config)}
    heads = build_heads(models, replay_cfg["commands"], sfreq, replay_cfg["step_ms"])
    n_channels = len(mne.pick_types(test_runs[0].info, eeg=True))
    capacity = max(round(config["realtime"]["buffer_s"] * sfreq), max(h.window_samples for h in heads))
    replay = Replay(design_bandpass(*pre["band_hz"], pre["filter_order"], sfreq), n_channels, capacity, heads)

    checks, scored, first_trial = [], [], 0
    for run, raw in enumerate(test_runs):
        onsets, classes = run_onsets(raw, event_id)
        decisions = stream_run(replay, raw, replay_cfg["chunk_samples"], probe_samples(onsets, windows, dataset.cue_s,
                                                                                            heads, sfreq))
        for name, length_s in models:
            checks.append(equivalence_check(decisions, offline[length_s], run, reference, name, length_s,
                                            fast["equivalence"]["atol"], fast["equivalence"]["rtol"]))
        scored.append(score_ticks(decisions, onsets, classes, first_trial, dataset.cue_s, dataset.imagery_end_s, sfreq)
                      .assign(run=run))
        first_trial += len(onsets)
        if not all(row["all_equal"] for row in checks[-len(models):]):
            failed = [f"{r['decoder']} {r['window_s']} s" for r in checks[-len(models):] if not r["all_equal"]]
            raise EquivalenceError(f"run {run}: replay differs from offline for {', '.join(failed)}",
                                   pd.DataFrame(checks), pd.concat(scored, ignore_index=True))
    return pd.DataFrame(checks), pd.concat(scored, ignore_index=True)


class EquivalenceError(RuntimeError):
    """A probe window or label differed from the offline one."""

    def __init__(self, message: str, checks: pd.DataFrame, scored: pd.DataFrame):
        super().__init__(message)
        self.checks, self.scored = checks, scored


# --- pseudo-online accuracy ----------------------------------------------------------------------------------------------

def accuracy_time_course(scored: pd.DataFrame, bin_s: float, labels: Iterable[str]) -> pd.DataFrame:
    """Per decoder x window x binned time since the cue: accuracy per subject, then mean / min / max over subjects,
    and the numbers of subjects and scored ticks."""
    ticks = scored[scored["trial"] != UNSCORED].copy()
    if ticks.empty:
        raise ValueError("no scored ticks")
    ticks["time_since_cue_s"] = (ticks["time_since_cue_s"] / bin_s).round().astype(int) * bin_s
    ticks["correct"] = ticks["correct"].astype(bool).astype(float)  # object dtype when unscored ticks held None
    per_subject = (ticks.groupby(["decoder", "window_s", "time_since_cue_s", "subject"], sort=True)["correct"]
                   .agg(accuracy="mean", n_ticks="size").reset_index())
    table = (per_subject.groupby(["decoder", "window_s", "time_since_cue_s"], sort=True)
             .agg(accuracy_mean=("accuracy", "mean"), accuracy_min=("accuracy", "min"), accuracy_max=("accuracy", "max"),
                  n_subjects=("subject", "nunique"), n_ticks=("n_ticks", "sum")).reset_index())
    table["n_classes"] = len(list(labels))
    return table


def competition_style_kappa(scored: pd.DataFrame, bin_s: float, labels: Iterable[str]) -> pd.DataFrame:
    """Per subject x decoder x window: the largest kappa over the time-since-cue bins, as the competition judged
    continuous outputs (desc_2a.pdf; Ang et al. 2012). Optimistic: the time point is chosen on the test data."""
    ticks = scored[scored["trial"] != UNSCORED].copy()
    ticks["bin_s"] = (ticks["time_since_cue_s"] / bin_s).round().astype(int) * bin_s
    labels = list(labels)
    rows = []
    for (subject, decoder, length_s), group in ticks.groupby(["subject", "decoder", "window_s"], sort=True):
        by_bin = {bin_s: cohen_kappa(g["y_true"], g["y_pred"], labels) for bin_s, g in group.groupby("bin_s")}
        best = max(by_bin, key=lambda b: (np.nan_to_num(by_bin[b], nan=-np.inf), -b))
        rows.append({"subject": subject, "decoder": decoder, "window_s": length_s, "max_kappa": by_bin[best],
                     "at_time_since_cue_s": best, "n_bins": len(by_bin), "optimistic": True})
    return pd.DataFrame(rows)


# --- the fast run -----------------------------------------------------------------------------------------------------

def run_fast(config: Mapping[str, Any], seed: int, provenance: Mapping[str, Any]) -> None:
    check_seed(config, seed)
    latency_cfg = latency_benchmark_config(config)
    data_config, decoders, _ = source_configs(latency_cfg)
    cfg = DatasetConfig.from_dict(data_config["dataset"])
    lengths_s = data_config["windows"]["lengths_s"]
    outputs = fast_outputs(config, seed)
    refuse_existing(outputs.values())
    manifest = pd.read_csv(main_outputs(latency_cfg["main"], seed)["manifest"])
    reference = reference_labels(latency_cfg, seed)
    torch.use_deterministic_algorithms(True)  # as in the latency benchmark

    dataset = get_dataset(cfg.name, **cfg.dataset_options)
    state = {k: v for k, v in (collect_sysinfo() | thread_state()).items() if k not in provenance}
    checks, scored = [], []
    for subject in cfg.subjects:
        sessions = load_runs(dataset, subject, cfg)
        models, hashes = load_subject_models(manifest, subject, decoders, lengths_s)
        try:
            subject_checks, subject_scored = fast_subject(sessions, dataset.event_id, data_config, models,
                                                          reference[reference["subject"] == subject], config)
        except EquivalenceError as error:
            checks.append(_with_hashes(error.checks.assign(subject=subject), hashes))
            _write(checks, scored + [error.scored.assign(subject=subject)], outputs, state, provenance)
            raise RuntimeError(f"subject {subject}: {error}; see {outputs['output']}") from error
        checks.append(_with_hashes(subject_checks.assign(subject=subject), hashes))
        scored.append(subject_scored.assign(subject=subject))
        print(f"subject {subject}: {int(subject_checks['all_equal'].sum())} / {len(subject_checks)} head x run cells "
              f"equal offline; {int((subject_scored['trial'] != UNSCORED).sum())} scored ticks", flush=True)
    _write(checks, scored, outputs, state, provenance)
    all_scored = pd.concat(scored, ignore_index=True)
    labels = list(dataset.event_id)
    table = accuracy_time_course(all_scored, config["scoring"]["time_bin_s"], labels)
    if config["scoring"]["competition_kappa"]:
        kappa = competition_style_kappa(all_scored, config["scoring"]["time_bin_s"], labels)
        table = pd.concat([table, kappa], ignore_index=True)
    table.assign(**state, **provenance).to_csv(outputs["accuracy_output"], index=False)
    print(f"wrote {outputs['accuracy_output']}")


def _with_hashes(checks: pd.DataFrame, hashes: Mapping[tuple[str, float], str]) -> pd.DataFrame:
    checks["model_sha256"] = [hashes[name, length_s] for name, length_s in zip(checks["decoder"], checks["window_s"])]
    return checks


def _write(checks: list[pd.DataFrame], scored: list[pd.DataFrame], outputs: Mapping[str, Path],
           state: Mapping[str, Any], provenance: Mapping[str, Any]) -> None:
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(checks, ignore_index=True).assign(**state, **provenance).to_csv(outputs["output"], index=False)
    pd.concat(scored, ignore_index=True).assign(**provenance).to_csv(outputs["decisions_output"], index=False,
                                                                     compression="gzip")
    print(f"wrote {outputs['output']} and {outputs['decisions_output']}", flush=True)


# --- real-time mode ----------------------------------------------------------------------------------------------

def realtime_outputs(config: Mapping[str, Any], seed: int, night: int) -> dict[str, Path]:
    realtime = config["realtime"]
    return {key: resolve_path(realtime[key].format(seed=seed, night=night)) for key in ("output", "raw_output")}


def pilot_outputs(config: Mapping[str, Any], seed: int) -> dict[str, Path]:
    pilot = config["pilot"]
    return {key: resolve_path(pilot[key].format(seed=seed)) for key in ("output", "raw_output", "manifest")}


def pilot_model_file(pilot: Mapping[str, Any], subject: int, name: str, length_s: float, seed: int) -> str:
    """Path of one pilot model file, relative to the repository."""
    name = pilot["model_file"].format(subject=subject, decoder=name, window_s=length_s, seed=seed)
    return (Path(pilot["model_dir"]) / name).as_posix()


def replay_capacity(buffer_s: float, sfreq: float, window: int) -> int:
    """Ring-buffer size: `realtime.buffer_s` of samples, at least one window."""
    return max(round(buffer_s * sfreq), window)


def cell_keys(cell: Cell) -> dict[str, Any]:
    return {key: getattr(cell, key) for key in CELL_KEYS}


def realtime_cell(cell: Cell, raw: mne.io.BaseRaw, data_config: Mapping[str, Any], config: Mapping[str, Any],
                  settings: RealtimeSettings, manifest: Path, reference: pd.DataFrame,
                  provenance: Mapping[str, Any], runner: Runner) -> tuple[dict[str, Any], pd.DataFrame]:
    """One real-time replay of one run for one decoder x window: (summary row, decision rows), label-checked
    against the fast-mode ticks in `reference`."""
    pre, replay_cfg = data_config["preprocessing"], config["replay"]
    sfreq = raw.info["sfreq"]
    data = raw.get_data(picks="eeg")
    step = step_samples(replay_cfg["step_ms"], sfreq)
    capacity = replay_capacity(config["realtime"]["buffer_s"], sfreq, window_samples(cell.window_s, sfreq))
    paths = log_paths(tmp_dir(config), cell)
    jobs = cell_jobs(cell, settings, data, sfreq, design_bandpass(*pre["band_hz"], pre["filter_order"], sfreq),
                     replay_cfg["commands"], step, capacity, manifest, paths)
    logs, wall_s = replay_cell(jobs, paths, cell_timeout_s(data.shape[1], sfreq, settings), settings, runner)
    decisions = merge_logs(logs, cell, sfreq, step, config["stages"], config["stage_delays"])
    decisions, labels = label_check(decisions, reference, cell)
    summary = summarize_run(decisions, logs, cell, config["stage_delays"], config["budget"]["percentiles"],
                            config["realtime"]["pacing_percentiles"], exclude=provenance)
    print(f"{cell.name}: {summary['n_decisions']} decisions, {summary['dropped_samples']} dropped, labels equal "
          f"fast {labels['labels_equal_fast']}, {wall_s:.0f} s", flush=True)
    return summary | labels | {"wall_time_s": wall_s} | dict(provenance), decisions.assign(**provenance)


def fast_reference(path: Path, subjects: Iterable[int], runs: Iterable[int]) -> pd.DataFrame:
    """The fast-mode ticks of the given subjects and runs: TICK_KEYS and y_pred."""
    ticks = pd.read_csv(path, usecols=[*TICK_KEYS, "y_pred"])
    return ticks[ticks["subject"].isin(list(subjects)) & ticks["run"].isin(list(runs))].reset_index(drop=True)


def _write_realtime(rows: list[dict[str, Any]], decisions: list[pd.DataFrame], outputs: Mapping[str, Path]) -> None:
    if not rows:
        return
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(outputs["output"], index=False)
    pd.concat(decisions, ignore_index=True).to_csv(outputs["raw_output"], index=False, compression="gzip")
    print(f"wrote {outputs['output']} and {outputs['raw_output']}", flush=True)


def run_realtime(config: Mapping[str, Any], seed: int, night: int, provenance: Mapping[str, Any],
                 runner: Runner = spawn_process) -> None:
    """One night: every subject of `realtime.nights[night]` x run x window x decoder, each cell on its own stream.
    A failing cell stops the night after the rows so far are written."""
    check_seed(config, seed)
    realtime = config["realtime"]
    if night not in realtime["nights"]:
        raise ValueError(f"night {night} is not one of realtime.nights {sorted(realtime['nights'])}")
    outputs = realtime_outputs(config, seed, night)
    refuse_existing(outputs.values())
    check_ac_power(realtime)
    settings = RealtimeSettings.from_config(config)
    latency_cfg = latency_benchmark_config(config)
    data_config, decoders, _ = source_configs(latency_cfg)
    cfg = DatasetConfig.from_dict(data_config["dataset"])
    subjects = realtime["nights"][night]
    if outside := set(subjects) - set(cfg.subjects):
        raise ValueError(f"night subjects not in the dataset config: {sorted(outside)}")
    manifest = main_outputs(latency_cfg["main"], seed)["manifest"]
    reference = fast_reference(fast_outputs(config, seed)["decisions_output"], subjects, realtime["runs"])

    dataset = get_dataset(cfg.name, **cfg.dataset_options)
    rows, decisions = [], []
    for subject in subjects:
        test_runs = split_sessions(load_runs(dataset, subject, cfg), cfg.train_sessions,
                                   cfg.test_sessions).test
        for run in realtime["runs"]:
            for length_s in data_config["windows"]["lengths_s"]:
                for name in decoders:
                    cell = Cell(subject, name, float(length_s), run)
                    check_ac_power(realtime)   # a mid-cell unplug still shows only afterwards
                    try:
                        row, cell_decisions = realtime_cell(cell, test_runs[run], data_config, config, settings,
                                                            manifest, reference, provenance, runner)
                    except Exception as error:
                        _write_realtime(rows, decisions, outputs)
                        raise RuntimeError(f"{cell.name}: {error}; earlier cells written; temporary logs, if "
                                           f"any, in {tmp_dir(config)}") from error
                    rows.append(row)
                    decisions.append(cell_decisions)
    _write_realtime(rows, decisions, outputs)


# --- session-T pilot --------------------------------------------------------------------------------------------------

def fast_ticks(model: Any, raw: mne.io.BaseRaw, cell: Cell, data_config: Mapping[str, Any],
               config: Mapping[str, Any]) -> tuple[pd.DataFrame, float]:
    """The fast-mode ticks of one model on one run (the pilot's reference) and the wall time in seconds."""
    pre, replay_cfg = data_config["preprocessing"], config["replay"]
    sfreq = raw.info["sfreq"]
    heads = build_heads({(cell.decoder, cell.window_s): model}, replay_cfg["commands"], sfreq, replay_cfg["step_ms"])
    replay = Replay(design_bandpass(*pre["band_hz"], pre["filter_order"], sfreq),
                    len(mne.pick_types(raw.info, eeg=True)),
                    replay_capacity(config["realtime"]["buffer_s"], sfreq, heads[0].window_samples), heads)
    start = time.perf_counter()
    decisions = stream_run(replay, raw, replay_cfg["chunk_samples"], {})
    wall_s = time.perf_counter() - start
    ticks = pd.DataFrame([{"end_sample": d.end_sample, "y_pred": d.label, "command": d.command}
                          for d in decisions if d.kind == TICK], columns=["end_sample", "y_pred", "command"])
    return ticks.assign(**cell_keys(cell))[[*TICK_KEYS, "y_pred", "command"]], wall_s


def pilot_ok(report: pd.DataFrame) -> bool:
    """No dropped sample and identical labels in every real-time config."""
    replayed = report[report["mode"] == "realtime"]
    return bool(len(replayed)) and bool((replayed["dropped_samples"] == 0).all()
                                        and replayed["labels_equal_fast"].astype(bool).all())


def run_pilot(config: Mapping[str, Any], seed: int, provenance: Mapping[str, Any],
              runner: Runner = spawn_process) -> pd.DataFrame:
    """Fit and save the pilot models (session T), replay the held-out runs in fast mode and in real time, write the
    report; raises after writing if a sample was dropped or a label differs."""
    check_seed(config, seed)
    pilot = config["pilot"]
    latency_cfg = latency_benchmark_config(config)
    data_config, decoders, deep_names = source_configs(latency_cfg)
    cfg = DatasetConfig.from_dict(data_config["dataset"])
    require_train_sessions(pilot["sessions"], cfg)
    check_windows_in_grid(pilot["windows_s"], data_config)
    if outside := set(pilot["subjects"]) - set(cfg.subjects):
        raise ValueError(f"pilot subjects not in the dataset config: {sorted(outside)}")
    if not set(pilot["decoders"]) <= set(decoders):
        raise ValueError(f"pilot decoders not in the latency-benchmark decoders: {pilot['decoders']}")
    outputs = pilot_outputs(config, seed)
    files = {(subject, name, float(length_s)): pilot_model_file(pilot, subject, name, length_s, seed)
             for subject in pilot["subjects"] for length_s in pilot["windows_s"] for name in pilot["decoders"]}
    refuse_existing([*outputs.values(), *map(resolve_path, files.values())])
    check_ac_power(config["realtime"])
    settings = RealtimeSettings.from_config(config)

    dataset = get_dataset(cfg.name, **cfg.dataset_options)
    replayed, manifest_rows = {}, []
    for subject in pilot["subjects"]:  # every model is saved before anything is replayed
        sessions = load_runs(dataset, subject, cfg)
        runs = [run for name in pilot["sessions"] for run in sessions[name]]
        models, _ = fit_pilot_models(runs, dataset.event_id, data_config, decoders, deep_names, pilot["decoders"],
                                     pilot["windows_s"], pilot["replayed_runs"], seed)
        for (name, length_s), model in models.items():
            path = files[subject, name, float(length_s)]
            manifest_rows.append({"subject": subject, "decoder": name, "window_s": float(length_s),
                                  "model_file": path, "sha256": save_model(model, resolve_path(path))})
        first = len(runs) - pilot["replayed_runs"]
        replayed[subject] = {first + i: raw for i, raw in enumerate(runs[first:])}
    manifest = pd.DataFrame(manifest_rows).assign(**provenance)
    outputs["manifest"].parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(outputs["manifest"], index=False)
    torch.use_deterministic_algorithms(True)  # as the consumer runs it

    rows, decisions = [], []
    for subject, name, length_s in files:
        model, _ = load_one_model(manifest, subject, name, length_s)
        for run, raw in replayed[subject].items():
            cell = Cell(subject, name, length_s, run)
            fast, fast_wall_s = fast_ticks(model, raw, cell, data_config, config)
            row, cell_decisions = realtime_cell(cell, raw, data_config, config, settings, outputs["manifest"], fast,
                                                provenance, runner)
            rows += [row | {"mode": "realtime"},
                     cell_keys(cell) | {"mode": "fast", "n_decisions": len(fast), "wall_time_s": fast_wall_s}
                     | dict(provenance)]
            decisions += [cell_decisions.assign(mode="realtime"), fast.assign(mode="fast", **provenance)]
    report = pd.DataFrame(rows)
    report.to_csv(outputs["output"], index=False)
    pd.concat(decisions, ignore_index=True).to_csv(outputs["raw_output"], index=False, compression="gzip")
    print(f"wrote {outputs['output']}, {outputs['raw_output']} and {outputs['manifest']}")
    if not pilot_ok(report):
        raise RuntimeError(f"pilot: dropped samples or real-time labels differing from fast mode; stop and report; "
                           f"see {outputs['output']}")
    return report


# --- command line -----------------------------------------------------------------------------------------------------

def add_arguments(parser) -> None:
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fast", action="store_true", help="fast mode: equivalence check and pseudo-online accuracy")
    mode.add_argument("--realtime", action="store_true", help="real-time mode (LSL, wall clock): one night, see --night")
    mode.add_argument("--pilot", action="store_true", help="session-T pilot of the real-time mode")
    parser.add_argument("--night", type=int, help="with --realtime: the night of realtime.nights")


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance, args = load_run_args(__doc__, argv, add_arguments)
    if (args.night is not None) != args.realtime:
        raise ValueError("--night goes with --realtime, and --realtime needs --night")
    if args.fast:
        run_fast(config, seed, provenance)
    elif args.realtime:
        run_realtime(config, seed, args.night, provenance)
    else:
        run_pilot(config, seed, provenance)


if __name__ == "__main__":
    main()

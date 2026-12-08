"""Real-time mode orchestrator: one process trio (actuator stub -> consumer -> outlet) per subject x decoder x
window x run, their logs merged into one row per decision and one summary row per run, and the labels checked
against the fast mode. A failing or overrunning process terminates the others; its temporary logs are kept."""

import multiprocessing
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from mi_latency.data import window_samples
from mi_latency.replay.actuator import ActuatorSpec, run_actuator
from mi_latency.replay.inlet import ConsumerSpec, max_decisions, run_consumer
from mi_latency.replay.outlet import OutletSpec, pacing_error, run_outlet
from mi_latency.replay.process import MS_PER_S, RealtimeSettings, read_log

ACTUATOR, CONSUMER, OUTLET = "actuator", "consumer", "outlet"
START_ORDER = (ACTUATOR, CONSUMER, OUTLET)
CELL_KEYS = ("subject", "decoder", "window_s", "run")
TICK_KEYS = (*CELL_KEYS, "end_sample")

Log = tuple[dict[str, np.ndarray], dict[str, Any]]


class Handle(Protocol):
    exitcode: int | None

    def is_alive(self) -> bool: ...

    def join(self, timeout: float | None = None) -> None: ...

    def terminate(self) -> None: ...


Runner = Callable[[Callable[[Any], None], Any, str], Handle]
Job = tuple[str, Callable[[Any], None], Any]  # (role, process target, its spec)


class ProcessFailure(RuntimeError):
    """A process of the trio failed or overran; the others were terminated."""


def spawn_process(target: Callable[[Any], None], spec: Any, name: str) -> Handle:
    process = multiprocessing.get_context("spawn").Process(target=target, args=(spec,), name=name)
    process.start()
    return process


def run_processes(jobs: Sequence[Job], runner: Runner, timeout_s: float, poll_s: float,
                  clock: Callable[[], float] = time.monotonic) -> float:
    """Start the jobs in order and wait for all; returns the wall time in seconds. A non-zero exit or the timeout
    terminates every process still alive and raises ProcessFailure."""
    if timeout_s <= 0 or poll_s <= 0:
        raise ValueError(f"need timeout_s > 0 and poll_s > 0, got {timeout_s} and {poll_s}")
    handles: dict[str, Handle] = {}
    start = clock()
    try:
        for role, target, spec in jobs:
            handles[role] = runner(target, spec, role)
        while True:
            if failed := [f"{role} (exit code {h.exitcode})" for role, h in handles.items()
                          if not h.is_alive() and h.exitcode != 0]:
                raise ProcessFailure(f"process failed: {', '.join(failed)}")
            alive = [role for role, h in handles.items() if h.is_alive()]
            if not alive:
                return clock() - start
            if clock() - start >= timeout_s:
                raise ProcessFailure(f"still running after {timeout_s:g} s: {', '.join(alive)}")
            handles[alive[0]].join(poll_s)
    finally:
        for handle in handles.values():
            if handle.is_alive():
                handle.terminate()
                handle.join(poll_s)


# --- one cell ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Cell:
    subject: int
    decoder: str
    window_s: float
    run: int

    @property
    def name(self) -> str:
        return f"s{self.subject}_{self.decoder}_w{self.window_s:g}_run{self.run}"


def log_paths(directory: Path, cell: Cell) -> dict[str, Path]:
    return {role: directory / f"{cell.name}_{role}.npz" for role in START_ORDER}


def cell_jobs(cell: Cell, settings: RealtimeSettings, data: np.ndarray, sfreq: float, sos: np.ndarray,
              commands: Mapping[str, str], step_samples: int, capacity: int, manifest: Path,
              paths: Mapping[str, Path]) -> list[Job]:
    """The three process specs of one cell, in start order; `data` is channels x samples."""
    n_channels, n_samples = data.shape
    consumer = ConsumerSpec(settings=settings, manifest=manifest, subject=cell.subject, decoder=cell.decoder,
                            window_s=cell.window_s, window_samples=window_samples(cell.window_s, sfreq),
                            step_samples=step_samples, commands=dict(commands), sos=sos, n_channels=n_channels,
                            capacity=capacity, n_samples=n_samples, log_path=paths[CONSUMER])
    actuator = ActuatorSpec(settings=settings, commands=tuple(commands.values()),
                            max_commands=max_decisions(n_samples, step_samples), log_path=paths[ACTUATOR])
    outlet = OutletSpec(settings=settings, data=data, sfreq=sfreq, log_path=paths[OUTLET])
    specs = {ACTUATOR: (run_actuator, actuator), CONSUMER: (run_consumer, consumer), OUTLET: (run_outlet, outlet)}
    return [(role, *specs[role]) for role in START_ORDER]


def cell_timeout_s(n_samples: int, sfreq: float, settings: RealtimeSettings) -> float:
    return n_samples / sfreq + settings.lead_s + settings.join_margin_s


def replay_cell(jobs: Sequence[Job], paths: Mapping[str, Path], timeout_s: float, settings: RealtimeSettings,
                runner: Runner = spawn_process) -> tuple[dict[str, Log], float]:
    """Run one cell's processes; returns (role -> (arrays, info), wall time). Stale logs are refused, read ones
    removed."""
    if stale := [str(path) for path in paths.values() if path.exists()]:
        raise FileExistsError(f"temporary logs from an earlier run exist (inspect, then remove): {stale}")
    wall_s = run_processes(jobs, runner, timeout_s, settings.poll_interval_s)
    logs = {role: read_log(path) for role, path in paths.items()}
    for path in paths.values():
        path.unlink()
    directory = next(iter(paths.values())).parent
    if not any(directory.iterdir()):
        directory.rmdir()
    return logs, wall_s


# --- merge and summary -------------------------------------------------------------------------------------------

def merge_logs(logs: Mapping[str, Log], cell: Cell, sfreq: float, step_samples: int, stages: Sequence[str],
               stage_delays: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    """One row per decision: cell keys, label, command, stamps, stage delays in ms, backlog (the decision ended after
    the next tick's nominal time) and whether the command was lost."""
    (outlet, _), (consumer, _), (actuator, _) = logs[OUTLET], logs[CONSUMER], logs[ACTUATOR]
    raw = pd.DataFrame(consumer)
    raw.insert(0, "decision", np.arange(len(raw)))
    end = raw["end_sample"].to_numpy()
    if len(end) and (end.min() < 0 or end.max() >= len(outlet["stamp"])):
        raise ValueError(f"decision end samples outside the {len(outlet['stamp'])} streamed samples")
    if not np.array_equal(raw["t_nominal"].to_numpy(), outlet["stamp"][end]):
        raise ValueError("the stamps the consumer received are not the nominal times the outlet pushed")
    raw["t_pushed"] = outlet["t_pushed"][end]
    received = pd.DataFrame(actuator).rename(columns={"command": "command_received"})
    raw = raw.merge(received, on="t_command_pushed", how="left", validate="one_to_one")
    arrived = raw["command_received"].notna()
    if (raw.loc[arrived, "command_received"] != raw.loc[arrived, "command"]).any():
        raise ValueError("the stub received a different command than the consumer sent for the same stamp")
    raw["command_lost"] = ~arrived
    for name, (first, second) in stage_delays.items():
        raw[f"{name}_ms"] = (raw[second] - raw[first]) * MS_PER_S
    raw["backlog"] = raw["t_decide_end"] > raw["t_nominal"] + step_samples / sfreq
    if missing := set(stages) - set(raw.columns):
        raise ValueError(f"stamps missing from the logs: {sorted(missing)}")
    columns = ["decision", "end_sample", "y_pred", "command", *stages, *(f"{n}_ms" for n in stage_delays), "backlog",
               "command_lost"]
    return raw[columns].assign(**asdict(cell))[[*CELL_KEYS, *columns]]


def percentile_columns(values: Iterable[float], percentiles: Sequence[float], prefix: str) -> dict[str, float]:
    """`<prefix>_p<q>_ms` per percentile and `<prefix>_max_ms` over the finite values; NaN if there are none."""
    if any(not 0 <= q <= 100 for q in percentiles):
        raise ValueError(f"percentiles must lie in [0, 100], got {list(percentiles)}")
    v = np.asarray(list(values), dtype=np.float64)
    v = v[np.isfinite(v)]
    stats = {f"{prefix}_p{q:g}_ms": float(np.percentile(v, q)) if v.size else np.nan for q in percentiles}
    return stats | {f"{prefix}_max_ms": float(v.max()) if v.size else np.nan}


def summarize_run(raw: pd.DataFrame, logs: Mapping[str, Log], cell: Cell, stage_delays: Iterable[str],
                  percentiles: Sequence[float], pacing_percentiles: Sequence[float],
                  exclude: Iterable[str] = ()) -> dict[str, Any]:
    """One row per run: counts, stage percentiles, pacing error, model hash and each process's info prefixed with
    its role (minus the `exclude` keys)."""
    (outlet, outlet_info), (_, consumer_info), (actuator, actuator_info) = (logs[OUTLET], logs[CONSUMER],
                                                                           logs[ACTUATOR])
    row = asdict(cell) | {
        "n_samples": consumer_info["n_samples"], "n_received": consumer_info["n_received"],
        "dropped_samples": consumer_info["n_samples"] - consumer_info["n_received"],
        "timed_out": consumer_info["timed_out"], "n_decisions": len(raw), "n_backlog": int(raw["backlog"].sum()),
        "n_commands_lost": int(raw["command_lost"].sum()),
        "n_commands_unmatched": len(actuator["command"]) - int((~raw["command_lost"]).sum()),
        "actuator_ended": actuator_info["ended"], "model_sha256": consumer_info["model_sha256"]}
    for name in stage_delays:
        row |= percentile_columns(raw[f"{name}_ms"], percentiles, name)
    pacing = pacing_error(outlet["t_pushed"], outlet["deadline"], outlet_info["chunk_samples"]) * MS_PER_S
    row |= percentile_columns(pacing, pacing_percentiles, "pacing_error")
    exclude = set(exclude)
    for role, (_, info) in ((CONSUMER, logs[CONSUMER]), (OUTLET, logs[OUTLET]), (ACTUATOR, logs[ACTUATOR])):
        row |= {f"{role}_{key}": value for key, value in info.items() if key not in exclude}
    return row


def label_check(raw: pd.DataFrame, reference: pd.DataFrame, cell: Cell) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Real-time labels against the fast-mode labels (`reference`) at the same ticks. Returns the decisions with
    `y_fast` and `label_equal_fast`, and the counts."""
    key = asdict(cell)
    mine = reference[(reference[list(CELL_KEYS)] == pd.Series(key)).all(axis=1)]
    fast = mine[list(TICK_KEYS) + ["y_pred"]].rename(columns={"y_pred": "y_fast"})
    checked = raw.merge(fast, on=list(TICK_KEYS), how="left", validate="one_to_one")
    checked["label_equal_fast"] = checked["y_pred"] == checked["y_fast"]
    n_equal = int(checked["label_equal_fast"].sum())
    counts = {"n_ticks_fast": len(fast), "n_ticks_compared": int(checked["y_fast"].notna().sum()),
              "n_labels_equal": n_equal, "labels_equal_fast": n_equal == len(fast) == len(raw)}
    return checked, counts

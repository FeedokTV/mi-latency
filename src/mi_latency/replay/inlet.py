"""Real-time consumer process: LSL inlet -> `Replay` (filter, buffer, ticks, `decide()`) -> command stream, for one
saved model (decoder x window), SHA-256 checked against the manifest. Always ends with `end_command` to the stub."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import pylsl
import torch

from mi_latency.decoders import make_decide
from mi_latency.latency import thread_setting, thread_state
from mi_latency.model_files import load_one_model
from mi_latency.replay.pipeline import Decision, DecisionHead, Replay
from mi_latency.replay.process import (RealtimeSettings, SampleSource, open_inlet, performance, process_state,
                                       wait_for_departure, write_log)

DECISION_STAMPS = ("t_nominal", "t_pulled", "t_filtered", "t_window", "t_decide_start", "t_decide_end",
                   "t_command_pushed")


class CommandSink(Protocol):
    """What the consumer needs of the command outlet (pylsl.StreamOutlet has it)."""

    def push_sample(self, x: list[str], timestamp: float) -> None: ...


@dataclass(frozen=True)
class ConsumerSpec:
    settings: RealtimeSettings
    manifest: Path
    subject: int
    decoder: str
    window_s: float
    window_samples: int
    step_samples: int
    commands: Mapping[str, str]
    sos: np.ndarray
    n_channels: int  # EEG channels, without the index channel
    capacity: int
    n_samples: int
    log_path: Path


def max_decisions(n_samples: int, step_samples: int) -> int:
    """Upper bound on the ticks of a run, for preallocating the log."""
    if n_samples < 0 or step_samples < 1:
        raise ValueError(f"need n_samples >= 0 and step_samples >= 1, got {n_samples} and {step_samples}")
    return n_samples // step_samples + 1


class DecisionLog:
    """Per-decision stamps, end sample, label and command, preallocated so the loop allocates nothing."""

    def __init__(self, capacity: int, text_width: int):
        if capacity < 1 or text_width < 1:
            raise ValueError(f"need capacity >= 1 and text_width >= 1, got {capacity} and {text_width}")
        self.n = 0
        self._end = np.full(capacity, -1, dtype=np.int64)
        self._text = {key: np.empty(capacity, dtype=f"U{text_width}") for key in ("y_pred", "command")}
        self._stamps = {key: np.full(capacity, np.nan) for key in DECISION_STAMPS}

    def add(self, decision: Decision, t_command_pushed: float) -> None:
        if self.n == len(self._end):
            raise RuntimeError(f"decision log full ({self.n} decisions): it was sized too small")
        i = self.n
        self._end[i] = decision.end_sample
        self._text["y_pred"][i], self._text["command"][i] = decision.label, decision.command
        for key in DECISION_STAMPS[:-1]:
            self._stamps[key][i] = decision.times[key]
        self._stamps["t_command_pushed"][i] = t_command_pushed
        self.n += 1

    def arrays(self) -> dict[str, np.ndarray]:
        return {"end_sample": self._end[:self.n].copy()} | {k: v[:self.n].copy() for k, v in
                                                             (self._text | self._stamps).items()}


class StreamError(RuntimeError):
    """A sample was dropped or reordered; carries what was logged up to it."""

    def __init__(self, message: str, log: DecisionLog, n_received: int):
        super().__init__(message)
        self.log, self.n_received = log, n_received


def check_index(index: float, expected: int) -> None:
    """The index channel must equal the consumer's own count of received samples."""
    if index == expected:
        return
    what = "dropped sample(s)" if index > expected else "a reordered or repeated sample"
    raise ValueError(f"sample index {index:g} arrived where {expected} was expected: {what}")


def consume(source: SampleSource, replay: Replay, commands: CommandSink, n_samples: int, n_channels: int,
            index_channel: bool, clock: Callable[[], float], first_timeout_s: float, pull_timeout_s: float,
            end_command: str) -> tuple[DecisionLog, int, bool]:
    """Pull up to `n_samples` samples through `replay` and push a command per decision; `end_command` always last.
    Returns (log, samples received, whether a pull timed out)."""
    if len(replay.heads) != 1:
        raise ValueError(f"the real-time consumer runs one decision head, got {len(replay.heads)}")
    head = replay.heads[0]
    width = max(len(str(text)) for text in [*head.commands, *head.commands.values()])
    log = DecisionLog(max_decisions(n_samples, head.step_samples), width)
    expected_width = n_channels + int(index_channel)
    received, timed_out, timeout = 0, False, first_timeout_s
    try:
        while received < n_samples:
            sample, stamp = source.pull_sample(timeout=timeout)
            t_pulled = clock()
            if sample is None:
                timed_out = True
                break
            timeout = pull_timeout_s
            values = np.asarray(sample, dtype=np.float64)
            if values.shape != (expected_width,):
                raise StreamError(f"sample of {values.size} values, expected {expected_width}", log, received)
            if index_channel:
                try:
                    check_index(values[-1], received)
                except ValueError as error:
                    raise StreamError(str(error), log, received) from error
            decisions = replay.push(values[:n_channels, None], {"t_nominal": stamp, "t_pulled": t_pulled})
            received += 1
            for decision in decisions:
                t_command_pushed = clock()
                commands.push_sample([decision.command], t_command_pushed)
                log.add(decision, t_command_pushed)
    finally:
        commands.push_sample([end_command], clock())
    return log, received, timed_out


def build_replay(model: Any, spec: ConsumerSpec, clock: Callable[[], float]) -> Replay:
    head = DecisionHead(name=f"{spec.decoder}@{spec.window_s:g}", decide=make_decide(model),
                        window_samples=spec.window_samples, step_samples=spec.step_samples, commands=spec.commands)
    replay = Replay(spec.sos, spec.n_channels, spec.capacity, [head], clock=clock)
    replay.start_run()
    return replay


def run_consumer(spec: ConsumerSpec) -> None:
    s = spec.settings
    torch.use_deterministic_algorithms(True)  # as in the latency benchmark and the fast mode
    with thread_setting(s.consumer_threads, s.consumer_cpu):
        state = process_state() | thread_state()
        model, sha256 = load_one_model(pd.read_csv(spec.manifest), spec.subject, spec.decoder, spec.window_s)
        replay = build_replay(model, spec, pylsl.local_clock)
        command_info = pylsl.StreamInfo(s.commands.name, s.commands.type, 1, pylsl.IRREGULAR_RATE, pylsl.cf_string,
                                        s.commands.source_id)
        command_out = pylsl.StreamOutlet(command_info, max_buffered=s.outlet_max_buffered_s)
        if not command_out.wait_for_consumers(s.handshake_timeout_s):
            raise RuntimeError(f"consumer: the actuator stub did not connect within {s.handshake_timeout_s} s")
        inlet = open_inlet(s.eeg, s.resolve_timeout_s, s.handshake_timeout_s, s.inlet_max_buflen_s)
        error = None
        with performance(s.record_performance, s.consumer_cpu) as reading:
            try:
                log, received, timed_out = consume(inlet, replay, command_out, spec.n_samples, spec.n_channels,
                                                   s.index_channel, pylsl.local_clock, s.lead_s + s.pull_timeout_s,
                                                   s.pull_timeout_s, s.end_command)
            except StreamError as stream_error:
                log, received, timed_out, error = stream_error.log, stream_error.n_received, False, str(stream_error)
        inlet.close_stream()
        stub_left = wait_for_departure(command_out.have_consumers, s.handshake_timeout_s, s.poll_interval_s)
        write_log(spec.log_path, log.arrays(),
                  state | reading | {"model_sha256": sha256, "n_samples": spec.n_samples, "n_received": received,
                                     "timed_out": timed_out, "stub_left": stub_left, "error": error})
    if error is not None:
        raise RuntimeError(f"consumer: {error}")

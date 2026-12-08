"""Actuator stub process: receives the consumer's commands and logs their push and receive times. Stops on the
consumer's final `end_command` or when no command arrives for `realtime.command_timeout_s`."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pylsl

from mi_latency.replay.process import (RealtimeSettings, SampleSource, open_inlet, performance, pin_to_cpu,
                                       process_state, write_log)


@dataclass(frozen=True)
class ActuatorSpec:
    settings: RealtimeSettings
    commands: tuple[str, ...]
    max_commands: int  # log size: the most decisions the consumer can make in the run
    log_path: Path


def receive(source: SampleSource, clock: Callable[[], float], timeout_s: float, end_command: str,
            commands: Sequence[str], max_commands: int) -> tuple[dict[str, np.ndarray], bool]:
    """Pull commands until `end_command` (ended = True) or a pull timeout (ended = False)."""
    if max_commands < 0:
        raise ValueError(f"max_commands must be >= 0, got {max_commands}")
    known = set(commands)
    if not known or end_command in known:
        raise ValueError(f"need a non-empty command table without the end command {end_command!r}")
    width = max(map(len, known))
    received = np.empty(max_commands, dtype=f"U{width}")
    t_pushed, t_received = np.full(max_commands, np.nan), np.full(max_commands, np.nan)
    n, ended = 0, False
    while True:
        sample, stamp = source.pull_sample(timeout=timeout_s)
        t = clock()
        if sample is None:
            break
        command = sample[0]
        if command == end_command:
            ended = True
            break
        if command not in known:
            raise ValueError(f"unknown command {command!r}")
        if n == max_commands:
            raise RuntimeError(f"more than {max_commands} commands: the log was sized too small")
        received[n], t_pushed[n], t_received[n] = command, stamp, t
        n += 1
    return {"command": received[:n], "t_command_pushed": t_pushed[:n], "t_command_received": t_received[:n]}, ended


def run_actuator(spec: ActuatorSpec) -> None:
    s = spec.settings
    pin_to_cpu(s.producer_cpu)
    state = process_state()
    inlet = open_inlet(s.commands, s.resolve_timeout_s, s.handshake_timeout_s, s.inlet_max_buflen_s)
    with performance(s.record_performance, s.producer_cpu) as reading:
        arrays, ended = receive(inlet, pylsl.local_clock, s.command_timeout_s, s.end_command, spec.commands,
                                spec.max_commands)
    inlet.close_stream()
    write_log(spec.log_path, arrays, state | reading | {"ended": ended, "n_commands": len(arrays["command"])})

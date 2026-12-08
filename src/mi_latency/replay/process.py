"""Shared by the real-time processes: settings, CPU pinning, recorded machine state and the log file (arrays as
`.npz` entries plus one JSON entry of scalars, written once after the run so the loop does no I/O)."""

import json
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import psutil
import pylsl

from mi_latency.config import resolve_path
from mi_latency.sysinfo import collect_sysinfo, processor_performance

MS_PER_S = 1000.0
_INFO_KEY = "_info"


@dataclass(frozen=True)
class StreamName:
    name: str
    type: str
    source_id: str


@dataclass(frozen=True)
class RealtimeSettings:
    """Settings of the real-time mode, read once from the config and handed to each process (picklable)."""

    eeg: StreamName
    commands: StreamName
    channel_format: str
    chunk_samples: int
    index_channel: bool
    lead_s: float
    spin_margin_s: float
    handshake_timeout_s: float
    resolve_timeout_s: float
    pull_timeout_s: float
    command_timeout_s: float
    poll_interval_s: float
    join_margin_s: float
    outlet_max_buffered_s: int
    inlet_max_buflen_s: int
    end_command: str
    producer_cpu: int
    consumer_threads: int
    consumer_cpu: int | None
    record_performance: bool

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "RealtimeSettings":
        replay, realtime = config["replay"], config["realtime"]
        outlet = realtime["outlet"]
        if realtime["end_command"] in replay["commands"].values():
            raise ValueError(f"end_command {realtime['end_command']!r} is also an arm command")
        return cls(eeg=StreamName(**replay["eeg_stream"]), commands=StreamName(**replay["command_stream"]),
                   channel_format=replay["channel_format"], chunk_samples=int(replay["chunk_samples"]),
                   index_channel=bool(outlet["index_channel"]), lead_s=float(outlet["lead_s"]),
                   spin_margin_s=float(outlet["spin_margin_ms"]) / MS_PER_S,
                   handshake_timeout_s=float(outlet["handshake_timeout_s"]),
                   resolve_timeout_s=float(realtime["resolve_timeout_s"]),
                   pull_timeout_s=float(realtime["pull_timeout_s"]),
                   command_timeout_s=float(realtime["command_timeout_s"]),
                   poll_interval_s=float(realtime["poll_interval_s"]), join_margin_s=float(realtime["join_margin_s"]),
                   outlet_max_buffered_s=int(outlet["max_buffered_s"]),
                   inlet_max_buflen_s=int(realtime["inlet_max_buflen_s"]), end_command=realtime["end_command"],
                   producer_cpu=int(realtime["producer_cpu"]), consumer_threads=int(realtime["consumer"]["n_threads"]),
                   consumer_cpu=realtime["consumer"]["pinned_cpu"],
                   record_performance=bool(realtime["record_processor_performance"]))


class SampleSource(Protocol):
    """An inlet: `pull_sample` returns (sample, stamp), or (None, None) on a timeout."""

    def pull_sample(self, timeout: float) -> tuple[list[Any] | None, float | None]: ...


def tmp_dir(config: Mapping[str, Any]) -> Path:
    return resolve_path(config["realtime"]["tmp_dir"])


def pin_to_cpu(cpu: int) -> None:
    process = psutil.Process()
    if cpu not in (allowed := process.cpu_affinity()):
        raise ValueError(f"CPU {cpu} is not in this process's affinity {allowed}")
    process.cpu_affinity([cpu])


def process_state() -> dict[str, Any]:
    """Sysinfo plus the CPU affinity in force."""
    return collect_sysinfo() | {"affinity": ",".join(map(str, sorted(psutil.Process().cpu_affinity())))}


@contextmanager
def performance(record: bool, cpu: int | None) -> Iterator[dict[str, float | None]]:
    with processor_performance(cpu) if record else nullcontext({}) as reading:
        yield reading


def open_inlet(stream: StreamName, resolve_timeout_s: float, open_timeout_s: float,
               max_buflen_s: int) -> pylsl.StreamInlet:
    """Resolve `stream` by name and source_id and open an inlet that leaves the sender's stamps untouched."""
    found = pylsl.resolve_byprop("name", stream.name, minimum=1, timeout=resolve_timeout_s)
    ours = [info for info in found if info.source_id() == stream.source_id]
    if not ours:
        raise RuntimeError(f"no LSL stream named {stream.name!r} with source_id {stream.source_id!r} within "
                           f"{resolve_timeout_s} s (found {len(found)} with that name)")
    inlet = pylsl.StreamInlet(ours[0], max_buflen=max_buflen_s, processing_flags=pylsl.proc_none)
    inlet.open_stream(timeout=open_timeout_s)
    return inlet


def wait_for_departure(has_peer: Callable[[], bool], timeout_s: float, poll_s: float,
                       clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> bool:
    """Wait until `has_peer()` is False or `timeout_s` passed; True if the peer left. An outlet that exits at once
    could drop what is still in flight."""
    end = clock() + timeout_s
    while has_peer():
        if clock() >= end:
            return False
        sleep(poll_s)
    return True


def write_log(path: Path, arrays: Mapping[str, np.ndarray], info: Mapping[str, Any]) -> None:
    """Numpy arrays plus JSON-serialisable scalars; never overwrites an existing file."""
    if _INFO_KEY in arrays:
        raise ValueError(f"array name {_INFO_KEY!r} is reserved")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        np.savez(f, **arrays, **{_INFO_KEY: np.array(json.dumps(dict(info), default=_json_scalar))})


def read_log(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != _INFO_KEY}
        info = json.loads(str(data[_INFO_KEY]))
    return arrays, info


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")

"""Replay consumer: a causal filter with state and a ring buffer feeding one or more decision heads. Ticks are
data-driven (every `step_samples` once a window is full); probes are extra decisions at given end samples, used by
the fast mode to check equivalence with the offline windows."""

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mi_latency.preprocessing import StreamingBandpass
from mi_latency.replay.buffer import RingBuffer

TICK, PROBE = "tick", "probe"
PIPELINE_STAGES = ("t_filtered", "t_window", "t_decide_start", "t_decide_end")


@dataclass(frozen=True)
class DecisionHead:
    """One decoder x window on the stream: decides every `step_samples` once `window_samples` are buffered."""

    name: str
    decide: Callable[[np.ndarray], Any]
    window_samples: int
    step_samples: int
    commands: Mapping[Any, str]

    def __post_init__(self) -> None:
        if self.window_samples < 1 or self.step_samples < 1:
            raise ValueError(f"{self.name}: need window_samples >= 1 and step_samples >= 1, "
                             f"got {self.window_samples} and {self.step_samples}")
        if not self.commands:
            raise ValueError(f"{self.name}: empty command table")

    def ticks_at(self, n_received: int) -> bool:
            return n_received >= self.window_samples and n_received % self.step_samples == 0

    def command(self, label: Any) -> str:
        if label not in self.commands:
            raise ValueError(f"{self.name}: no command for label {label!r}; table: {sorted(map(str, self.commands))}")
        return self.commands[label]


@dataclass(frozen=True)
class Decision:
    """One decision of one head; `end_sample` is the 0-based index of the window's last sample in the run."""

    head: str
    kind: str
    end_sample: int
    label: Any
    command: str
    times: dict[str, float] = field(default_factory=dict)
    window: np.ndarray | None = None  # kept for probes only


class Replay:
    """Filter -> ring buffer -> heads, one run at a time; `start_run()` resets the filter and the buffer so every
    run is filtered exactly as offline."""

    def __init__(self, sos: np.ndarray, n_channels: int, capacity: int, heads: Sequence[DecisionHead],
                 clock: Callable[[], float] = time.perf_counter):
        if not heads:
            raise ValueError("no decision heads")
        if len({head.name for head in heads}) != len(heads):
            raise ValueError("decision heads must have distinct names")
        if (longest := max(head.window_samples for head in heads)) > capacity:
            raise ValueError(f"buffer capacity {capacity} is shorter than the longest window ({longest} samples)")
        self.filter = StreamingBandpass(sos)
        self.buffer = RingBuffer(n_channels, capacity)
        self.heads = list(heads)
        self.clock = clock
        self._probes: dict[str, set[int]] = {head.name: set() for head in heads}
        self._started = False

    @property
    def n_received(self) -> int:
        return self.buffer.n_received

    def start_run(self, probe_end_samples: Mapping[str, Iterable[int]] | None = None) -> None:
        """Reset filter and buffer; `probe_end_samples` maps head name -> end samples of extra decisions."""
        self.filter.reset()
        self.buffer.reset()
        self._probes = {head.name: set() for head in self.heads}
        for name, ends in (probe_end_samples or {}).items():
            head = self._head(name)
            ends = {int(e) for e in ends}
            if ends and min(ends) < head.window_samples - 1:
                raise ValueError(f"{name}: a probe ends at sample {min(ends)}, before a full window of "
                                 f"{head.window_samples} samples is buffered")
            self._probes[name] = ends
        self._started = True

    def _head(self, name: str) -> DecisionHead:
        for head in self.heads:
            if head.name == name:
                return head
        raise KeyError(f"no decision head called {name!r}")

    def push(self, chunk: np.ndarray, stamps: Mapping[str, float] | None = None) -> list[Decision]:
        """Filter and buffer `chunk` (channels x samples); return the decisions it triggers in sample and head order.
        `stamps` are the caller's stage times for this chunk, copied into each decision."""
        if not self._started:
            raise RuntimeError("call start_run() before pushing samples")
        filtered = self.filter.process(chunk)
        t_filtered = self.clock()
        decisions: list[Decision] = []
        for j in range(filtered.shape[1]):
            self.buffer.append(filtered[:, j:j + 1])
            n = self.buffer.n_received
            for head in self.heads:
                kinds = ([TICK] if head.ticks_at(n) else []) + ([PROBE] if n - 1 in self._probes[head.name] else [])
                for kind in kinds:
                    decisions.append(self._decide(head, kind, n - 1, dict(stamps or {}) | {"t_filtered": t_filtered}))
        return decisions

    def _decide(self, head: DecisionHead, kind: str, end_sample: int, times: dict[str, float]) -> Decision:
        window = self.buffer.last(head.window_samples)
        times["t_window"] = self.clock()
        times["t_decide_start"] = self.clock()
        label = head.decide(window)
        times["t_decide_end"] = self.clock()
        return Decision(head=head.name, kind=kind, end_sample=end_sample, label=label, command=head.command(label),
                        times=times, window=window if kind == PROBE else None)


def window_end_samples(onsets: np.ndarray, start_offset_samples: int, window_samples: int) -> np.ndarray:
    """Index of the last sample of each offline window (starting `start_offset_samples` after an onset)."""
    return np.asarray(onsets, dtype=int) + start_offset_samples + window_samples - 1

"""Ring buffer of the last `capacity` samples of a multichannel stream."""

import numpy as np


class RingBuffer:
    """Channels x `capacity` samples. `n_received` counts samples since `reset()`, i.e. the index of the next one."""

    def __init__(self, n_channels: int, capacity: int, dtype: type = np.float64):
        if n_channels < 1 or capacity < 1:
            raise ValueError(f"need n_channels >= 1 and capacity >= 1, got {n_channels} and {capacity}")
        self.capacity = capacity
        self._data = np.empty((n_channels, capacity), dtype=dtype)
        self._end = 0  # position after the last written sample, modulo capacity
        self.n_received = 0

    @property
    def n_channels(self) -> int:
        return self._data.shape[0]

    def reset(self) -> None:
        self._end = 0
        self.n_received = 0

    def append(self, chunk: np.ndarray) -> None:
        if chunk.ndim != 2 or chunk.shape[0] != self.n_channels:
            raise ValueError(f"chunk must be {self.n_channels} channels x samples, got shape {chunk.shape}")
        n = chunk.shape[1]
        if n > self.capacity:
            raise ValueError(f"chunk of {n} samples exceeds the buffer capacity {self.capacity}")
        first = min(n, self.capacity - self._end)
        self._data[:, self._end:self._end + first] = chunk[:, :first]
        self._data[:, :n - first] = chunk[:, first:]
        self._end = (self._end + n) % self.capacity
        self.n_received += n

    def last(self, n: int) -> np.ndarray:
        """Copy of the last `n` samples in order, channels x n."""
        if n < 1 or n > self.capacity:
            raise ValueError(f"need 1 <= n <= capacity {self.capacity}, got {n}")
        if n > self.n_received:
            raise ValueError(f"only {self.n_received} samples buffered, {n} requested")
        start = (self._end - n) % self.capacity
        if start < self._end or self._end == 0:
            stop = self._end if self._end else self.capacity
            return self._data[:, start:stop].copy()
        return np.concatenate([self._data[:, start:], self._data[:, :self._end]], axis=1)

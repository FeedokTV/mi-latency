"""Tests for the replay ring buffer."""

import numpy as np
import pytest

from mi_latency.replay.buffer import RingBuffer

N_CHANNELS, CAPACITY = 3, 10


def stream(n_samples: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((N_CHANNELS, n_samples))


def chunks(data: np.ndarray, sizes: list[int]):
    start = 0
    for size in sizes:
        yield data[:, start:start + size]
        start += size
    assert start == data.shape[1]


@pytest.mark.parametrize("sizes", [[1] * 23, [10, 10, 3], [7, 8, 8], [3, 1, 4, 1, 5, 9]])
def test_last_equals_the_tail_of_the_input_through_wraparound(sizes):
    data = stream(sum(sizes))
    buffer = RingBuffer(N_CHANNELS, CAPACITY)
    for chunk in chunks(data, sizes):
        buffer.append(chunk)
        for n in range(1, min(CAPACITY, buffer.n_received) + 1):
            np.testing.assert_array_equal(buffer.last(n), data[:, buffer.n_received - n:buffer.n_received])
    assert buffer.n_received == sum(sizes)


def test_whole_capacity_before_any_wraparound():
    data = stream(CAPACITY)
    buffer = RingBuffer(N_CHANNELS, CAPACITY)
    buffer.append(data)
    np.testing.assert_array_equal(buffer.last(CAPACITY), data)
    np.testing.assert_array_equal(buffer.last(1), data[:, -1:])


def test_exactly_wrapped_to_the_start():
    # after 2 x capacity samples the write position is back at 0: the whole buffer is the last capacity samples
    data = stream(2 * CAPACITY)
    buffer = RingBuffer(N_CHANNELS, CAPACITY)
    for chunk in chunks(data, [4, 6, 10]):
        buffer.append(chunk)
    np.testing.assert_array_equal(buffer.last(CAPACITY), data[:, CAPACITY:])
    np.testing.assert_array_equal(buffer.last(3), data[:, -3:])


def test_returned_window_is_a_copy():
    buffer = RingBuffer(N_CHANNELS, CAPACITY)
    buffer.append(stream(CAPACITY))
    window = buffer.last(4)
    window[:] = 0.0
    assert not np.any(buffer.last(4) == 0.0)


def test_too_few_samples_refused():
    buffer = RingBuffer(N_CHANNELS, CAPACITY)
    with pytest.raises(ValueError, match="only 0 samples buffered"):
        buffer.last(1)
    buffer.append(stream(3))
    with pytest.raises(ValueError, match="only 3 samples buffered, 4 requested"):
        buffer.last(4)
    np.testing.assert_array_equal(buffer.last(3).shape, (N_CHANNELS, 3))


@pytest.mark.parametrize("n", [0, -1, CAPACITY + 1])
def test_window_size_outside_the_capacity_refused(n):
    buffer = RingBuffer(N_CHANNELS, CAPACITY)
    buffer.append(stream(CAPACITY))
    with pytest.raises(ValueError, match="need 1 <= n <= capacity"):
        buffer.last(n)


@pytest.mark.parametrize("shape", [(N_CHANNELS + 1, 2), (N_CHANNELS,), (N_CHANNELS, 2, 1)])
def test_channel_mismatch_refused(shape):
    buffer = RingBuffer(N_CHANNELS, CAPACITY)
    with pytest.raises(ValueError, match="channels x samples"):
        buffer.append(np.zeros(shape))
    assert buffer.n_received == 0


def test_chunk_longer_than_the_buffer_refused():
    buffer = RingBuffer(N_CHANNELS, CAPACITY)
    with pytest.raises(ValueError, match="exceeds the buffer capacity"):
        buffer.append(stream(CAPACITY + 1))
    assert buffer.n_received == 0


def test_empty_chunk_changes_nothing():
    buffer = RingBuffer(N_CHANNELS, CAPACITY)
    data = stream(5)
    buffer.append(data)
    buffer.append(np.zeros((N_CHANNELS, 0)))
    assert buffer.n_received == 5
    np.testing.assert_array_equal(buffer.last(5), data)


def test_reset_starts_a_new_run():
    buffer = RingBuffer(N_CHANNELS, CAPACITY)
    buffer.append(stream(CAPACITY, seed=1))
    buffer.reset()
    assert buffer.n_received == 0
    with pytest.raises(ValueError, match="only 0 samples buffered"):
        buffer.last(1)
    data = stream(4, seed=2)
    buffer.append(data)
    np.testing.assert_array_equal(buffer.last(4), data)


@pytest.mark.parametrize("n_channels, capacity", [(0, 5), (3, 0), (-1, 5)])
def test_bad_sizes_refused(n_channels, capacity):
    with pytest.raises(ValueError, match="need n_channels >= 1 and capacity >= 1"):
        RingBuffer(n_channels, capacity)


def test_dtype_kept():
    buffer = RingBuffer(N_CHANNELS, CAPACITY, dtype=np.float32)
    buffer.append(stream(4).astype(np.float32))
    assert buffer.last(2).dtype == np.float32

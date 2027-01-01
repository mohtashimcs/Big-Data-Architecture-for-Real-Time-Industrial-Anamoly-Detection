"""Load-adaptive micro-batching runtime.

The consumer takes everything that is waiting, up to `max_batch`. At low load
batches have one sample and latency is minimal; as load rises batches grow and
the cost per sample falls, so throughput adapts without tuning or a flush
timer. The buffer is bounded and counts what it refuses.
"""
from __future__ import annotations

import threading
import time
import zlib
from typing import Callable, Optional

import numpy as np

from sace.engine import SACE


def shard_of(asset_id: str, n_shards: int) -> int:
    """Stable asset-to-worker routing. State is per asset, so shards never talk."""
    return zlib.crc32(asset_id.encode("utf-8")) % n_shards


class RingBuffer:
    """Bounded multi-producer FIFO of (timestamp, slot, sample, context) rows."""

    def __init__(self, capacity: int, n_channels: int, n_context: int = 0) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._cols = (np.empty(capacity), np.empty(capacity, np.int64),
                      np.empty((capacity, n_channels)), np.empty((capacity, n_context)))
        self.capacity, self._head, self._size, self.dropped = capacity, 0, 0, 0
        self._cv = threading.Condition()
        self._closed = False

    def push(self, ts, slots, x, context=None) -> int:
        """Append rows; rows that do not fit are dropped and counted. Returns rows accepted."""
        slots = np.atleast_1d(slots)
        b = len(slots)
        row = (np.broadcast_to(ts, b), slots, np.reshape(x, (b, -1)),
               np.zeros((b, 0)) if context is None else np.reshape(context, (b, -1)))
        with self._cv:
            take = min(b, self.capacity - self._size)
            at = (self._head + self._size + np.arange(take)) % self.capacity
            for col, val in zip(self._cols, row):
                col[at] = val[:take]
            self._size += take
            self.dropped += b - take
            self._cv.notify()
        return take

    def pop(self, max_rows: int, timeout: float = 0.1):
        """Return up to max_rows rows, or None on timeout or once closed and empty."""
        with self._cv:
            if self._size == 0 and not self._closed:
                self._cv.wait(timeout)
            if self._size == 0:
                return None
            take = min(max_rows, self._size)
            at = (self._head + np.arange(take)) % self.capacity
            out = tuple(col[at] for col in self._cols)
            self._head, self._size = (self._head + take) % self.capacity, self._size - take
            return out

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    @property
    def finished(self) -> bool:
        with self._cv:
            return self._closed and self._size == 0


class MicroBatchRuntime:
    """Drains a RingBuffer through a SACE engine, preserving per-asset order."""

    def __init__(self, engine: SACE, buffer: RingBuffer, max_batch: int = 4096,
                 on_result: Optional[Callable] = None) -> None:
        self.engine, self.buffer, self.max_batch, self.on_result = engine, buffer, max_batch, on_result
        self.processed, self.alarms = 0, 0
        self.latencies_s: list[np.ndarray] = []  # source timestamp -> decision, queueing included
        self.batch_sizes: list[int] = []

    def process(self, ts, slots, x, c) -> None:
        # update() needs distinct assets: split repeats into rounds, in arrival order.
        order = np.argsort(slots, kind="stable")
        s = slots[order]
        starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        nth = np.empty(len(s), np.int64)
        nth[order] = np.arange(len(s)) - np.repeat(starts, np.diff(np.r_[starts, len(s)]))
        for k in range(int(nth.max()) + 1):
            i = np.flatnonzero(nth == k)
            res = self.engine.update(slots[i], x[i], c[i] if c.shape[1] else None)
            self.alarms += int(res.alarm.sum())
            self.latencies_s.append(time.perf_counter() - ts[i])
            if self.on_result is not None:
                self.on_result(slots[i], ts[i], res)
        self.processed += len(slots)
        self.batch_sizes.append(len(slots))

    def run(self) -> None:
        """Process until the buffer is closed and drained."""
        while not self.buffer.finished:
            rows = self.buffer.pop(self.max_batch)
            if rows is not None:
                self.process(*rows)

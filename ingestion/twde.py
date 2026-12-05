"""Threat-Weighted Dynamic Eviction overload buffer (research doc, Section 7.1.3).

Priority of pending entry ``e`` at time ``t``::

    P(e, t) = alpha * y_e + beta * exp(-(t - t_e) / tau) - gamma * (s_e / s_max)
    alpha + beta + gamma = 1

Insert is O(1) with free space and O(k) otherwise: instead of a global priority
queue, ``k`` occupied slots are sampled, consumed (DISPATCHED) slots are freed
first, and the lowest-priority candidate is evicted only if the newcomer outranks it.
Memory is bounded: never more than ``capacity`` entries.

**Functional reference, not a lock-free implementation.** Slots are guarded by a
lock; a truly lock-free buffer needs native code. Latency measured here is that of
this Python reference and must be labelled as such.

FIFO, LRU and random baselines share the interface for experiment E4.
"""

from __future__ import annotations

import math
import random
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Protocol

# Calibrated on the training split of the overload traces (benchmarks/e4_overload.py)
# and fixed before testing.
DEFAULT_ALPHA = 0.5
DEFAULT_BETA = 0.3
DEFAULT_GAMMA = 0.2
DEFAULT_TAU_S = 0.05
DEFAULT_SAMPLE_K = 8
DEFAULT_S_MAX = 65_536
MISSING_SCORE_PRIOR = 0.5


@dataclass
class Entry:
    key: Any
    score: float | None
    arrival: float
    size: int
    payload: Any = None


class OverloadBuffer(Protocol):
    name: str

    def insert(self, entry: Entry, now: float) -> bool: ...

    def pop(self) -> Entry | None: ...

    def __len__(self) -> int: ...


@dataclass
class BufferMetrics:
    inserted: int = 0
    evicted: int = 0
    rejected: int = 0
    evicted_high_threat: int = 0
    rejected_high_threat: int = 0

    def record_loss(self, kind: str, score: float | None, theta: float) -> None:
        high = score is not None and score >= theta
        if kind == "evicted":
            self.evicted += 1
            self.evicted_high_threat += high
        else:
            self.rejected += 1
            self.rejected_high_threat += high


class TWDEBuffer:
    """Bounded buffer keeping the entries most valuable for security analysis."""

    name = "twde"

    def __init__(
        self,
        capacity: int = 1024,
        *,
        alpha: float = DEFAULT_ALPHA,
        beta: float = DEFAULT_BETA,
        gamma: float = DEFAULT_GAMMA,
        tau: float = DEFAULT_TAU_S,
        s_max: int = DEFAULT_S_MAX,
        k: int = DEFAULT_SAMPLE_K,
        theta: float = 0.8,
        score_prior: float = MISSING_SCORE_PRIOR,
        seed: int | None = None,
    ) -> None:
        if capacity < 1 or k < 1 or tau <= 0 or s_max <= 0:
            raise ValueError("capacity, k, tau and s_max must be positive")
        if not math.isclose(alpha + beta + gamma, 1.0, abs_tol=1e-9) or min(alpha, beta, gamma) < 0:
            raise ValueError("alpha, beta and gamma must be non-negative and sum to 1")
        self.capacity = capacity
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.tau, self.s_max, self.k, self.theta = tau, s_max, k, theta
        self.score_prior = score_prior
        self.metrics = BufferMetrics()
        self._slots: list[Entry | None] = [None] * capacity
        self._free = list(range(capacity - 1, -1, -1))
        self._occupied: list[int] = []
        self._where: list[int] = [-1] * capacity  # slot -> index in _occupied
        self._order: OrderedDict[int, None] = OrderedDict()  # arrival order for consumers
        self._dispatched: list[int] = []
        self._rng = random.Random(seed)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._occupied)

    @property
    def pending(self) -> int:
        """Entries not yet handed to a consumer; consumed slots are reused on demand."""
        return len(self._order)

    def priority(self, entry: Entry, now: float) -> float:
        score = entry.score if entry.score is not None else self.score_prior
        freshness = math.exp(-(now - entry.arrival) / self.tau)
        return self.alpha * score + self.beta * freshness - self.gamma * (entry.size / self.s_max)

    def insert(self, entry: Entry, now: float) -> bool:
        """Insert; returns False when the new entry itself is not admitted."""
        with self._lock:
            if self._free:
                self._place(entry)
                return True
            if self._dispatched:  # already consumed: free first
                self._release(self._dispatched.pop())
                self._place(entry)
                return True
            candidates = {
                self._occupied[self._rng.randrange(len(self._occupied))] for _ in range(self.k)
            }
            victim = min(candidates, key=lambda slot: self.priority(self._slots[slot], now))
            evicted = self._slots[victim]
            if self.priority(entry, now) > self.priority(evicted, now):
                self.metrics.record_loss("evicted", evicted.score, self.theta)
                self._release(victim)
                self._place(entry)
                return True
            self.metrics.record_loss("rejected", entry.score, self.theta)
            return False

    def pop(self) -> Entry | None:
        """Hand the oldest pending entry to a consumer; its slot becomes DISPATCHED."""
        with self._lock:
            if not self._order:
                return None
            slot, _ = self._order.popitem(last=False)
            self._dispatched.append(slot)
            return self._slots[slot]

    def _place(self, entry: Entry) -> None:
        slot = self._free.pop()
        self._slots[slot] = entry
        self._where[slot] = len(self._occupied)
        self._occupied.append(slot)
        self._order[slot] = None
        self.metrics.inserted += 1

    def _release(self, slot: int) -> None:
        index = self._where[slot]
        last = self._occupied[-1]
        self._occupied[index] = last
        self._where[last] = index
        self._occupied.pop()
        self._where[slot] = -1
        self._slots[slot] = None
        self._order.pop(slot, None)
        self._free.append(slot)


class _BaselineBuffer:
    """Shared bookkeeping of the comparison policies: they ignore threat scores."""

    name = "baseline"

    def __init__(self, capacity: int = 1024, *, theta: float = 0.8, seed: int | None = None) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.theta = theta
        self.metrics = BufferMetrics()
        self._entries: OrderedDict[int, Entry] = OrderedDict()
        self._next = 0
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._entries)

    def _victim(self) -> int:
        raise NotImplementedError

    def insert(self, entry: Entry, now: float) -> bool:
        if len(self._entries) >= self.capacity:
            victim = self._victim()
            evicted = self._entries.pop(victim)
            self.metrics.record_loss("evicted", evicted.score, self.theta)
        self._entries[self._next] = entry
        self._next += 1
        self.metrics.inserted += 1
        return True

    def pop(self) -> Entry | None:
        if not self._entries:
            return None
        _, entry = self._entries.popitem(last=False)
        return entry


class FIFOBuffer(_BaselineBuffer):
    """Drops the oldest entry."""

    name = "fifo"

    def _victim(self) -> int:
        return next(iter(self._entries))


class LRUBuffer(_BaselineBuffer):
    """Drops the least recently touched entry; a duplicate key touches its entry."""

    name = "lru"

    def __init__(self, capacity: int = 1024, *, theta: float = 0.8, seed: int | None = None) -> None:
        super().__init__(capacity, theta=theta, seed=seed)
        self._touched: OrderedDict[int, None] = OrderedDict()
        self._by_key: dict[Any, int] = {}

    def _victim(self) -> int:
        victim, _ = self._touched.popitem(last=False)
        key = self._entries[victim].key
        if self._by_key.get(key) == victim:
            del self._by_key[key]
        return victim

    def insert(self, entry: Entry, now: float) -> bool:
        known = self._by_key.get(entry.key)
        if known is not None and known in self._touched:
            self._touched.move_to_end(known)
        admitted = super().insert(entry, now)
        slot = self._next - 1
        self._touched[slot] = None
        self._by_key.setdefault(entry.key, slot)
        return admitted

    def pop(self) -> Entry | None:
        if not self._entries:
            return None
        slot, entry = self._entries.popitem(last=False)
        self._touched.pop(slot, None)
        if self._by_key.get(entry.key) == slot:
            del self._by_key[entry.key]
        return entry


class RandomBuffer(_BaselineBuffer):
    """Drops a uniformly random entry."""

    name = "random"

    def _victim(self) -> int:
        keys = list(self._entries)
        return keys[self._rng.randrange(len(keys))]

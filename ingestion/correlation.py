"""Time-bounded score correlation (research doc, Section 7.1.2).

The request and the AI score arrive on independent channels, in either order. State
lives in a fixed-size open-addressing table keyed by the 64-bit ``event_id``, so
memory is bounded no matter how many ids an attacker invents. If no score has joined
by ``T`` the record is ``MISSING``; a score after ``T`` is recorded with its lateness
for analysis but can never trigger an override.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class ScoreStatus(str, Enum):
    PRESENT = "PRESENT"
    MISSING = "MISSING"
    LATE = "LATE"


class DeliveryOutcome(str, Enum):
    JOINED = "JOINED"  # within the window, or before the request arrived
    LATE = "LATE"  # the window of this event has closed
    TABLE_FULL = "TABLE_FULL"


@dataclass
class _Slot:
    event_id: int = 0
    used: bool = False
    score: float | None = None
    opened_ns: int = 0
    closed: bool = False
    expires_ns: int = 0
    ready: threading.Event = field(default_factory=threading.Event)


class ScoreCorrelator:
    def __init__(self, capacity: int = 4096, window_ms: float = 2.0, late_log_size: int = 1024) -> None:
        if capacity < 2 or capacity & (capacity - 1):
            raise ValueError("capacity must be a power of two")
        if window_ms <= 0:
            raise ValueError("window_ms must be positive")
        self.capacity = capacity
        self.window_ns = int(window_ms * 1_000_000)
        self._mask = capacity - 1
        self._slots = [_Slot() for _ in range(capacity)]
        self._lock = threading.Lock()
        self.late_scores: deque[tuple[int, float]] = deque(maxlen=late_log_size)
        self.present = self.missing = self.late = self.table_full = 0

    def _find(self, event_id: int, now: int) -> _Slot | None:
        """The event's slot, or a reusable one; ``None`` if the probe finds neither."""
        index = (event_id * 11400714819323198485 >> 40) & self._mask  # Fibonacci hashing
        reusable: _Slot | None = None
        for _ in range(min(self.capacity, 64)):
            slot = self._slots[index]
            if slot.used and slot.event_id == event_id:
                return slot
            if not slot.used or (slot.expires_ns <= now and reusable is None):
                reusable = reusable or slot
                if not slot.used:
                    break
            index = (index + 1) & self._mask
        return reusable

    def _claim(self, slot: _Slot, event_id: int, now: int) -> None:
        slot.event_id = event_id
        slot.used = True
        slot.score = None
        slot.opened_ns = now
        slot.closed = False
        # Kept past T so a late score is recognised as late rather than as an early one.
        slot.expires_ns = now + self.window_ns * 8 + 5_000_000_000
        slot.ready.clear()

    def open(self, event_id: int) -> _Slot | None:
        """Start the window for a request; a score that came first is already joined."""
        now = time.monotonic_ns()
        with self._lock:
            slot = self._find(event_id, now)
            if slot is None:
                self.table_full += 1
                return None
            if not (slot.used and slot.event_id == event_id):
                self._claim(slot, event_id, now)
            slot.opened_ns = now
            return slot

    def deliver(self, event_id: int, score: float) -> DeliveryOutcome:
        """Join a score arriving on the AI channel."""
        now = time.monotonic_ns()
        with self._lock:
            slot = self._find(event_id, now)
            if slot is None:
                self.table_full += 1
                return DeliveryOutcome.TABLE_FULL
            if slot.used and slot.event_id == event_id:
                if slot.closed:
                    self.late += 1
                    self.late_scores.append((event_id, (now - slot.opened_ns) / 1e6))
                    return DeliveryOutcome.LATE
            else:
                self._claim(slot, event_id, now)
            slot.score = score
            slot.ready.set()
            return DeliveryOutcome.JOINED

    def await_score(self, slot: _Slot | None, started_ns: int) -> tuple[ScoreStatus, float | None]:
        """Wait until the score joins or ``T`` after ``started_ns``, then close the window."""
        if slot is None:
            return ScoreStatus.MISSING, None
        remaining_ns = started_ns + self.window_ns - time.monotonic_ns()
        if slot.score is None and remaining_ns > 0:
            slot.ready.wait(remaining_ns / 1e9)
        with self._lock:
            slot.closed = True
            score = slot.score
            if score is None:
                self.missing += 1
                return ScoreStatus.MISSING, None
            self.present += 1
            return ScoreStatus.PRESENT, score

    def fusion_success_rate(self) -> float | None:
        total = self.present + self.missing
        return self.present / total if total else None

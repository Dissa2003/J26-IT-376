"""C1 pipeline: capture, score correlation, masking, rate features, typed record.

Budgets (research doc, Table 2, p99): capture 0.10 ms, parse and mask 0.40 ms, rate
features 0.10 ms, serialize and publish 0.30 ms; 1.0 ms in total excluding the wait
for the AI score. Every stage is timed with ``time.monotonic_ns``.

C1 only fuses and publishes: it makes no allow/block decision. Masking starts
speculatively, before the score arrives, and the record completes when the score
joins or the window ``T`` closes.
"""

from __future__ import annotations

import json
import logging
import math
import re
import secrets
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote_plus

from shared_contracts.unified_context import (
    MaskedField,
    SessionEvent,
    Structure,
    UnifiedContext,
)

from .correlation import DeliveryOutcome, ScoreCorrelator, ScoreStatus
from .feature_schema import ATTACK_SIGNATURES
from .secure_mask import (
    BufferPoolExhausted,
    MalformedBodyError,
    MaskResult,
    PayloadTooLarge,
    SecureBufferPool,
    mask_json_in_place,
)
from .twde import Entry, TWDEBuffer
from .unified_context_proto import to_protobuf

log = logging.getLogger("ingestion.context_v2")

STAGES = ("capture", "parse_mask", "rate_features", "serialize_publish", "score_wait")
ALL_STAGES = (*STAGES, "total_excl_wait")
_NUMERIC_SEGMENT = re.compile(r"^\d+$")
_UUID_SEGMENT = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}
CALIBRATION_FILE = Path(__file__).with_name("feature_calibration.json")


def route_template(path: str) -> str:
    """Collapse identifiers so a route has bounded cardinality: /orders/123 -> /orders/{id}."""
    bare = path.split("?", 1)[0]
    segments = [
        "{id}" if _NUMERIC_SEGMENT.match(s) or _UUID_SEGMENT.match(s) else s
        for s in bare.split("/")
    ]
    return "/".join(segments) or "/"


_SUSPICIOUS = re.compile(r"""['"<>;=()`|$\\%]|--|/\*""")


# Inline comments split keywords to dodge signatures; legitimate fields do not contain them.
_INLINE_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


def payload_signals(path: str, masked_body: Any) -> tuple[int, int]:
    """Attack signatures and injection metacharacters in the query values and body strings.

    Masking leaves attack syntax visible on purpose, so this sees what an application
    would. Signatures name known attack forms and are easy to evade one by one; the
    metacharacter count is the generic signal, since an injection needs syntax. Neither
    is a proof of safety: what they miss is what the attack bypass rate measures.
    """
    texts: list[str] = []
    if "?" in path:
        query = path.split("?", 1)[1]
        # Raw values too, so percent-encoding counts as the evasion it usually is.
        for pair in query.split("&"):
            raw = pair.split("=", 1)[-1]
            texts.append(raw)
            decoded = unquote_plus(raw)
            if decoded != raw:
                texts.append(decoded)

    def visit(value: Any) -> None:
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                texts.append(key)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(masked_body)
    signatures = sum(1 for text in texts for pattern in ATTACK_SIGNATURES.values() if pattern.search(text))
    signatures += sum(1 for text in texts if _INLINE_COMMENT.search(text))
    return signatures, sum(len(_SUSPICIOUS.findall(text)) for text in texts)


class SlidingRateCounters:
    """Per-key sliding one-second counters in fixed memory (10 x 100 ms buckets).

    The key table is LRU-bounded, so high-cardinality subjects cannot grow memory.
    """

    BUCKETS = 10
    BUCKET_NS = 100_000_000

    def __init__(self, max_keys: int = 65_536) -> None:
        self.max_keys = max_keys
        self._keys: OrderedDict[str, tuple[list[int], list[int]]] = OrderedDict()
        self._lock = threading.Lock()

    def hit(self, key: str, now_ns: int | None = None) -> int:
        """Count one request and return the requests in the last second, this one included."""
        now = time.monotonic_ns() if now_ns is None else now_ns
        epoch = now // self.BUCKET_NS
        slot = epoch % self.BUCKETS
        with self._lock:
            entry = self._keys.get(key)
            if entry is None:
                entry = ([0] * self.BUCKETS, [-1] * self.BUCKETS)
                self._keys[key] = entry
                if len(self._keys) > self.max_keys:
                    self._keys.popitem(last=False)
            else:
                self._keys.move_to_end(key)
            counts, epochs = entry
            if epochs[slot] != epoch:
                epochs[slot] = epoch
                counts[slot] = 0
            counts[slot] += 1
            return sum(c for c, e in zip(counts, epochs) if epoch - e < self.BUCKETS)


class SessionHistory:
    """Bounded per-session history for LTLf rules; only allowed requests are recorded."""

    def __init__(self, window: int = 256, max_sessions: int = 65_536) -> None:
        self.window = window
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, deque[SessionEvent]] = OrderedDict()
        self._lock = threading.Lock()

    def recent(self, session: str | None) -> list[SessionEvent]:
        """Most recent first."""
        if not session:
            return []
        with self._lock:
            events = self._sessions.get(session)
            return list(reversed(events)) if events else []

    def record(self, session: str, event: SessionEvent) -> None:
        with self._lock:
            events = self._sessions.get(session)
            if events is None:
                events = deque(maxlen=self.window)
                self._sessions[session] = events
                if len(self._sessions) > self.max_sessions:
                    self._sessions.popitem(last=False)
            else:
                self._sessions.move_to_end(session)
            events.append(event)


@dataclass(frozen=True)
class FeatureStat:
    mean: float = 0.0
    std: float = 1.0

    def z(self, value: float) -> float:
        return (value - self.mean) / self.std if self.std > 0 else 0.0


FEATURE_NAMES = (
    "ai_score",
    "log_subtotal_amount",
    "tax_ratio",
    "discount_rate",
    "item_count",
    "log_principal_rate_rps",
    "log_endpoint_rate_rps",
    "log_body_bytes",
    "max_depth",
)


class FeatureDictionary:
    """Dense feature vector for C3's model (research doc, Table 3)."""

    def __init__(self, stats: Mapping[str, FeatureStat] | None = None, version: int = 2) -> None:
        self.stats = dict(stats or {})
        self.version = version

    @classmethod
    def load(cls, path: Path = CALIBRATION_FILE) -> "FeatureDictionary":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls({k: FeatureStat(**v) for k, v in data["stats"].items()}, data.get("version", 2))

    def _z(self, name: str, value: float) -> float:
        return self.stats.get(name, FeatureStat()).z(value)

    def raw(self, fields: Mapping[str, float], principal_rate: int, endpoint_rate: int,
            body_bytes: int, max_depth: int) -> dict[str, float]:
        return {
            "log_subtotal_amount": math.log(max(fields.get("subtotal_amount", 0.0), 0.0) + 1),
            "item_count": fields.get("item_count", 0.0),
            "log_principal_rate_rps": math.log(principal_rate + 1),
            "log_endpoint_rate_rps": math.log(endpoint_rate + 1),
            "log_body_bytes": math.log(max(body_bytes, 1)),
            "max_depth": float(max_depth),
        }

    def build(self, ai_score: float | None, fields: Mapping[str, float], principal_rate: int,
              endpoint_rate: int, body_bytes: int, max_depth: int) -> list[float]:
        raw = self.raw(fields, principal_rate, endpoint_rate, body_bytes, max_depth)
        subtotal = fields.get("subtotal_amount", 0.0)
        tax_ratio = fields.get("tax_amount", 0.0) / subtotal if subtotal > 0 else 0.0
        return [
            -1.0 if ai_score is None else ai_score,
            self._z("log_subtotal_amount", raw["log_subtotal_amount"]),
            min(1.0, max(0.0, tax_ratio)),
            min(1.0, max(0.0, fields.get("discount_rate", 0.0))),
            self._z("item_count", raw["item_count"]),
            self._z("log_principal_rate_rps", raw["log_principal_rate_rps"]),
            self._z("log_endpoint_rate_rps", raw["log_endpoint_rate_rps"]),
            self._z("log_body_bytes", raw["log_body_bytes"]),
            self._z("max_depth", raw["max_depth"]),
        ]


@dataclass
class CaptureRequest:
    method: str
    path: str
    body: bytes | bytearray | memoryview = b""
    content_type: str = "application/json"
    claims: Mapping[str, Any] = field(default_factory=dict)
    auth_valid: bool = False
    event_id: int | None = None
    session_id: str | None = None


@dataclass
class CaptureResult:
    context: UnifiedContext
    protobuf: bytes
    timings_ns: dict[str, int]


class StageMetrics:
    def __init__(self, window: int = 8192) -> None:
        self._samples = {stage: deque(maxlen=window) for stage in ALL_STAGES}
        self._lock = threading.Lock()

    def record(self, timings_ns: Mapping[str, int]) -> None:
        with self._lock:
            for stage, value in timings_ns.items():
                self._samples[stage].append(value)

    def snapshot(self) -> dict[str, dict[str, float] | None]:
        with self._lock:
            copies = {stage: sorted(values) for stage, values in self._samples.items()}
        result: dict[str, dict[str, float] | None] = {}
        for stage, values in copies.items():
            if not values:
                result[stage] = None
                continue
            pick = lambda q: values[min(len(values) - 1, int(q * len(values)))] / 1e6  # noqa: E731
            result[stage] = {"n": len(values), "p50_ms": pick(0.5), "p95_ms": pick(0.95), "p99_ms": pick(0.99)}
        return result


class ContextPipelineV2:
    def __init__(
        self,
        *,
        fusion_window_ms: float = 2.0,
        pool: SecureBufferPool | None = None,
        correlator: ScoreCorrelator | None = None,
        rates: SlidingRateCounters | None = None,
        history: SessionHistory | None = None,
        buffer: TWDEBuffer | None = None,
        dictionary: FeatureDictionary | None = None,
        publisher: Callable[[UnifiedContext, bytes], None] | None = None,
        drain: bool = True,
    ) -> None:
        self.pool = pool or SecureBufferPool()
        self.correlator = correlator or ScoreCorrelator(window_ms=fusion_window_ms)
        self.rates = rates or SlidingRateCounters()
        self.history = history or SessionHistory()
        self.buffer = TWDEBuffer() if buffer is None else buffer
        self.dictionary = dictionary or FeatureDictionary.load()
        self.publisher = publisher
        self.metrics = StageMetrics()
        self.requests = 0
        self.parse_errors = 0
        self.masked_leaves = 0
        self._wake = threading.Event()
        if drain:
            threading.Thread(target=self._drain, name="c1-shadow-drain", daemon=True).start()

    def _drain(self) -> None:
        """The buffer's consumer: hands records to the shadow path, off the request path."""
        while True:
            self._wake.wait()
            self._wake.clear()
            while (entry := self.buffer.pop()) is not None:
                if self.publisher is None:
                    continue
                context, wire = entry.payload
                try:
                    self.publisher(context, wire)
                except Exception:  # the shadow path must never affect the request
                    log.exception("Publishing context %s failed", context.event_id)

    @staticmethod
    def new_event_id() -> int:
        return secrets.randbits(64)

    def deliver_score(self, event_id: int, score: float) -> DeliveryOutcome:
        return self.correlator.deliver(event_id, score)

    def commit(self, session_id: str, route: str, method: str) -> None:
        """Record an allowed request in its session's history."""
        self.history.record(session_id, SessionEvent(route_template=route, method=method))

    def capture(self, request: CaptureRequest) -> CaptureResult:
        timings: dict[str, int] = {}
        t0 = time.monotonic_ns()
        event_id = request.event_id if request.event_id is not None else self.new_event_id()
        slot = self.correlator.open(event_id)
        method = request.method.upper()
        route = route_template(request.path)
        principal = str(request.claims.get("sub") or "") if request.auth_valid else ""
        role = str(request.claims.get("role") or "") if request.auth_valid else ""
        tier = str(request.claims.get("tier") or "") if request.auth_valid else ""
        session = request.session_id or principal or None
        t1 = time.monotonic_ns()
        timings["capture"] = t1 - t0

        masked_body, mask, parse_ok, body_bytes, admitted = self._mask(request)
        injection_signals, suspicious_chars = payload_signals(request.path, masked_body)
        t2 = time.monotonic_ns()
        timings["parse_mask"] = t2 - t1

        principal_rate = self.rates.hit(f"p:{principal or 'anonymous'}", t2)
        endpoint_rate = self.rates.hit(f"e:{route}", t2)
        t3 = time.monotonic_ns()
        timings["rate_features"] = t3 - t2

        status, score = self.correlator.await_score(slot, t0)
        t4 = time.monotonic_ns()
        timings["score_wait"] = t4 - t3

        context = UnifiedContext(
            event_id=str(event_id),
            recv_ts_ns=t0,
            y_status=status.value,
            ai_score=score if status is ScoreStatus.PRESENT else None,
            method=method if method in _METHODS else "METHOD_UNSPECIFIED",
            route_template=route,
            principal_role=role,
            account_tier=tier,
            auth_valid=bool(request.auth_valid),
            principal_rate_rps=principal_rate,
            endpoint_rate_rps=endpoint_rate,
            injection_signals=injection_signals,
            suspicious_chars=suspicious_chars,
            numeric_fields=mask.numeric_fields,
            masked=[MaskedField(json_path=m.json_path, pii_class=m.pii_class, length=m.length) for m in mask.masked],
            structure=Structure(
                node_count=mask.node_count,
                max_depth=mask.max_depth,
                array_count=mask.array_count,
                body_bytes=body_bytes,
                srr=mask.srr,
            ),
            dense_features=self.dictionary.build(
                score, mask.numeric_fields, principal_rate, endpoint_rate, body_bytes, mask.max_depth
            ),
            parse_ok=parse_ok,
            history=self.history.recent(session),
            masked_body=masked_body,
        )
        wire = to_protobuf(context)
        # Rejection by the buffer means no override (safety principle 2): the record says so.
        context.admitted = admitted and self.buffer.insert(
            Entry(key=principal or route, score=score, arrival=t0 / 1e9, size=body_bytes, payload=(context, wire)),
            time.monotonic_ns() / 1e9,
        )
        self._wake.set()
        t5 = time.monotonic_ns()
        timings["serialize_publish"] = t5 - t4
        timings["total_excl_wait"] = t5 - t0 - timings["score_wait"]

        self.requests += 1
        self.masked_leaves += len(mask.masked)
        self.parse_errors += not parse_ok
        self.metrics.record(timings)
        return CaptureResult(context=context, protobuf=wire, timings_ns=timings)

    def _mask(self, request: CaptureRequest) -> tuple[Any, MaskResult, bool, int, bool]:
        body = request.body
        body_bytes = len(body)
        if body_bytes == 0:
            return None, MaskResult(masked_json=b""), True, 0, True
        try:
            index, buffer, length = self.pool.load(body)
        except (BufferPoolExhausted, PayloadTooLarge):
            # An uninspected body is treated like eviction: no override.
            return None, MaskResult(masked_json=b""), False, body_bytes, False
        try:
            mask = mask_json_in_place(buffer, length)
            return json.loads(mask.masked_json), mask, True, body_bytes, True
        except (MalformedBodyError, ValueError):
            # A parse error means no override (safety principle 2); nothing of the body is kept.
            return None, MaskResult(masked_json=b""), False, body_bytes, True
        finally:
            self.pool.release(index, length)

    def stats(self) -> dict[str, Any]:
        buffer = self.buffer
        return {
            "requests": self.requests,
            "parse_errors": self.parse_errors,
            "masked_leaves": self.masked_leaves,
            "stages": self.metrics.snapshot(),
            "fusion": {
                "window_ms": self.correlator.window_ns / 1e6,
                "present": self.correlator.present,
                "missing": self.correlator.missing,
                "late": self.correlator.late,
                "table_full": self.correlator.table_full,
                "success_rate": self.correlator.fusion_success_rate(),
            },
            "twde": {
                "implementation": "python-functional-reference",
                "capacity": buffer.capacity,
                "pending": buffer.pending,
                "inserted": buffer.metrics.inserted,
                "evicted": buffer.metrics.evicted,
                "rejected": buffer.metrics.rejected,
                "evicted_high_threat": buffer.metrics.evicted_high_threat,
                "rejected_high_threat": buffer.metrics.rejected_high_threat,
            },
            "secure_pool": {"slot_bytes": self.pool.slot_bytes, "locked_slots": self.pool.locked_slots},
        }


__all__ = [
    "CaptureRequest",
    "CaptureResult",
    "ContextPipelineV2",
    "FeatureDictionary",
    "FeatureStat",
    "PayloadTooLarge",
    "SessionHistory",
    "SlidingRateCounters",
    "route_template",
]

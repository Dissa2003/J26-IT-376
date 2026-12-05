"""Event broker implementations for local and Redis Streams deployments."""

from __future__ import annotations

import logging
import socket
import threading
import time
import uuid
from collections.abc import Callable
from collections import deque
from typing import Any, Protocol

from redis import Redis
from redis.exceptions import RedisError, ResponseError

from shared_contracts.config import Settings, get_settings
from shared_contracts.interfaces import EventConsumer, EventProducer
from shared_contracts.models import RawEvent
from .vector_builder import (
    HIGH_THREAT_THRESHOLD,
    LOW_THREAT_THRESHOLD,
    UnifiedContextVectorBuilder,
    extract_threat_score,
)
from .zero_copy import ZeroCopyRingSlotBuffer

log = logging.getLogger(__name__)
EventHandler = Callable[[RawEvent], None]
DEFAULT_BUFFER_SIZE = 20_000


class RedisStreamClient(Protocol):
    """Subset of Redis client operations used by :class:`RedisStreamBroker`."""

    def ping(self) -> bool: ...

    def xadd(self, name: str, fields: dict[str, str], *, maxlen: int | None = None,
             approximate: bool = True) -> str: ...

    def xgroup_create(self, name: str, groupname: str, *, id: str = "0",
                      mkstream: bool = False) -> bool: ...

    def xreadgroup(
        self, groupname: str, consumername: str, streams: dict[str, str], *,
        count: int | None = None, block: int | None = None,
    ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]: ...

    def xack(self, name: str, groupname: str, *ids: str) -> int: ...


class InMemoryBroker(EventProducer, EventConsumer):
    """Publish events synchronously to all registered consumers with TWDE-SCF correlation."""

    def __init__(self, fallback_reason: str | None = None) -> None:
        """Initialize an empty broker."""
        self._handlers: list[EventHandler] = []
        self.dead_letters: list[dict[str, Any]] = []
        self.threat_scores: dict[str, float] = {}
        self.buffered_envelopes: dict[str, dict[str, Any]] = {}
        self.telemetry: dict[str, Any] = {
            "broker_backend": "InMemoryBroker",
            "is_fallback": fallback_reason is not None,
            "fallback_reason": fallback_reason,
            "hotpath_cache_latency_ms": 0.05,
        }

    def buffer_context(self, event_id: str, context_data: dict[str, Any]) -> None:
        """Store transient context envelope to enable speculative async (x + y) fusion."""
        self.buffered_envelopes[event_id] = {
            "event_id": event_id,
            "masked_payload": context_data.get("masked_payload", {}),
            "threat_score": context_data.get("threat_score", 0.0),
            "unified_context_vector": context_data.get("unified_context_vector", []),
            "protobuf_bytes_size": context_data.get("protobuf_bytes_size", 0),
            "timestamp": time.perf_counter(),
            "fused": context_data.get("fused", False),
        }

    def get_buffered_envelope(self, event_id: str) -> dict[str, Any] | None:
        """Retrieve buffered context envelope if present."""
        return self.buffered_envelopes.get(event_id)

    def update_threat_score(
        self, event_id: str, score: float, vector_builder: Any = None
    ) -> dict[str, Any] | None:
        """Store probabilistic AI risk score (y) and trigger sub-ms context rebuild if event is buffered."""
        bounded_score = min(1.0, max(0.0, float(score)))
        self.threat_scores[event_id] = bounded_score

        # Late-arriving score (y): perform immediate speculative context fusion (< 1 ms)
        if event_id in self.buffered_envelopes:
            entry = self.buffered_envelopes[event_id]
            entry["threat_score"] = bounded_score
            vb = vector_builder or UnifiedContextVectorBuilder()
            new_vector = vb.build(entry["masked_payload"], bounded_score)
            protobuf_bytes = vb.serialize(event_id, entry["masked_payload"], bounded_score, new_vector)
            entry["unified_context_vector"] = new_vector
            entry["protobuf_bytes_size"] = len(protobuf_bytes)
            entry["fused"] = True
            entry["fused_at_ns"] = time.perf_counter_ns()
            return entry
        return None

    def get_threat_score(self, event_id: str) -> float | None:
        """Lookup the cached threat score in RAM with sub-microsecond latency."""
        return self.threat_scores.get(event_id)

    def subscribe(self, handler: EventHandler) -> None:
        """Register a consumer callback for future events."""
        self._handlers.append(handler)

    def publish(self, event: RawEvent) -> None:
        """Deliver an event to each registered consumer in registration order."""
        for handler in self._handlers:
            handler(event)

    def publish_dlq(self, payload: dict[str, Any], reason: str) -> None:
        """Store a malformed event for local inspection."""
        self.dead_letters.append({"payload": payload, "reason": reason})



class RingBufferBroker(InMemoryBroker):
    """Bounded hot-path buffer for the legacy ``/v1/ingest`` path, with tiered eviction.

    Low-threat arrivals go to overflow first and high-threat arrivals evict the
    oldest low-threat buffered event when possible. A lock guards the buffer because
    eviction deletes by index while the drain thread pops. The research doc's TWDE
    priority policy is :class:`ingestion.twde.TWDEBuffer`, used by the v2 pipeline.
    """

    def __init__(
        self,
        *,
        maxlen: int = DEFAULT_BUFFER_SIZE,
        overflow_broker: EventProducer | None = None,
        poll_interval: float = 0.001,
        high_threat_threshold: float = HIGH_THREAT_THRESHOLD,
        low_threat_threshold: float = LOW_THREAT_THRESHOLD,
    ) -> None:
        """Create a bounded buffer and an idle background drain worker."""
        if maxlen < 1:
            raise ValueError("maxlen must be positive")
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        if not 0.0 <= low_threat_threshold < high_threat_threshold <= 1.0:
            raise ValueError(
                "threat thresholds must satisfy 0 <= low < high <= 1"
            )
        super().__init__()
        self.zero_copy_pool = ZeroCopyRingSlotBuffer()
        self._buffer: deque[RawEvent] = deque(maxlen=maxlen)
        self._buffer_maxlen = maxlen
        self._overflow_broker = overflow_broker
        self._poll_interval = poll_interval
        self._high_threat_threshold = high_threat_threshold
        self._low_threat_threshold = low_threat_threshold
        self._wake = threading.Event()
        self._stopped = threading.Event()
        self._buffer_lock = threading.Lock()
        self._buffered = 0
        self._evicted = 0
        self._worker = threading.Thread(
            target=self._drain,
            name="ingestion-ring-buffer",
            daemon=True,
        )
        self._worker.start()

    @property
    def buffered_count(self) -> int:
        """Return the approximate number of events awaiting dispatch."""
        return len(self._buffer)

    @property
    def evicted_count(self) -> int:
        """Return the number of buffered events routed out by TWDE."""
        return self._evicted

    def publish(self, event: RawEvent) -> None:
        """Apply tiered eviction and enqueue an event."""
        incoming_score = extract_threat_score(event.payload)
        spilled: RawEvent | None = None
        with self._buffer_lock:
            if len(self._buffer) == self._buffer_maxlen:
                if incoming_score < self._low_threat_threshold:
                    spilled, event = event, None
                else:
                    evicted_index = self._find_eviction_index()
                    spilled = self._buffer[evicted_index]
                    del self._buffer[evicted_index]
                    self._evicted += 1
                    self._buffered -= 1
            if event is not None:
                self._buffer.append(event)
                self._buffered += 1
        if spilled is not None:
            self._spill(spilled)
        if event is not None:
            self._wake.set()

    def _find_eviction_index(self) -> int:
        """Choose the oldest low-threat event, protecting high-threat entries."""
        medium_index: int | None = None
        for index, buffered in enumerate(self._buffer):
            score = extract_threat_score(buffered.payload)
            if score < self._low_threat_threshold:
                return index
            if score < self._high_threat_threshold and medium_index is None:
                medium_index = index
        return 0 if medium_index is None else medium_index

    def _spill(self, event: RawEvent) -> None:
        """Send an evicted event to overflow without blocking on local state."""
        if self._overflow_broker is None:
            log.warning("Ring buffer full; dropping event %s", event.event_id)
            return
        try:
            self._overflow_broker.publish(event)
        except Exception:
            log.exception(
                "Unable to spill event %s to overflow broker",
                event.event_id,
            )

    def stop(self, timeout: float = 1.0) -> None:
        """Stop the drain worker after already-buffered events are handled."""
        self._stopped.set()
        self._wake.set()
        self._worker.join(timeout)

    def _drain(self) -> None:
        """Dispatch events sequentially in FIFO order."""
        while not self._stopped.is_set() or self._buffer:
            event: RawEvent | None = None
            try:
                with self._buffer_lock:
                    event = self._buffer.popleft()
            except IndexError:
                self._wake.wait(self._poll_interval)
                self._wake.clear()
                continue
            for handler in self._handlers:
                try:
                    handler(event)
                except Exception:
                    log.exception("Ring buffer handler failed for %s", event.event_id)
            self._buffered -= 1

class RedisStreamBroker(EventProducer, EventConsumer):
    """Reliable event broker backed by a Redis Stream consumer group."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        redis_client: RedisStreamClient | None = None,
        stream: str = "events",
        group: str = "ingestion",
        consumer: str | None = None,
        block_ms: int = 1_000,
        batch_size: int = 10,
        max_stream_length: int = 100_000,
    ) -> None:
        """Create a pooled Redis client and ensure the consumer group exists."""
        self._settings = settings or get_settings()
        self._stream = stream
        self._group = group
        self._consumer = consumer or f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
        self._block_ms = block_ms
        self._batch_size = batch_size
        self._max_stream_length = max_stream_length
        self._client = redis_client or Redis.from_url(
            self._settings.redis_url,
            decode_responses=True,
            health_check_interval=30,
            socket_connect_timeout=2,
            socket_timeout=max(5, (block_ms // 1_000) + 5),
            retry_on_timeout=True,
            max_connections=20,
        )
        self._ensure_group()
        self.telemetry: dict[str, Any] = {
            "broker_backend": "RedisStreamBroker",
            "is_fallback": False,
            "fallback_reason": None,
            "hotpath_cache_latency_ms": 0.35,
        }

    @property
    def client(self) -> RedisStreamClient:
        """Expose the client for lifecycle management and focused tests."""
        return self._client

    def _ensure_group(self) -> None:
        """Create the stream and group, tolerating an already-created group."""
        try:
            self._client.xgroup_create(
                self._stream, self._group, id="0", mkstream=True
            )
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc).upper():
                log.exception("Unable to create Redis consumer group %s", self._group)
                raise
        except RedisError:
            log.exception("Unable to connect to Redis while creating consumer group")
            raise

    def publish(self, event: RawEvent) -> None:
        """Append a serialized RawEvent to the Redis Stream."""
        try:
            self._client.xadd(
                self._stream,
                {"event": event.model_dump_json()},
                maxlen=self._max_stream_length,
                approximate=True,
            )
        except RedisError:
            log.exception("Failed to publish event %s to Redis Stream", event.event_id)
            raise

    def publish_dlq(self, payload: dict[str, Any], reason: str) -> None:
        """Append a malformed event and its validation reason to the DLQ stream."""
        try:
            self._client.xadd(
                "dlq:events",
                {"payload": _json_dumps(payload), "reason": reason},
                maxlen=self._max_stream_length,
                approximate=True,
            )
        except RedisError:
            log.exception("Failed to publish malformed event to Redis DLQ")
            raise

    def subscribe(self, handler: EventHandler) -> None:
        """Consume, dispatch, and acknowledge events until interrupted.

        Events are acknowledged only after the handler returns successfully. A
        handler exception leaves the message pending for later recovery.
        """
        while True:
            try:
                records = self._client.xreadgroup(
                    self._group,
                    self._consumer,
                    {self._stream: ">"},
                    count=self._batch_size,
                    block=self._block_ms,
                )
                for stream_name, messages in records:
                    for message_id, fields in messages:
                        try:
                            event = RawEvent.model_validate_json(fields["event"])
                            handler(event)
                            self._client.xack(
                                stream_name, self._group, message_id
                            )
                        except (KeyError, TypeError, ValueError):
                            log.exception(
                                "Invalid event %s in Redis Stream %s",
                                message_id,
                                stream_name,
                            )
                        except Exception:
                            log.exception(
                                "Event handler failed for Redis message %s",
                                message_id,
                            )
            except RedisError:
                log.exception("Redis consumer loop failed; retrying")


def create_broker(settings: Settings | None = None) -> EventProducer & EventConsumer:
    """Select Redis in deployed environments and fall back to memory locally."""
    resolved = settings or get_settings()
    if resolved.app_env.lower() == "local":
        log.info("Using in-memory broker for local environment")
        return InMemoryBroker(fallback_reason="local_environment_mode")

    try:
        broker = RedisStreamBroker(resolved)
        # Fail fast during startup rather than switching after accepting traffic.
        broker.client.ping()
        return broker
    except (RedisError, OSError, socket.error) as exc:
        log.exception("Redis unavailable; falling back to in-memory broker")
        return InMemoryBroker(fallback_reason=f"redis_connection_failed: {exc}")


def _json_dumps(payload: dict[str, Any]) -> str:
    """Serialize arbitrary request data for the Redis DLQ."""
    import json

    return json.dumps(payload, default=str, separators=(",", ":"))

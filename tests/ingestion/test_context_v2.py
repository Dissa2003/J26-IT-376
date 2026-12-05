import json
import re
import threading
import time
from pathlib import Path

import pytest

from ingestion import unified_context_proto as proto
from ingestion.context_v2 import (
    CaptureRequest,
    ContextPipelineV2,
    FeatureDictionary,
    SessionHistory,
    SlidingRateCounters,
    route_template,
)
from ingestion.correlation import DeliveryOutcome, ScoreCorrelator, ScoreStatus
from ingestion.pii_validators import classify_key, classify_value, luhn_valid
from ingestion.secure_mask import (
    BufferPoolExhausted,
    MalformedBodyError,
    PayloadTooLarge,
    SecureBufferPool,
    mask_json_in_place,
)
from ingestion.twde import Entry, FIFOBuffer, LRUBuffer, RandomBuffer, TWDEBuffer

SURGE_BODY = {
    "subtotal_amount": 1450.75,
    "user_email": "vip@example.com",
    "credit_card": "4111 1111 1111 1111",
    "cvv": "123",
    "items": [{"sku": "A1", "qty": 2}],
}


def mask(document):
    raw = json.dumps(document).encode() if not isinstance(document, bytes) else document
    buffer = bytearray(raw)
    result = mask_json_in_place(buffer, len(raw))
    return result, json.loads(result.masked_json), buffer


# --- validators ----------------------------------------------------------------


def test_luhn():
    good = bytearray(b"4111-1111-1111-1111")
    assert luhn_valid(good, 0, len(good))
    bad = bytearray(b"4111111111111112")
    assert not luhn_valid(bad, 0, len(bad))


@pytest.mark.parametrize(
    "value, expected",
    [
        ("a.b+c@example.co.uk", "EMAIL"),
        ("4111111111111111", "CARD"),
        ("5500 0000 0000 0004", "CARD"),
        ("4111111111111112", None),  # fails Luhn: an order number, not a card
        ("912345678V", "NIC"),
        ("912345678x", "NIC"),
        ("199012301234", "NIC"),
        ("123456789012", None),  # 12 digits but not a plausible NIC date
        ("+94771234567", "PHONE"),
        ("0771234567", "PHONE"),
        ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc-_d", "JWT"),
        ("hello world", None),
        ("ORD-20261022-901", None),
    ],
)
def test_value_validators(value, expected):
    raw = bytearray(value.encode())
    assert classify_value(raw, 0, len(raw)) == expected


@pytest.mark.parametrize(
    "key, expected",
    [
        ("credit_card", "CARD"), ("cardNumber", "CARD"), ("user_email", "EMAIL"), ("CVV", "CVV"),
        ("national_nic", "NIC"), ("access_token", "TOKEN"), ("password", "SECRET"),
        ("card_type", None), ("token_count", None), ("email_verified", None), ("subtotal_amount", None),
    ],
)
def test_key_rules(key, expected):
    assert classify_key(key) == expected


# --- masking -------------------------------------------------------------------


def test_masking_keeps_key_type_and_length_class():
    result, masked, _ = mask(SURGE_BODY)
    assert masked["user_email"] == "[PII:EMAIL:15]"
    assert masked["credit_card"] == "[PII:CARD:19]"
    assert masked["cvv"] == "[PII:CVV:3]"
    assert masked["subtotal_amount"] == 1450.75 and masked["items"] == SURGE_BODY["items"]
    assert {m.json_path for m in result.masked} == {"$.user_email", "$.credit_card", "$.cvv"}
    assert result.srr == 1.0
    assert result.numeric_fields == {"subtotal_amount": 1450.75, "items[0].qty": 2.0}
    assert result.array_count == 1 and result.max_depth == 4


def test_pii_bytes_are_overwritten_in_the_buffer_before_output():
    _, _, buffer = mask(SURGE_BODY)
    assert b"vip@example.com" not in buffer and b"4111" not in buffer


def test_non_pii_strings_keep_injection_syntax_verbatim():
    attack = "' OR '1'='1"
    _, masked, _ = mask({"q": attack, "note": "<script>alert(1)</script>"})
    assert masked == {"q": attack, "note": "<script>alert(1)</script>"}


def test_attack_under_a_pii_key_stays_visible_without_the_literals():
    _, masked, _ = mask({"email": "bob@x.com' OR '1'='1"})
    assert "bob" not in masked["email"] and "' OR '" in masked["email"]


def test_masking_attack_syntax_keeps_escape_sequences_valid():
    # Real CSIC 2010 traffic: masking inside \\u00e9 used to produce invalid JSON.
    document = {"password": "Jam\u00f3n' OR \"x\"='x\\path\n"}
    _, masked, _ = mask(document)
    assert "OR" in masked["password"] and "Jam" not in masked["password"]
    assert "\u00f3" not in masked["password"]


def test_escaped_pii_cannot_hide_from_validators():
    raw = b'{"contact": "bob\\u0040example.com"}'
    _, masked, buffer = mask(raw)
    assert masked["contact"] == "[PII:EMAIL:%d]" % len(b"bob\\u0040example.com")
    assert b"example.com" not in buffer


def test_numeric_pii_keeps_its_json_type():
    result, masked, buffer = mask({"card_number": 4111111111111111, "total": 3})
    assert masked == {"card_number": 0, "total": 3}
    assert result.masked[0].pii_class == "CARD" and result.masked[0].length == 16
    assert "card_number" not in result.numeric_fields and b"4111" not in buffer


def test_array_elements_inherit_the_key_and_values_are_scanned_at_any_depth():
    _, masked, _ = mask({"cards": ["4111111111111111", "x"], "a": {"b": [{"c": "bob@x.com"}]}})
    assert masked["cards"][0].startswith("[PII:CARD") and masked["cards"][1].startswith("[PII:CARD")
    assert masked["a"]["b"][0]["c"].startswith("[PII:EMAIL")


@pytest.mark.parametrize(
    "raw",
    [b"{", b'{"a":1,}', b'{"a":1}x', b"[1,2", b'{"a":tru}', b'{"a":1,"a":2}', b"{a:1}", b"01", b'"unterminated'],
)
def test_malformed_bodies_are_rejected(raw):
    with pytest.raises(MalformedBodyError):
        mask(raw)


def test_excessive_nesting_is_rejected():
    deep = b"[" * 100 + b"]" * 100
    with pytest.raises(MalformedBodyError):
        mask(deep)


def test_buffer_pool_wipes_on_release_and_is_bounded():
    pool = SecureBufferPool(slots=1, slot_bytes=16, lock_memory=False)
    index, buffer, length = pool.load(b"secret-value")
    with pytest.raises(BufferPoolExhausted):
        pool.acquire()
    pool.release(index, length)
    assert bytes(buffer) == bytes(16)
    with pytest.raises(PayloadTooLarge):
        pool.load(b"x" * 17)


# --- correlation ---------------------------------------------------------------


def test_score_inside_the_window_joins():
    correlator = ScoreCorrelator(window_ms=200)
    started = time.monotonic_ns()
    slot = correlator.open(1)
    threading.Timer(0.01, correlator.deliver, args=(1, 0.9)).start()
    assert correlator.await_score(slot, started) == (ScoreStatus.PRESENT, 0.9)


def test_score_before_the_request_joins():
    correlator = ScoreCorrelator(window_ms=1)
    assert correlator.deliver(5, 0.7) is DeliveryOutcome.JOINED
    assert correlator.await_score(correlator.open(5), time.monotonic_ns()) == (ScoreStatus.PRESENT, 0.7)


def test_no_score_is_missing_and_late_score_cannot_rejoin():
    correlator = ScoreCorrelator(window_ms=1)
    started = time.monotonic_ns()
    slot = correlator.open(9)
    assert correlator.await_score(slot, started) == (ScoreStatus.MISSING, None)
    assert correlator.deliver(9, 0.9) is DeliveryOutcome.LATE
    assert correlator.late == 1 and correlator.late_scores[0][0] == 9
    assert correlator.fusion_success_rate() == 0.0


def test_correlation_table_memory_is_fixed():
    correlator = ScoreCorrelator(capacity=8, window_ms=1)
    for event_id in range(1000):
        correlator.deliver(event_id, 0.5)
    assert len(correlator._slots) == 8
    assert correlator.table_full > 0


# --- TWDE ----------------------------------------------------------------------


def entry(key, score, arrival=0.0, size=100):
    return Entry(key=key, score=score, arrival=arrival, size=size)


def test_twde_priority_formula():
    buffer = TWDEBuffer(4, alpha=0.5, beta=0.3, gamma=0.2, tau=1.0, s_max=1000)
    value = buffer.priority(entry("a", 0.8, arrival=0.0, size=500), 0.0)
    assert value == pytest.approx(0.5 * 0.8 + 0.3 - 0.2 * 0.5)
    assert buffer.priority(entry("a", 0.8), 10.0) < buffer.priority(entry("a", 0.8), 0.0)


def test_twde_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        TWDEBuffer(4, alpha=0.5, beta=0.5, gamma=0.5)


def test_twde_is_bounded_and_keeps_high_threat_entries():
    buffer = TWDEBuffer(8, k=8, seed=1)
    for i in range(8):
        assert buffer.insert(entry(i, 0.1), 0.0)
    assert buffer.insert(entry("attack", 0.99), 0.0)  # evicts a low-threat entry
    assert len(buffer) == 8 and buffer.metrics.evicted == 1
    for i in range(100):
        buffer.insert(entry(f"low{i}", 0.05), 0.0)
        assert len(buffer) == 8
    assert buffer.metrics.rejected > 0
    kept = {buffer.pop().key for _ in range(8)}
    assert "attack" in kept
    assert buffer.metrics.evicted_high_threat == 0


def test_twde_frees_dispatched_slots_first():
    buffer = TWDEBuffer(2, seed=1)
    buffer.insert(entry("a", 0.9), 0.0)
    buffer.insert(entry("b", 0.9), 0.0)
    assert buffer.pop().key == "a"
    assert buffer.insert(entry("c", 0.01), 0.0)
    assert buffer.metrics.evicted == 0 and buffer.metrics.rejected == 0


def test_baselines_ignore_threat():
    for cls in (FIFOBuffer, LRUBuffer, RandomBuffer):
        buffer = cls(2, seed=1)
        buffer.insert(entry("a", 0.99), 0.0)
        buffer.insert(entry("b", 0.1), 0.0)
        buffer.insert(entry("c", 0.1), 0.0)
        assert len(buffer) == 2 and buffer.metrics.evicted == 1
    fifo = FIFOBuffer(1)
    fifo.insert(entry("attack", 0.99), 0.0)
    fifo.insert(entry("b", 0.1), 0.0)
    assert fifo.metrics.evicted_high_threat == 1


# --- pipeline ------------------------------------------------------------------


def pipeline(window_ms=1.0, **kwargs):
    return ContextPipelineV2(fusion_window_ms=window_ms, pool=SecureBufferPool(4, lock_memory=False), **kwargs)


def capture(pipe, score=0.94, body=SURGE_BODY, **kwargs):
    event_id = kwargs.pop("event_id", pipe.new_event_id())
    if score is not None:
        pipe.deliver_score(event_id, score)
    raw = json.dumps(body).encode() if not isinstance(body, bytes) else body
    defaults = dict(
        method="POST",
        path="/api/v2/financial/orders/checkout",
        body=raw,
        claims={"sub": "alice", "role": "enterprise_customer", "tier": "VIP_PREMIUM"},
        auth_valid=True,
    )
    defaults.update(kwargs)
    return pipe.capture(CaptureRequest(event_id=event_id, **defaults))


def test_capture_builds_the_documented_typed_record():
    result = capture(pipeline())
    context = result.context
    assert context.y_status == "PRESENT" and context.ai_score == 0.94
    assert context.method == "POST" and context.route_template == "/api/v2/financial/orders/checkout"
    assert context.principal_role == "enterprise_customer" and context.account_tier == "VIP_PREMIUM"
    assert context.auth_valid is True and context.parse_ok is True and context.admitted is True
    assert context.principal_rate_rps == 1 and context.endpoint_rate_rps == 1
    assert context.numeric_fields["subtotal_amount"] == 1450.75
    assert context.structure.body_bytes > 0 and context.structure.srr == 1.0
    assert len(context.dense_features) == 9 and context.dense_features[0] == pytest.approx(0.94)
    assert set(result.timings_ns) >= {"capture", "parse_mask", "rate_features", "serialize_publish", "score_wait"}


def test_record_contains_no_pii_anywhere():
    result = capture(pipeline())
    text = result.context.model_dump_json()
    for secret in ("vip@example.com", "4111", "\"123\""):
        assert secret not in text
        assert secret.encode() not in result.protobuf


def test_missing_score_is_marked_and_dense_feature_is_minus_one():
    context = capture(pipeline(), score=None).context
    assert context.y_status == "MISSING" and context.ai_score is None
    assert context.dense_features[0] == -1.0


def test_parse_error_is_flagged_and_keeps_nothing():
    context = capture(pipeline(), body=b'{"email":"bob@x.com"').context
    assert context.parse_ok is False and context.masked_body is None and context.numeric_fields == {}


def test_identity_only_from_verified_claims():
    context = capture(pipeline(), auth_valid=False).context
    assert context.principal_role == "" and context.account_tier == "" and context.auth_valid is False


def test_rates_are_per_principal_and_per_endpoint():
    pipe = pipeline(window_ms=0.1)
    for _ in range(3):
        capture(pipe)
    other = capture(pipe, claims={"sub": "bob", "role": "x"})
    assert other.context.principal_rate_rps == 1 and other.context.endpoint_rate_rps == 4


def test_sliding_window_forgets_after_a_second():
    rates = SlidingRateCounters()
    base = 10_000_000_000
    for i in range(5):
        assert rates.hit("k", base + i) == i + 1
    assert rates.hit("k", base + 2_000_000_000) == 1


def test_rate_table_is_bounded():
    rates = SlidingRateCounters(max_keys=3)
    for i in range(10):
        rates.hit(f"subject{i}")
    assert len(rates._keys) == 3


def test_only_committed_requests_enter_session_history():
    pipe = pipeline(window_ms=0.1)
    capture(pipe, path="/orders/complete")
    assert capture(pipe).context.history == []
    pipe.commit("alice", "/orders/complete", "POST")
    pipe.commit("alice", "/cart", "GET")
    history = capture(pipe).context.history
    assert [e.route_template for e in history] == ["/cart", "/orders/complete"]


def test_session_history_is_bounded():
    history = SessionHistory(window=2, max_sessions=1)
    from shared_contracts.unified_context import SessionEvent

    for route in "abc":
        history.record("s1", SessionEvent(route_template=route, method="GET"))
    assert [e.route_template for e in history.recent("s1")] == ["c", "b"]
    history.record("s2", SessionEvent(route_template="x", method="GET"))
    assert history.recent("s1") == []


def test_route_template_collapses_identifiers():
    assert route_template("/orders/123/items/4?x=1") == "/orders/{id}/items/{id}"
    assert route_template("/u/3fa85f64-5717-4562-b3fc-2c963f66afa6") == "/u/{id}"
    assert route_template("/api/v2/checkout") == "/api/v2/checkout"


def test_eviction_rejection_means_not_admitted():
    pipe = ContextPipelineV2(
        fusion_window_ms=0.1,
        pool=SecureBufferPool(4, lock_memory=False),
        buffer=TWDEBuffer(1, k=1, seed=1),
        drain=False,
    )
    assert capture(pipe, score=0.99).context.admitted is True
    assert capture(pipe, score=0.01).context.admitted is False


def test_pool_exhaustion_means_not_admitted():
    pipe = pipeline()
    held = [pipe.pool.acquire() for _ in range(4)]
    context = capture(pipe).context
    assert context.admitted is False and context.parse_ok is False
    assert held


def test_buffer_is_wiped_after_capture():
    pipe = pipeline()
    capture(pipe)
    for buffer in pipe.pool._buffers:
        assert not any(buffer)


def test_publisher_failure_does_not_affect_the_request():
    def broken(context, wire):
        raise RuntimeError("down")

    assert capture(pipeline(publisher=broken)).context.parse_ok is True


def test_buffer_is_drained_to_the_shadow_path_so_it_never_fills():
    received = []
    pipe = ContextPipelineV2(
        fusion_window_ms=0.1,
        pool=SecureBufferPool(4, lock_memory=False),
        buffer=TWDEBuffer(4, seed=1),
        publisher=lambda context, wire: received.append(context.event_id),
    )
    results = []
    for _ in range(50):
        results.append(capture(pipe, score=0.01).context)
        time.sleep(0.002)
    deadline = time.monotonic() + 5
    while len(received) < 50 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert all(context.admitted for context in results)
    assert len(received) == 50 and proto.from_protobuf


def test_dictionary_normalises_with_calibration_stats():
    from ingestion.context_v2 import FeatureStat

    dictionary = FeatureDictionary({"item_count": FeatureStat(mean=2.0, std=2.0)})
    vector = dictionary.build(0.5, {"item_count": 4, "subtotal_amount": 100, "tax_amount": 500, "discount_rate": 3}, 1, 1, 1, 1)
    assert vector[0] == 0.5 and vector[4] == 1.0
    assert vector[2] == 1.0 and vector[3] == 1.0  # clipped to [0, 1]


# --- protobuf ------------------------------------------------------------------


def test_protobuf_round_trip():
    pipe = pipeline(window_ms=0.1)
    pipe.commit("alice", "/cart", "GET")
    result = capture(pipe)
    decoded = proto.from_protobuf(result.protobuf)
    expected = result.context
    assert decoded.event_id == expected.event_id
    assert decoded.y_status == "PRESENT" and decoded.ai_score == pytest.approx(0.94)
    assert decoded.route_template == expected.route_template
    assert decoded.numeric_fields == expected.numeric_fields
    assert decoded.masked == expected.masked
    assert decoded.history == expected.history
    assert decoded.masked_body == expected.masked_body
    assert decoded.structure.max_depth == expected.structure.max_depth


def test_descriptor_matches_the_proto_file():
    text = Path(proto.__file__).with_name("unified_context.proto").read_text(encoding="utf-8")
    block = re.search(r"message UnifiedContext \{(.*?)\n\}", text, re.S).group(1)
    declared = {
        int(number): name
        for name, number in re.findall(r"(\w+)\s*=\s*(\d+)\s*;", block)
    }
    actual = {f.number: f.name for f in proto.UnifiedContextMessage.DESCRIPTOR.fields}
    assert declared == actual

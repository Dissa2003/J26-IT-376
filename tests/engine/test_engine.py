import threading
import time

import httpx
import pytest
import z3
from fastapi.testclient import TestClient

from engine.app import create_app
from engine.circuit_breaker import CircuitState, HybridCircuitBreaker
from engine.rule_sync import RuleBundleSubscriber
from engine.service import HybridVerificationService, StubModel, ThresholdPredictionService
from engine.verifier import RuntimeLTLVerifier
from shared_contracts.interfaces import AlertClient
from src.policy_verifier.lark_parser import parse_rules
from src.policy_verifier.rule_store import VersionedRuleCache

THETA = 0.8
RULES = """
rule checkout_vip [override_eligible]:
    allow if principal_role == "enterprise_customer" and account_tier == "VIP_PREMIUM"
        and method == "POST" and route_template == "/checkout" and auth_valid
        and subtotal_amount <= 5000 and principal_rate_rps <= 20 and body_bytes <= 65536;
rule support_read:
    allow if principal_role == "support" and route_template == "/tickets" and method == "GET";
rule banned: deny if principal_role == "banned";
rule refund_needs_order [window=5]:
    deny if route_template == "/refunds" and not once(route_template == "/orders/complete");
"""
VIP = {
    "principal_role": "enterprise_customer",
    "account_tier": "VIP_PREMIUM",
    "method": "POST",
    "route_template": "/checkout",
    "auth_valid": True,
    "subtotal_amount": 1450.75,
    "principal_rate_rps": 4,
    "body_bytes": 900,
}


def bundle(text=RULES, version_note=""):
    store = VersionedRuleCache()
    return store.publish(parse_rules(text), None, note=version_note).bundle


class Capture(AlertClient):
    def __init__(self):
        self.sent = []

    def send_alert(self, alert):
        self.sent.append(alert)


class NoRules:
    last_error = None

    def start(self):
        pass

    def stop(self):
        pass

    def sync_once(self):
        return False


@pytest.fixture
def breaker():
    # A generous budget: these tests are about decisions, not this machine's timing.
    return HybridCircuitBreaker(RuntimeLTLVerifier(bundle()), max_latency_ms=1000)


def decide(breaker, facts, score=0.95, **kwargs):
    return breaker.evaluate_hybrid_decision("e", score, THETA, facts, **kwargs)


def _client(cap):
    return TestClient(create_app(ThresholdPredictionService(StubModel(), 0.8, "t"), cap, rule_subscriber=NoRules()))


def test_anomaly_raises_alert():
    cap = Capture()
    r = _client(cap).post("/v1/predict", json={"event_id": "e1", "features": {"x": 0.9}})
    assert r.json()["label"] == "anomaly" and len(cap.sent) == 1


def test_normal_no_alert():
    cap = Capture()
    r = _client(cap).post("/v1/predict", json={"event_id": "e1", "features": {"x": 0.1}})
    assert r.json()["label"] == "normal" and not cap.sent


# --- the decision table ------------------------------------------------------


def test_ai_block_is_overridden_when_allow_is_entailed(breaker):
    result = decide(breaker, VIP)
    assert result.decision == "ALLOW" and result.ai_decision == "BLOCK"
    assert result.override_applied and result.override_reason == "z3_formal_allow_override"
    assert result.verification.z3_status == "UNSAT"
    assert result.verification.supporting_rule_ids == ["checkout_vip"]
    assert result.verification.rule_version == 1
    assert breaker.overrides_applied == 1


def test_stolen_token_flood_is_not_overridden(breaker):
    result = decide(breaker, {**VIP, "principal_rate_rps": 900})
    assert result.decision == "BLOCK" and not result.override_applied
    assert result.override_reason == "not_entailed"
    assert result.verification.z3_status == "SAT"


def test_empty_or_partial_context_can_never_override(breaker):
    assert decide(breaker, {}).decision == "BLOCK"
    assert decide(breaker, {"threat_score": 0.1}).decision == "BLOCK"
    partial = {k: v for k, v in VIP.items() if k != "body_bytes"}
    assert decide(breaker, partial).decision == "BLOCK"


def test_no_rules_loaded_means_the_ai_decision_stands():
    empty = HybridCircuitBreaker()
    assert decide(empty, VIP).decision == "BLOCK"
    assert decide(empty, VIP, score=0.1).decision == "ALLOW"
    assert empty.overrides_applied == 0


def test_rule_that_is_not_override_eligible_cannot_override(breaker):
    facts = {"principal_role": "support", "route_template": "/tickets", "method": "GET"}
    result = decide(breaker, facts)
    assert result.verification.entailment == "ALLOW_ENTAILED"
    assert result.decision == "BLOCK" and result.override_reason == "entailed_by_ineligible_rule"


def test_low_score_passes_but_explicit_deny_blocks(breaker):
    assert decide(breaker, {"principal_role": "teller"}, score=0.1).decision == "ALLOW"
    result = decide(breaker, {"principal_role": "banned"}, score=0.1)
    assert result.decision == "BLOCK" and result.override_reason == "explicit_policy_deny"
    assert result.verification.supporting_rule_ids == ["banned"]


def test_invariants_or_other_facts_never_add_a_block(breaker):
    # v1.0 blocked on built-in invariants; v2.0 only blocks on explicit policy denials.
    result = decide(breaker, {"principal_role": "user", "action": "delete"}, score=0.1)
    assert result.decision == "ALLOW" and not result.override_applied


@pytest.mark.parametrize("status", ["MISSING", "LATE"])
def test_score_not_present_never_overrides(breaker, status):
    late = decide(breaker, VIP, y_status=status)
    assert late.decision == "BLOCK" and not late.override_applied and late.verification is None
    missing = decide(breaker, VIP, score=None, y_status=status)
    assert missing.decision == "DEFER_TO_AI" and missing.ai_decision == "UNAVAILABLE"


def test_invalid_facts_never_override(breaker):
    result = decide(breaker, {**VIP, "principal_rate_rps": "4"})
    assert result.decision == "BLOCK" and result.verification.entailment == "INVALID_FACTS"


def test_ltlf_rule_uses_session_history(breaker):
    refund = {"route_template": "/refunds"}
    assert decide(breaker, refund, score=0.1).decision == "BLOCK"
    history = [{"route_template": "/orders/complete"}]
    assert decide(breaker, refund, score=0.1, history=history).decision == "ALLOW"


# --- failure handling --------------------------------------------------------


def _force_unknown(breaker):
    for selected in breaker.verifier._checker.slices():
        selected.solver.check = lambda *args: z3.unknown


def test_solver_unknown_falls_back_and_trips_the_circuit(breaker):
    breaker.failure_threshold = 2
    breaker.recovery_timeout_ms = 60_000
    _force_unknown(breaker)
    result = decide(breaker, VIP)
    assert result.decision == "BLOCK" and not result.override_applied
    assert result.verification.z3_status == "UNKNOWN"
    decide(breaker, VIP)
    assert breaker.state is CircuitState.OPEN and breaker.timeout_count == 2

    started = time.perf_counter()
    result = decide(breaker, VIP)
    assert (time.perf_counter() - started) * 1000 < 5
    assert result.decision == "BLOCK" and result.override_reason == "circuit_breaker_fast_path"
    # An open circuit keeps the AI's ALLOW too: it never adds a block.
    assert decide(breaker, {"principal_role": "banned"}, score=0.1).decision == "ALLOW"


def test_half_open_probe_recovers_after_success(breaker):
    good = breaker.verifier._checker
    breaker.failure_threshold = 1
    breaker.recovery_timeout_ms = 0
    breaker.verifier._checker = None
    breaker.verifier.verify = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    assert decide(breaker, VIP).decision == "BLOCK"
    assert breaker.state is CircuitState.OPEN
    del breaker.verifier.verify
    breaker.verifier._checker = good
    assert decide(breaker, VIP).decision == "ALLOW"
    assert breaker.state is CircuitState.CLOSED and breaker.failure_count == 0


def test_half_open_probe_failure_reopens(breaker):
    breaker.failure_threshold = 1
    breaker.recovery_timeout_ms = 0
    _force_unknown(breaker)
    decide(breaker, VIP)
    assert breaker.state is CircuitState.OPEN
    decide(breaker, VIP)
    assert breaker.state is CircuitState.OPEN and breaker.timeout_count == 2


def test_proof_over_the_latency_budget_is_not_used():
    breaker = HybridCircuitBreaker(RuntimeLTLVerifier(bundle()), max_latency_ms=0)
    result = decide(breaker, VIP)
    assert result.decision == "BLOCK" and not result.override_applied
    assert "budget" in result.verification.proof_summary


def test_verifier_exception_falls_back_to_ai(breaker):
    breaker.verifier.verify = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    result = decide(breaker, VIP)
    assert result.decision == "BLOCK" and not result.override_applied
    assert decide(breaker, VIP, score=0.1).decision == "ALLOW"


def test_steady_state_entailment_is_within_the_solver_budget(breaker):
    times = [decide(breaker, VIP).verification.execution_time_ms for _ in range(50)]
    assert sorted(times)[25] < 5


# --- service, API and hot swap -----------------------------------------------


def _api(cap=None, rules=RULES, subscriber=None):
    verifier = RuntimeLTLVerifier(bundle(rules) if rules else None)
    hybrid = HybridVerificationService(
        StubModel(), THETA, "t", circuit_breaker=HybridCircuitBreaker(verifier, max_latency_ms=1000)
    )
    return TestClient(create_app(alerts=cap or Capture(), hybrid_service=hybrid, rule_subscriber=subscriber or NoRules()))


def test_runtime_api_overrides_with_trace_and_only_alerts_on_block():
    cap = Capture()
    client = _api(cap)
    body = client.post("/v1/verify/runtime", json={"event_id": "a", "threat_score": 0.94, "facts": VIP}).json()
    assert body["decision"] == "ALLOW" and body["override_applied"] is True
    assert body["supporting_rule_ids"] == ["checkout_vip"] and body["rule_version"] == 1
    assert body["z3_status"] == "UNSAT" and not cap.sent

    body = client.post(
        "/v1/verify/runtime",
        json={"event_id": "b", "threat_score": 0.94, "facts": {**VIP, "principal_rate_rps": 900}},
    ).json()
    assert body["decision"] == "BLOCK" and body["override_reason"] == "not_entailed"
    deadline = time.monotonic() + 5
    while not cap.sent and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(cap.sent) == 1 and cap.sent[0].event_id == "b"


def test_slow_alert_receiver_never_delays_verification():
    class Slow(Capture):
        def send_alert(self, alert):
            time.sleep(1.0)

    client = _api(Slow())
    started = time.perf_counter()
    for index in range(3):
        request = {"event_id": str(index), "threat_score": 0.94, "facts": {**VIP, "principal_rate_rps": 900}}
        assert client.post("/v1/verify/runtime", json=request).json()["decision"] == "BLOCK"
    assert time.perf_counter() - started < 1.0


def test_waiting_for_a_busy_solver_does_not_count_against_the_budget(breaker):
    selected = breaker.verifier._checker._slice_for({"route_template": "/checkout"})
    breaker.max_latency_ms = 50
    selected.lock.acquire()
    threading.Timer(0.1, selected.lock.release).start()
    result = decide(breaker, VIP)
    assert result.decision == "ALLOW"
    assert result.verification.queue_time_ms >= 50 and result.verification.execution_time_ms < 50


def test_runtime_api_rejects_rules_from_the_caller():
    response = _api().post(
        "/v1/verify/runtime",
        json={"event_id": "x", "threat_score": 0.9, "facts": {}, "policy_rules": [{"subject": "' or 1 or '"}]},
    )
    assert response.status_code == 422


def test_runtime_api_missing_score_defers():
    body = _api().post("/v1/verify/runtime", json={"event_id": "x", "y_status": "MISSING", "facts": VIP}).json()
    assert body["decision"] == "DEFER_TO_AI" and body["override_applied"] is False


def test_circuit_breaker_status_endpoint():
    body = _api().get("/v1/circuit-breaker/status").json()
    assert body["state"] == "CLOSED" and body["total_evaluations"] == 0
    assert body["rule_version"] == 1 and body["rule_sync_error"] is None


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("bad", request=None, response=None)

    def json(self):
        return self._body


def test_subscriber_loads_new_versions_keeps_last_on_failure():
    verifier = RuntimeLTLVerifier()
    first = bundle()
    replies = [FakeResponse(404, {})]
    calls = []

    def fetch(url, params):
        calls.append(params)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    subscriber = RuleBundleSubscriber(verifier, "http://policy", fetch=fetch)
    assert subscriber.sync_once() is False and verifier.rule_version is None

    replies.append(FakeResponse(200, {"version": 1, "changed": True, "bundle": first.model_dump()}))
    assert subscriber.sync_once() is True and verifier.rule_version == 1

    replies.append(FakeResponse(200, {"version": 1, "changed": False}))
    assert subscriber.sync_once() is False and calls[-1] == {"since_version": 1}

    replies.append(httpx.ConnectError("down"))
    assert subscriber.sync_once() is False
    assert verifier.rule_version == 1 and "ConnectError" in subscriber.last_error
    assert verifier.verify("e", VIP).entailment == "ALLOW_ENTAILED"


def test_hot_swap_changes_decisions_atomically(breaker):
    assert decide(breaker, VIP).decision == "ALLOW"
    store = VersionedRuleCache()
    store.publish(parse_rules(RULES), None)
    narrowed = store.publish(parse_rules(RULES.replace("<= 20", "<= 2")), None)
    breaker.verifier.load_bundle(narrowed.bundle)
    assert breaker.verifier.rule_version == 2
    assert decide(breaker, VIP).decision == "BLOCK"

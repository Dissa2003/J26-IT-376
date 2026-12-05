"""End-to-end flows across the component APIs, one service at a time.

``tests/test_system.py`` covers the connected inline path. These tests cross the real
HTTP faces of the components with their real payloads (each app in process, so no network).
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from api.routes import app as policy_app
from api import routes as policy_routes
from api_gateway.app import create_app as create_gateway_app
from api_gateway.jwt_verify import sign_hs256
from engine.app import create_app as create_engine_app
from engine.circuit_breaker import HybridCircuitBreaker
from engine.service import HybridVerificationService, StubModel
from engine.verifier import RuntimeLTLVerifier
from ingestion.app import create_app as create_ingestion_app
from ingestion.broker import InMemoryBroker
from shared_contracts.config import get_settings
from shared_contracts.interfaces import AlertClient, Notifier
from shared_contracts.models import Alert
from shared_contracts.rule_bundle import RuleBundle
from shared_contracts.rule_sync import RuleBundleSubscriber
from shared_contracts.unified_context import UnifiedContext
from src.policy_verifier.ci_check import DEFAULT_POLICY_DIR, policy_files
from src.policy_verifier.rule_store import VersionedRuleCache
from tokenization_ai.alignment import AlignmentService
from tokenization_ai.app import create_app as create_c3_app
from tokenization_ai.grounding import RuleVocabulary

CHECKOUT = "/api/v2/financial/orders/checkout"
POLICY_TEXT = "\n".join(f.read_text(encoding="utf-8") for f in policy_files([DEFAULT_POLICY_DIR]))


class AlertCapture(Notifier):
    def __init__(self) -> None:
        self.sent: list[Alert] = []

    def notify(self, alert: Alert) -> None:
        self.sent.append(alert)


class NullAlerts(AlertClient):
    def send_alert(self, alert):
        pass


class NoSync:
    last_error = None

    def start(self):
        pass

    def stop(self):
        pass

    def sync_once(self):
        return False


@pytest.fixture
def services(monkeypatch):
    """C1, C2, C3 and C4 with their real APIs; C3 and C4 receive rules from C2's real endpoint."""
    monkeypatch.setattr(policy_routes, "versioned_rule_cache", VersionedRuleCache())
    policy = TestClient(policy_app)
    assert policy.post("/api/v1/rules/publish", json={"dsl": POLICY_TEXT}).status_code == 200

    def fetch(url, params):
        return policy.get("/api/v1/rule-cache/bundle", params=params)

    verifier = RuntimeLTLVerifier(timeout_ms=1000)
    hybrid = HybridVerificationService(
        StubModel(), 0.8, "t", circuit_breaker=HybridCircuitBreaker(verifier, max_latency_ms=1000)
    )
    assert RuleBundleSubscriber(verifier, "http://policy", fetch=fetch).sync_once()
    vocabulary, alignment = RuleVocabulary(), AlignmentService()
    assert RuleBundleSubscriber(vocabulary, "http://policy", fetch=fetch).sync_once()
    assert RuleBundleSubscriber(alignment, "http://policy", fetch=fetch).sync_once()
    return {
        "policy": policy,
        "engine": TestClient(create_engine_app(alerts=NullAlerts(), hybrid_service=hybrid, rule_subscriber=NoSync())),
        "c3": TestClient(create_c3_app(rule_vocabulary=vocabulary, alignment=alignment, rule_subscribers=[NoSync()])),
        "c1": TestClient(create_ingestion_app(broker=InMemoryBroker())),
    }


def capture(client: TestClient, score: float | None, rate_requests: int = 1, event_id: int = 77) -> dict:
    body = json.dumps({
        "subtotal_amount": 1450.75, "item_count": 2, "user_email": "vip@example.test",
        "credit_card": "4111111111111111", "cvv": "123",
    }).encode()
    claims = {"sub": "vip-1", "role": "enterprise_customer", "tier": "VIP_PREMIUM"}
    from shared_contracts.claims import encode_claims

    response = None
    for index in range(rate_requests):
        current = event_id + index
        if score is not None:
            assert client.post(
                "/v1/threat-score", json={"event_id": str(current), "threat_score": score}
            ).json()["status"] == "joined"
        response = client.post(
            "/v2/capture",
            content=body,
            headers={
                "x-tv-method": "POST",
                "x-tv-path": CHECKOUT,
                "x-tv-event-id": str(current),
                "x-tv-claims": encode_claims(claims),
                "x-tv-auth-valid": "true",
            },
        )
        assert response.status_code == 200
    return response.json()


def decide(services, captured: dict) -> dict:
    context = captured["context"]
    grounded = services["c3"].post("/v1/ground", json={"context": context}).json()
    return services["engine"].post(
        "/v1/verify/runtime",
        json={
            "event_id": context["event_id"],
            "threat_score": context["ai_score"],
            "y_status": context["y_status"],
            "facts": grounded["facts"],
            "history": grounded["history"],
        },
    ).json()


def test_false_positive_corrected_across_the_real_service_apis(services):
    captured = capture(services["c1"], 0.94)
    assert captured["context"]["masked_body"]["credit_card"] == "[PII:CARD:16]"
    assert "4111" not in json.dumps(captured["context"]["masked_body"])
    UnifiedContext.model_validate(captured["context"])

    verdict = decide(services, captured)
    assert verdict["decision"] == "ALLOW" and verdict["override_applied"] is True
    assert verdict["supporting_rule_ids"] == ["checkout_vip"] and verdict["rule_version"] == 1

    eta = services["c3"].post("/v1/eta", json={"context": captured["context"]}).json()
    assert eta["advisory"] is True and eta["nearest_rule_id"] == "checkout_vip"


def test_real_rate_counter_stops_the_override_at_the_rule_bound(services):
    captured = capture(services["c1"], 0.94, rate_requests=25)
    assert captured["context"]["principal_rate_rps"] >= 21
    verdict = decide(services, captured)
    assert verdict["decision"] == "BLOCK" and verdict["override_reason"] == "not_entailed"


def test_late_score_never_overrides_across_the_service_apis(services):
    captured = capture(services["c1"], None)
    assert captured["context"]["y_status"] == "MISSING"
    verdict = decide(services, captured)
    assert verdict["decision"] == "DEFER_TO_AI" and verdict["override_applied"] is False
    # The window has closed, so the score is recorded as late and cannot rejoin.
    late = services["c1"].post("/v1/threat-score", json={"event_id": "77", "threat_score": 0.94}).json()
    assert late["status"] == "late"


def test_rule_bundle_endpoint_contract(services):
    policy = services["policy"]
    body = policy.get("/api/v1/rule-cache/bundle").json()
    bundle = RuleBundle.model_validate(body["bundle"])
    assert bundle.version == 1 and {r.rule_id for r in bundle.rules} >= {"checkout_vip"}
    assert policy.get("/api/v1/rule-cache/bundle", params={"since_version": 1}).json() == {
        "version": 1, "changed": False,
    }


def test_gateway_auth_and_malformed_numeric_rejection():
    gateway = TestClient(create_gateway_app(AlertCapture()))
    assert gateway.get("/health").json()["service"] == "api_gateway"
    assert gateway.get("/v1/alerts").status_code == 401
    response = gateway.post(
        "/v1/events",
        headers={"x-api-key": "dev-key-1"},
        json={
            "event_id": "evt-malformed-01",
            "source": "/api/v1/checkout",
            "payload": {"amount": "INVALID_FLOAT_STRING", "user_id": "usr-123"},
        },
    )
    assert response.status_code == 400
    assert "Invalid numeric format" in response.json()["detail"]


def test_gateway_forwards_events_to_real_ingestion(monkeypatch):
    """The README's quick start: this returned HTTP 400 when ingestion answered 'accepted'."""
    ingestion = TestClient(create_ingestion_app(broker=InMemoryBroker()))
    gateway = TestClient(create_gateway_app(AlertCapture(), ingestion_url="http://ingestion"))

    def post(url, content, headers, timeout):
        return ingestion.post(url.removeprefix("http://ingestion"), content=content, headers=headers)

    monkeypatch.setattr("api_gateway.app.httpx.post", post)
    response = gateway.post(
        "/v1/events", headers={"x-api-key": "dev-key-1"}, json={"source": "demo", "payload": {"temp": 0.95}}
    )
    assert response.status_code == 202
    assert response.json()["status"] == "accepted" and response.json()["event_id"]


def test_signed_token_is_accepted_on_the_control_plane():
    gateway = TestClient(create_gateway_app(AlertCapture()))
    token = sign_hs256({"sub": "ops", "role": "admin"}, get_settings().jwt_secret)
    assert gateway.get("/v1/alerts", headers={"authorization": f"Bearer {token}"}).status_code == 200
    forged = sign_hs256({"sub": "ops", "role": "admin"}, "other-secret")
    assert gateway.get("/v1/alerts", headers={"authorization": f"Bearer {forged}"}).status_code == 401


def test_ingestion_broker_fallback_telemetry():
    broker = InMemoryBroker(fallback_reason="redis_connection_offline")
    client = TestClient(create_ingestion_app(broker=broker))
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["is_fallback"] is True
    assert health["broker_backend"] == "InMemoryBroker"
    assert health["fallback_reason"] == "redis_connection_offline"
    assert "Degraded" in health["warning"]
    assert "envelopes" in client.get("/v1/context-stream").json()


def test_metrics_report_stage_timings_and_fusion(services):
    capture(services["c1"], 0.9)
    metrics = services["c1"].get("/v1/metrics").json()
    assert metrics["requests"] == 1 and metrics["fusion"]["present"] == 1
    assert metrics["stages"]["parse_mask"]["n"] == 1
    assert metrics["twde"]["implementation"] == "python-functional-reference"

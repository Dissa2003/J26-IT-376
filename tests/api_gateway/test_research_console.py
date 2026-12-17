from __future__ import annotations

import json

from fastapi.testclient import TestClient

from api_gateway.app import create_app
from shared_contracts.unified_context import AuditTrace


def test_research_console_is_served_by_the_gateway():
    client = TestClient(create_app())

    response = client.get("/")

    assert response.status_code == 200
    assert "Test the whole system" in response.text
    assert "/ui-assets/app.js" in response.text
    assert client.get("/ui-assets/style.css").status_code == 200


def test_research_console_rejects_unlisted_component_operations():
    client = TestClient(create_app())

    response = client.post("/ui-api/c1/arbitrary", json={})

    assert response.status_code == 404
    assert response.json()["detail"] == "Unknown research-console operation"


def test_research_console_returns_only_the_matching_local_audit_trace():
    trace = AuditTrace(
        event_id="event-123",
        decision="ALLOW",
        ai_decision="BLOCK",
        ai_score=0.94,
        y_status="PRESENT",
        override_applied=True,
        override_reason="z3_formal_allow_override",
        z3_status="UNSAT",
        entailment="ALLOW_ENTAILED",
        supporting_rule_ids=["checkout_vip"],
        rule_version=3,
        facts={"principal_rate_rps": 2},
        stage_timings_ms={"c1_call": 0.2, "c3_ground": 0.1, "c4_verify": 1.0},
    )

    class FakeAudit:
        def recent(self, _limit):
            return [trace]

    class FakePipeline:
        audit = FakeAudit()

    client = TestClient(create_app(pipeline=FakePipeline()))

    response = client.get("/ui-api/trace/event-123")
    missing = client.get("/ui-api/trace/unknown")

    assert response.status_code == 200
    assert response.json()["supporting_rule_ids"] == ["checkout_vip"]
    assert response.json()["facts"] == {"principal_rate_rps": 2}
    assert missing.status_code == 404


def test_research_console_history_returns_totals_and_recent_traces():
    trace = AuditTrace(
        event_id="event-history",
        decision="BLOCK",
        ai_decision="BLOCK",
        ai_score=0.91,
        y_status="PRESENT",
        override_applied=False,
        override_reason="ai_block_upheld",
        route_template="/api/v2/orders/{id}",
        method="GET",
    )

    class FakeAudit:
        totals = {"ALLOW": 2, "BLOCK": 1, "overrides": 0}

        def recent(self, limit):
            assert limit == 50
            return [trace]

    class FakePipeline:
        audit = FakeAudit()

    client = TestClient(create_app(pipeline=FakePipeline()))

    response = client.get("/ui-api/history")

    assert response.status_code == 200
    assert response.json()["totals"]["BLOCK"] == 1
    assert response.json()["traces"][0]["event_id"] == "event-history"


def test_c2_cache_inspection_compares_active_policy_with_c4_loaded_version(monkeypatch):
    from types import SimpleNamespace

    calls = []

    class FakeResponse:
        headers = {"content-type": "application/json"}

        def __init__(self, status_code, body):
            self.status_code = status_code
            self.body = body
            self.text = json.dumps(body)

        @property
        def is_success(self):
            return self.status_code < 400

        def json(self):
            return self.body

    class FakeAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def request(self, method, url, **kwargs):
            calls.append((method, url, kwargs))
            if url.endswith("/api/v1/rule-cache/active"):
                return FakeResponse(200, {
                    "version": 4,
                    "ruleset_hash": "hash-123",
                    "published_at": "2025-01-01T00:00:00Z",
                    "note": "active test policy",
                    "rule_count": 1,
                    "override_eligible_rule_ids": ["vip"],
                    "rules": [{"rule_id": "vip", "effect": "allow"}],
                    "canonical_dsl": "rule vip: allow;",
                })
            return FakeResponse(200, {
                "rule_version": 4,
                "state": "closed",
                "rule_sync_error": None,
            })

    monkeypatch.setattr("api_gateway.app.get_settings", lambda: SimpleNamespace(
        ingestion_url="http://ingestion",
        policy_url="http://policy",
        engine_url="http://engine",
        tokenization_url="http://tokenization",
        ai_waf_url="http://waf",
        upstream_url=None,
        anomaly_threshold=0.5,
    ))
    monkeypatch.setattr("api_gateway.app.httpx.AsyncClient", FakeAsyncClient)
    client = TestClient(create_app())

    response = client.get("/ui-api/c2/cache")

    assert response.status_code == 200
    assert response.json()["sync_state"] == "synced"
    assert response.json()["policy_cache"]["version"] == 4
    assert response.json()["c4"]["rule_version"] == 4
    assert calls[0][2]["params"] == {"include_smt2": "false"}
    assert calls[0][1] == "http://policy/api/v1/rule-cache/active"
    assert calls[1][1] == "http://engine/v1/circuit-breaker/status"


def test_c2_cache_inspection_reports_an_empty_policy_cache(monkeypatch):
    from types import SimpleNamespace

    class FakeResponse:
        headers = {"content-type": "application/json"}
        text = '{"detail":"No rule set has been published"}'

        def __init__(self, status_code, body):
            self.status_code = status_code
            self.body = body

        @property
        def is_success(self):
            return self.status_code < 400

        def json(self):
            return self.body

    class FakeAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def request(self, _method, url, **_kwargs):
            if url.endswith("/api/v1/rule-cache/active"):
                return FakeResponse(404, {"detail": "No rule set has been published"})
            return FakeResponse(200, {"rule_version": None, "state": "closed"})

    monkeypatch.setattr("api_gateway.app.get_settings", lambda: SimpleNamespace(
        ingestion_url="http://ingestion",
        policy_url="http://policy",
        engine_url="http://engine",
        tokenization_url="http://tokenization",
        ai_waf_url="http://waf",
        upstream_url=None,
        anomaly_threshold=0.5,
    ))
    monkeypatch.setattr("api_gateway.app.httpx.AsyncClient", FakeAsyncClient)
    client = TestClient(create_app())

    response = client.get("/ui-api/c2/cache")

    assert response.status_code == 200
    assert response.json()["policy_cache"] == {"status": "empty", "version": None, "rules": []}
    assert response.json()["sync_state"] == "not_loaded"


def test_c1_console_capture_pairs_the_sample_score_with_an_anonymous_request(monkeypatch):
    calls = []

    class FakeResponse:
        status_code = 200
        headers = {"content-type": "application/json"}
        content = b'{"context":{"event_id":"123"}}'

        @property
        def is_success(self):
            return self.status_code < 400

        def json(self):
            return {"context": {"event_id": "123"}}

    class FakeAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def request(self, _method, url, **kwargs):
            calls.append((url, kwargs))
            return FakeResponse()

    monkeypatch.setattr("api_gateway.app.httpx.AsyncClient", FakeAsyncClient)
    client = TestClient(create_app(ingestion_url="http://ingestion"))

    response = client.post(
        "/ui-api/c1/capture",
        json={
            "method": "POST",
            "path": "/api/v2/financial/orders/checkout",
            "threat_score": 0.94,
            "body": {"user_email": "customer@example.test"},
        },
    )

    assert response.status_code == 200
    assert response.json() == {"context": {"event_id": "123"}}
    assert calls[0][0] == "http://ingestion/v1/threat-score"
    assert calls[0][1]["json"]["threat_score"] == 0.94
    assert calls[1][0] == "http://ingestion/v2/capture"
    assert calls[1][1]["headers"]["x-tv-auth-valid"] == "false"
    assert calls[1][1]["headers"]["x-tv-method"] == "POST"
    assert json.loads(calls[1][1]["content"]) == {"user_email": "customer@example.test"}


def test_c1_console_capture_rejects_non_local_paths_before_forwarding(monkeypatch):
    class UnexpectedAsyncClient:
        def __init__(self, **_kwargs):
            raise AssertionError("invalid paths must not be forwarded")

    monkeypatch.setattr("api_gateway.app.httpx.AsyncClient", UnexpectedAsyncClient)
    client = TestClient(create_app())

    response = client.post(
        "/ui-api/c1/capture",
        json={"path": "//example.test/path", "body": {}, "threat_score": 0.5},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Request path must begin with a single slash"

"""The connected system: every decision below goes through C1, C3 and C4 (in one process)."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from api_gateway.app import create_app
from api_gateway.jwt_verify import InvalidToken, sign_hs256, verify_hs256
from api_gateway.pipeline import AuditLog, InlinePipeline
from shared_contracts.config import get_settings
from transverify.inprocess import LocalContext, LocalGrounding, LocalVerifier, build_stack

CHECKOUT = "/api/v2/financial/orders/checkout"
VIP = {"sub": "vip-1", "role": "enterprise_customer", "tier": "VIP_PREMIUM"}


def body(note="express"):
    return json.dumps({
        "subtotal_amount": 1450.75, "item_count": 2, "user_email": "vip@example.test",
        "credit_card": "4111111111111111", "cvv": "123", "note": note,
    }).encode()


@pytest.fixture(scope="module")
def stack():
    built = build_stack(model="mlp", fusion_window_ms=500, max_latency_ms=1000, solver_timeout_ms=1000)
    yield built
    built.close()


@pytest.fixture
def surge(stack):
    stack.waf.simulate_load(CHECKOUT, 3850)
    yield
    stack.waf.simulate_load(CHECKOUT, 0)


def send(stack, claims=VIP, method="POST", path=CHECKOUT, payload=None, auth=True):
    return stack.pipeline.handle(method, path, body() if payload is None else payload, claims, auth).trace


def test_worked_example_ai_false_positive_is_corrected(stack, surge):
    trace = send(stack)
    assert trace.ai_decision == "BLOCK" and trace.ai_score >= 0.8
    assert trace.decision == "ALLOW" and trace.override_applied
    assert trace.override_reason == "z3_formal_allow_override"
    assert trace.supporting_rule_ids == ["checkout_vip"] and trace.z3_status == "UNSAT"
    assert trace.upstream_status == 200


def test_counter_example_stolen_token_flood_is_not_overridden(stack, surge):
    claims = {**VIP, "sub": "stolen"}
    traces = [send(stack, claims) for _ in range(30)]
    assert all(t.ai_decision == "BLOCK" for t in traces)
    assert traces[0].decision == "ALLOW"
    assert traces[-1].decision == "BLOCK" and traces[-1].override_reason == "not_entailed"
    assert sum(t.override_applied for t in traces) <= 20


def test_injection_with_a_valid_token_is_not_overridden(stack, surge):
    trace = send(stack, {**VIP, "sub": "inj"}, payload=body("' UNION SELECT card_number FROM cards --"))
    assert trace.facts["injection_signals"] > 0
    assert trace.decision == "BLOCK" and not trace.override_applied


@pytest.mark.parametrize(
    "payload",
    ["1 oR/**/1=1", "%27%20oR%201%3D1", "<svg/onload&#61;alert(1)>", "SeLeCt/*x*/password/*x*/FrOm/*x*/users"],
)
def test_signature_evasion_is_still_not_overridden(stack, surge, payload):
    trace = send(stack, {**VIP, "sub": "evade"}, payload=body(payload))
    assert trace.facts["injection_signals"] > 0 or trace.facts["suspicious_chars"] > 3
    assert trace.decision == "BLOCK" and not trace.override_applied


def test_ordinary_punctuation_does_not_stop_an_override(stack, surge):
    trace = send(stack, {**VIP, "sub": "punct"}, payload=body("deliver to O'Brien (back door)"))
    assert trace.facts["suspicious_chars"] == 3 and trace.decision == "ALLOW"


def test_injection_in_the_query_string_is_seen(stack, surge):
    trace = send(stack, {**VIP, "sub": "inj2"}, path=f"{CHECKOUT}?q=%27%20UNION%20SELECT%20x%20FROM%20y")
    assert trace.facts["injection_signals"] > 0 and trace.decision == "BLOCK"


def test_unauthenticated_request_is_never_overridden(stack, surge):
    assert send(stack, {}, auth=False).decision == "BLOCK"
    # Claims without a verified signature are ignored.
    assert send(stack, VIP, auth=False).decision == "BLOCK"


def test_malformed_body_fails_to_the_ai_decision(stack, surge):
    trace = send(stack, {**VIP, "sub": "bad"}, payload=body()[:-1])
    assert trace.decision == "BLOCK" and trace.override_reason == "parse_error" and not trace.override_applied


def test_ordinary_traffic_passes_and_rule_is_not_needed(stack):
    trace = send(stack, {"sub": "cust", "role": "customer"}, method="GET", path="/api/v2/orders/5", payload=b"")
    assert trace.decision == "ALLOW" and trace.ai_decision == "ALLOW" and not trace.override_applied
    assert trace.route_template == "/api/v2/orders/{id}"


def test_ltlf_rule_over_real_session_history(stack):
    claims = {"sub": "carol", "role": "customer"}
    refund = "/api/v2/financial/refunds"
    payload = b'{"order_id": 7}'
    denied = send(stack, claims, path=refund, payload=payload)
    assert denied.decision == "BLOCK" and denied.override_reason == "explicit_policy_deny"
    assert denied.ai_decision == "ALLOW" and denied.supporting_rule_ids == ["refund_requires_completed_order"]
    # A blocked request must not count as history.
    assert stack.context.history.recent("carol") == []
    send(stack, claims, path="/api/v2/financial/orders/complete", payload=payload)
    time.sleep(0.2)
    assert send(stack, claims, path=refund, payload=payload).decision == "ALLOW"


def test_traces_hold_no_personal_data_and_time_every_stage(stack, surge):
    trace = send(stack)
    text = trace.model_dump_json()
    for secret in ("vip@example.test", "4111", "123\""):
        assert secret not in text
    for stage in ("c1_call", "c1_parse_mask", "c3_ground", "c4_verify", "decision_total"):
        assert stage in trace.stage_timings_ms
    assert trace.rule_version == 1 and trace.ruleset_hash


def test_eta_arrives_on_the_shadow_path_and_does_not_decide(stack, surge):
    trace = send(stack)
    deadline = time.time() + 5
    while trace.eta is None and time.time() < deadline:
        time.sleep(0.02)
    assert trace.eta is not None and trace.eta_top_tokens


def test_hot_swap_reaches_decisions(surge):
    local = build_stack(model="mlp", fusion_window_ms=500, max_latency_ms=1000, solver_timeout_ms=1000)
    try:
        local.waf.simulate_load(CHECKOUT, 3850)
        assert send(local).decision == "ALLOW"
        text = local.cache.active().canonical_dsl.replace("principal_rate_rps <= 20", "principal_rate_rps <= 0")
        local.publish(text, note="stricter")
        assert send(local).decision == "BLOCK"
        assert local.breaker.verifier.rule_version == 2
    finally:
        local.close()


# --- every failing component falls back to the AI decision ----------------------


class Broken:
    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise RuntimeError("down")

        return fail


def degraded(stack, **parts):
    defaults = dict(
        context=LocalContext(stack.context),
        waf=stack.pipeline.waf,
        grounding=stack.pipeline.grounding,
        verifier=stack.pipeline.verifier,
    )
    defaults.update(parts)
    return InlinePipeline(defaults.pop("context"), defaults.pop("waf"), defaults.pop("grounding"), defaults.pop("verifier"), ai_wait_s=1.0)


@pytest.mark.parametrize(
    "part, reason",
    [("verifier", "verifier_unavailable"), ("grounding", "grounding_unavailable"), ("context", "not_admitted")],
)
def test_component_failure_keeps_the_ai_block(stack, surge, part, reason):
    pipeline = degraded(stack, **{part: Broken()})
    try:
        trace = pipeline.handle("POST", CHECKOUT, body(), VIP, True).trace
    finally:
        pipeline.close()
    assert trace.decision == "BLOCK" and trace.override_reason == reason and not trace.override_applied


def test_component_failure_keeps_the_ai_allow(stack):
    pipeline = degraded(stack, verifier=Broken())
    try:
        trace = pipeline.handle("GET", "/api/v2/orders/5", b"", {"sub": "x", "role": "customer"}, True).trace
    finally:
        pipeline.close()
    assert trace.decision == "ALLOW" and not trace.override_applied


def test_ai_waf_down_fails_closed_by_default(stack):
    pipeline = degraded(stack, waf=Broken())
    try:
        response = pipeline.handle("POST", CHECKOUT, body(), VIP, True)
    finally:
        pipeline.close()
    assert response.status == 403 and response.trace.ai_decision == "UNAVAILABLE"
    assert not response.trace.override_applied


def test_score_outside_the_window_never_overrides(surge):
    local = build_stack(model="mlp", fusion_window_ms=0.001, max_latency_ms=1000, solver_timeout_ms=1000, with_alignment=False)
    try:
        local.waf.simulate_load(CHECKOUT, 3850)
        real = local.pipeline.waf

        class SlowWaf:
            def score(self, *args):
                time.sleep(0.05)
                return real.score(*args)

        local.pipeline.waf = SlowWaf()
        trace = send(local)
        assert trace.y_status == "MISSING" and trace.override_reason == "y_status_missing"
        assert trace.decision == "BLOCK" and trace.ai_decision == "BLOCK" and not trace.override_applied
        time.sleep(0.2)
        assert local.context.correlator.late == 1
    finally:
        local.close()


def test_slow_solver_never_overrides():
    local = build_stack(model="mlp", fusion_window_ms=500, max_latency_ms=0, with_alignment=False)
    try:
        local.waf.simulate_load(CHECKOUT, 3850)
        trace = send(local)
        assert trace.decision == "BLOCK" and not trace.override_applied
        assert trace.entailment == "UNKNOWN"
    finally:
        local.close()


def test_audit_log_counts_and_is_bounded():
    audit = AuditLog(size=2)
    assert audit.recent() == []
    stack_trace = dict(
        event_id="1", decision="ALLOW", ai_decision="BLOCK", ai_score=0.9, y_status="PRESENT",
        override_applied=True, override_reason="z3_formal_allow_override",
    )
    from shared_contracts.unified_context import AuditTrace

    for _ in range(3):
        audit.add(AuditTrace(**stack_trace))
    assert len(audit.recent()) == 2 and audit.totals["overrides"] == 3 and audit.totals["ALLOW"] == 3


# --- the gateway's HTTP face ---------------------------------------------------


@pytest.fixture(scope="module")
def gateway(stack):
    return TestClient(create_app(pipeline=stack.pipeline))


def bearer(claims):
    return {"authorization": f"Bearer {sign_hs256(claims, get_settings().jwt_secret)}"}


def test_gateway_runs_the_inline_path_and_reports_the_decision(stack, gateway, surge):
    response = gateway.post(CHECKOUT, content=body(), headers=bearer({**VIP, "sub": "gw"}))
    assert response.status_code == 200
    assert response.headers["x-tv-decision"] == "ALLOW" and response.headers["x-tv-override"] == "true"
    assert response.json() == {"status": "processed"}


def test_gateway_block_is_403_with_a_reason(gateway, surge):
    response = gateway.post(CHECKOUT, content=body("' OR '1'='1"), headers=bearer({**VIP, "sub": "gw2"}))
    assert response.status_code == 403
    assert response.json()["decision"] == "BLOCK" and response.json()["reason"] == "not_entailed"


@pytest.mark.parametrize(
    "token",
    [
        sign_hs256(VIP, "wrong-secret"),
        "not.a.token",
        "abc",
        # alg none must not be accepted, whatever the signature says
        "eyJhbGciOiJub25lIn0.eyJzdWIiOiJ4Iiwicm9sZSI6ImFkbWluIn0.",
    ],
)
def test_gateway_rejects_bad_tokens(gateway, token):
    response = gateway.post(CHECKOUT, content=body(), headers={"authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_gateway_rejects_expired_tokens_and_oversized_bodies(gateway):
    expired = sign_hs256({**VIP, "exp": time.time() - 5}, get_settings().jwt_secret)
    assert gateway.post(CHECKOUT, content=body(), headers={"authorization": f"Bearer {expired}"}).status_code == 401
    assert gateway.post(CHECKOUT, content=b"x" * 300_000).status_code == 413


def test_gateway_does_not_trust_a_role_header(gateway, surge):
    response = gateway.post(CHECKOUT, content=body(), headers={"x-user-role": "enterprise_customer"})
    assert response.status_code == 403


def test_gateway_audit_requires_a_key_and_soc_page_is_removed(gateway, surge):
    gateway.post(CHECKOUT, content=body(), headers=bearer({**VIP, "sub": "gw3"}))
    assert gateway.get("/v1/audit").status_code == 401
    audit = gateway.get("/v1/audit?limit=5", headers={"x-api-key": "dev-key-1"}).json()
    assert audit["totals"]["ALLOW"] >= 1 and audit["traces"][0]["event_id"]
    assert gateway.get("/soc").status_code == 404


def test_jwt_helpers_round_trip():
    token = sign_hs256({"sub": "a"}, "s")
    assert verify_hs256(token, "s") == {"sub": "a"}
    with pytest.raises(InvalidToken):
        verify_hs256(token, "other")


def test_local_clients_expose_the_documented_contract(stack):
    assert isinstance(stack.pipeline.context, LocalContext)
    assert isinstance(stack.pipeline.grounding, LocalGrounding)
    assert isinstance(stack.pipeline.verifier, LocalVerifier)

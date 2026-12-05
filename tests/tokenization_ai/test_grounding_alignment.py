import tracemalloc

import pytest
import z3
from fastapi.testclient import TestClient

from shared_contracts.alignment import RATE_BUCKETS, bucket, request_tokens
from shared_contracts.rule_bundle import BundleChecker
from shared_contracts.unified_context import MaskedField, SessionEvent, Structure, UnifiedContext
from src.policy_verifier.alignment_tokens import rule_alignment_tokens
from src.policy_verifier.ci_check import DEFAULT_POLICY_DIR, load_ruleset, policy_files
from src.policy_verifier.lark_parser import parse_rules
from src.policy_verifier.rule_store import VersionedRuleCache
from tokenization_ai.alignment import AlignmentModel, AlignmentService, RuleTokens, synthetic_pairs
from tokenization_ai.app import create_app
from tokenization_ai.grounding import RuleVocabulary, ground_context, to_z3_constants


def vip(**over):
    fields = dict(
        event_id="1",
        recv_ts_ns=1,
        y_status="PRESENT",
        ai_score=0.94,
        method="POST",
        route_template="/api/v2/financial/orders/checkout",
        principal_role="enterprise_customer",
        account_tier="VIP_PREMIUM",
        auth_valid=True,
        principal_rate_rps=4,
        endpoint_rate_rps=3850,
        numeric_fields={"subtotal_amount": 1450.75, "item_count": 2.0},
        masked=[MaskedField(json_path="$.cvv", pii_class="CVV", length=3)],
        structure=Structure(node_count=8, max_depth=2, array_count=0, body_bytes=900),
    )
    fields.update(over)
    return UnifiedContext(**fields)


def bundle():
    rules = load_ruleset(
        [(str(f), f.read_text(encoding="utf-8")) for f in policy_files([DEFAULT_POLICY_DIR])]
    )
    return VersionedRuleCache().publish(rules, None).bundle


# --- grounding -----------------------------------------------------------------


def test_grounding_is_deterministic_and_typed():
    first = ground_context(vip(), bundle().attribute_sorts)
    second = ground_context(vip(), bundle().attribute_sorts)
    assert first == second
    sorts = {f.name: f.sort for f in first.typed_facts}
    assert sorts["principal_role"] == "string" and sorts["principal_rate_rps"] == "int"
    assert sorts["subtotal_amount"] == "real" and sorts["auth_valid"] == "bool"
    assert first.facts["principal_rate_rps"] == 4 and first.facts["body_bytes"] == 900


def test_ai_score_and_pii_are_never_facts():
    grounded = ground_context(vip())
    assert "ai_score" not in grounded.facts and "y_status" not in grounded.facts
    assert "cvv" not in grounded.facts and "$.cvv" not in grounded.facts


def test_only_the_rule_vocabulary_is_grounded():
    grounded = ground_context(vip(), {"method": "string"})
    assert grounded.facts == {"method": "POST"}


def test_type_conflict_leaves_the_fact_out():
    grounded = ground_context(vip(numeric_fields={"subtotal_amount": 1.5}), {"subtotal_amount": "int"})
    assert grounded.facts == {} and grounded.skipped == ["subtotal_amount"]


def test_body_field_cannot_pose_as_request_metadata():
    context = vip(numeric_fields={"principal_rate_rps": 1.0, "body_bytes": 1.0}, principal_rate_rps=900)
    assert ground_context(context).facts["principal_rate_rps"] == 900
    assert ground_context(context).facts["body_bytes"] == 900


def test_empty_identity_is_not_a_fact():
    grounded = ground_context(vip(principal_role="", account_tier=""))
    assert "principal_role" not in grounded.facts and "account_tier" not in grounded.facts


def test_z3_constants_have_the_documented_kinds():
    constants = to_z3_constants(ground_context(vip()).typed_facts)
    assert z3.is_string_value(constants["principal_role"])
    assert z3.is_int_value(constants["principal_rate_rps"])
    assert z3.is_rational_value(constants["subtotal_amount"])
    assert z3.is_true(constants["auth_valid"])


def test_grounded_facts_drive_the_entailment_check():
    checker = BundleChecker(bundle(), timeout_ms=1000)
    grounded = ground_context(vip(), bundle().attribute_sorts)
    decision = checker.decide(grounded.facts, grounded.history)
    assert decision.decision == "ALLOW_ENTAILED" and decision.override_permitted
    flood = ground_context(vip(principal_rate_rps=900), bundle().attribute_sorts)
    assert checker.decide(flood.facts).decision == "NOT_ENTAILED"
    injected = ground_context(vip(injection_signals=1), bundle().attribute_sorts)
    assert checker.decide(injected.facts).decision == "NOT_ENTAILED"


def test_history_is_carried_for_ltlf_rules():
    context = vip(history=[SessionEvent(route_template="/cart", method="GET")])
    assert ground_context(context).history == [{"route_template": "/cart", "method": "GET"}]


def test_vocabulary_follows_the_bundle():
    vocabulary = RuleVocabulary()
    assert vocabulary.rule_version is None
    vocabulary.load_bundle(bundle())
    assert vocabulary.rule_version == 1 and vocabulary.sorts["auth_valid"] == "bool"


# --- tokens --------------------------------------------------------------------


def test_request_tokens_are_bounded_and_hold_no_values():
    tokens = request_tokens(vip(principal_rate_rps=900))
    assert "rate:flood" in tokens and "signals:none" in tokens and "pii:CVV" in tokens
    assert "key:subtotal_amount" in tokens
    assert not any("1450" in token for token in tokens)


def test_rate_buckets_cover_everything():
    assert bucket(RATE_BUCKETS, 0) == "idle" and bucket(RATE_BUCKETS, 20) == "normal"
    assert bucket(RATE_BUCKETS, 21) == "elevated" and bucket(RATE_BUCKETS, 10**9) == "flood"


def test_rule_tokens_use_the_request_vocabulary():
    rule = parse_rules(
        'rule r: allow if principal_role == "a" and route_template == "/x" and auth_valid '
        "and principal_rate_rps <= 20 and body_bytes <= 900 and injection_signals == 0 and subtotal_amount <= 5;"
    ).rules[0]
    tokens = rule_alignment_tokens(rule)
    assert {"role:a", "route:/x", "auth:valid", "rate:idle", "rate:normal", "size:small", "signals:none", "key:subtotal_amount"} <= set(tokens)
    assert "rate:flood" not in tokens


# --- alignment -----------------------------------------------------------------


@pytest.fixture(scope="module")
def service():
    aligned = AlignmentService()
    aligned.load_bundle(bundle())
    return aligned


def test_training_reduces_the_contrastive_loss():
    rules = [
        RuleTokens("a", ("route:/a", "role:x", "rate:idle", "auth:valid")),
        RuleTokens("b", ("route:/b", "role:y", "rate:idle", "auth:valid")),
        RuleTokens("c", ("route:/c", "role:z", "rate:normal", "auth:valid")),
    ]
    model = AlignmentModel(dim=16).fit(rules, synthetic_pairs(rules), epochs=30)
    assert model.loss_history[-1] < model.loss_history[0] * 0.5
    assert model.eta(["route:/b", "role:y"])[1] == "b"


def test_conforming_request_is_closer_than_a_flood_or_foreign_route(service):
    conforming = service.analyze(vip())
    flood = service.analyze(vip(principal_rate_rps=900))
    foreign = service.analyze(vip(route_template="/somewhere", principal_role="guest", account_tier=""))
    assert conforming.nearest_rule_id == "checkout_vip"
    assert conforming.eta < flood.eta < foreign.eta
    assert conforming.rule_version == 1


def test_eta_explains_with_token_attributions(service):
    result = service.analyze(vip(route_template="/somewhere"), top=3)
    assert len(result.attributions) == 3
    assert result.advisory is True
    assert result.attributions[0].delta_eta >= result.attributions[-1].delta_eta


def test_attribution_deletion_is_faithful(service):
    model = service._model
    tokens = request_tokens(vip(route_template="/somewhere", principal_rate_rps=900))
    base, _ = model.eta(tokens)
    top = service.analyze(vip(route_template="/somewhere", principal_rate_rps=900), top=1).attributions[0]
    remaining = list(tokens)
    remaining.remove(top.token)
    assert model.eta(remaining)[0] == pytest.approx(base - top.delta_eta)
    assert model.eta(remaining)[0] < base


def test_vocabulary_is_fixed_and_unknown_tokens_map_to_unk(service):
    model = service._model
    size = len(model.vocabulary)
    tracemalloc.start()
    before = tracemalloc.take_snapshot()
    for index in range(5000):
        model.eta([f"fuzz:{index}", "method:POST"])
    growth = sum(s.size_diff for s in tracemalloc.take_snapshot().compare_to(before, "filename") if "alignment" in str(s))
    tracemalloc.stop()
    assert len(model.vocabulary) == size
    assert growth < 200_000


def test_vocabulary_cap_is_enforced():
    rules = [RuleTokens(str(i), tuple(f"t{i}{j}" for j in range(5))) for i in range(20)]
    model = AlignmentModel(dim=4, max_vocab_size=10).fit(rules, synthetic_pairs(rules, per_rule=1), epochs=1)
    assert len(model.vocabulary) == 10 and model.vocabulary["<UNK>"] == 0


def test_no_rules_gives_no_eta():
    assert AlignmentService().analyze(vip()).eta is None


# --- service -------------------------------------------------------------------


class NoSync:
    last_error = None

    def start(self):
        pass

    def stop(self):
        pass

    def sync_once(self):
        return False


@pytest.fixture(scope="module")
def client():
    vocabulary = RuleVocabulary()
    aligned = AlignmentService()
    vocabulary.load_bundle(bundle())
    aligned.load_bundle(bundle())
    return TestClient(create_app(rule_vocabulary=vocabulary, alignment=aligned, rule_subscribers=[NoSync()]))


def test_ground_endpoint(client):
    body = client.post("/v1/ground", json={"context": vip().model_dump()}).json()
    assert body["facts"]["principal_rate_rps"] == 4 and body["rule_version"] == 1
    assert "endpoint_rate_rps" not in body["facts"]  # not in the rule vocabulary


def test_ground_endpoint_rejects_a_bad_record(client):
    assert client.post("/v1/ground", json={"context": {"event_id": "1"}}).status_code == 422


def test_eta_endpoint(client):
    body = client.post("/v1/eta", json={"context": vip().model_dump()}).json()
    assert body["advisory"] is True and body["nearest_rule_id"] == "checkout_vip"
    assert 0.0 <= body["eta"] <= 2.0 and body["attributions"]

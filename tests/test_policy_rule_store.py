import gc
import random
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import z3

from src.policy_verifier.ci_check import DEFAULT_POLICY_DIR, load_ruleset, policy_files
from src.policy_verifier.lark_parser import parse_rules
from src.policy_verifier.rule_ast import Effect
from src.policy_verifier.rule_compiler import Z3Encoder
from src.policy_verifier.rule_store import RuleSetChecker, VersionedRuleCache
from src.policy_verifier.static_checks import StaticPolicyChecker

VIP_CHECKOUT = {
    "event_id": 7,
    "method": "POST",
    "route_template": "/api/v2/financial/orders/checkout",
    "principal_role": "enterprise_customer",
    "account_tier": "VIP_PREMIUM",
    "auth_valid": True,
    "principal_rate_rps": 4,
    "endpoint_rate_rps": 3850,
    "injection_signals": 0,
    "suspicious_chars": 0,
    "numeric_fields": {"subtotal_amount": 1450.75},
    "structure": {"body_bytes": 912, "max_depth": 3},
}


def repository():
    return load_ruleset(
        [(str(f), f.read_text(encoding="utf-8")) for f in policy_files([DEFAULT_POLICY_DIR])]
    )


@pytest.fixture
def cache():
    rules = repository()
    report = StaticPolicyChecker().check(rules)
    assert report.passed, report.findings
    store = VersionedRuleCache()
    store.publish(rules, report)
    return store


def test_worked_example_surge_checkout_is_entailed(cache):
    decision = cache.decide(VIP_CHECKOUT)
    assert decision.decision == "ALLOW_ENTAILED"
    assert decision.override_permitted
    assert decision.supporting_rule_ids == ["checkout_vip"]
    assert decision.rule_version == 1
    assert "event_id" in decision.ignored_facts and "endpoint_rate_rps" in decision.ignored_facts


def test_stolen_token_flood_is_not_entailed(cache):
    decision = cache.decide({**VIP_CHECKOUT, "principal_rate_rps": 900})
    assert decision.decision == "NOT_ENTAILED"
    assert not decision.override_permitted


def test_missing_fact_cannot_prove_allow(cache):
    facts = {**VIP_CHECKOUT, "structure": {}}
    assert cache.decide(facts).decision == "NOT_ENTAILED"
    facts = {key: value for key, value in VIP_CHECKOUT.items() if key != "route_template"}
    assert cache.decide(facts).decision == "NOT_ENTAILED"


def test_aliases_are_accepted_in_facts(cache):
    facts = {key: value for key, value in VIP_CHECKOUT.items()
             if key not in ("route_template", "principal_role")}
    facts.update(path="/api/v2/financial/orders/checkout", role="enterprise_customer")
    assert cache.decide(facts).decision == "ALLOW_ENTAILED"


def test_bad_facts_never_override(cache):
    assert cache.decide({**VIP_CHECKOUT, "principal_rate_rps": "4"}).decision == "INVALID_FACTS"
    assert cache.decide({**VIP_CHECKOUT, "auth_valid": 1}).decision == "INVALID_FACTS"
    assert cache.decide({**VIP_CHECKOUT, "principal_rate_rps": -1}).decision == "INCONSISTENT"


def test_ltlf_refund_rule_uses_bounded_session_history(cache):
    refund = {"route_template": "/api/v2/financial/refunds", "method": "POST"}
    decision = cache.decide(refund)
    assert decision.decision == "DENY_ENTAILED"
    assert decision.supporting_rule_ids == ["refund_requires_completed_order"]
    history = [{"route_template": "/api/v2/cart"}, {"route_template": "/api/v2/financial/orders/complete"}]
    assert cache.decide(refund, history).decision == "NOT_ENTAILED"
    # An event outside the 50-event window does not count.
    far = [{"route_template": "/x"}] * 50 + [{"route_template": "/api/v2/financial/orders/complete"}]
    assert cache.decide(refund, far).decision == "DENY_ENTAILED"


def test_solver_timeout_gives_unknown_and_no_override():
    rules = repository()
    store = VersionedRuleCache()
    store.publish(rules, None)
    checker = store._active[1]
    for selected in checker.slices():
        selected.solver.set("timeout", 1)
        selected.solver.check = lambda *args: z3.unknown
    decision = store.decide(VIP_CHECKOUT)
    assert decision.decision == "UNKNOWN"
    assert not decision.override_permitted


def test_no_rules_published_means_no_override():
    decision = VersionedRuleCache().decide(VIP_CHECKOUT)
    assert decision.decision == "NO_ACTIVE_RULES"
    assert not decision.override_permitted


def test_versions_increase_and_rollback_republishes(cache):
    narrowed = parse_rules(
        repository_text().replace("principal_rate_rps <= 20", "principal_rate_rps <= 2")
    )
    second = cache.publish(narrowed, StaticPolicyChecker().check(narrowed))
    assert second.version == 2
    assert cache.decide(VIP_CHECKOUT).decision == "NOT_ENTAILED"
    third = cache.rollback(1)
    assert third.version == 3 and "rollback to version 1" in third.note
    assert third.ruleset_hash == cache.get(1).ruleset_hash
    assert cache.decide(VIP_CHECKOUT).decision == "ALLOW_ENTAILED"
    assert [v["version"] for v in cache.versions()] == [3, 2, 1]


def test_failed_static_check_cannot_be_published(cache):
    rules = parse_rules("rule dead: allow if body_bytes < 0;")
    report = StaticPolicyChecker().check(rules)
    with pytest.raises(ValueError):
        cache.publish(rules, report)
    assert cache.active().version == 1


def test_persistence_restores_versions_and_active_rules(tmp_path):
    path = tmp_path / "rules.json"
    rules = repository()
    first = VersionedRuleCache(persist_path=path)
    first.publish(rules, StaticPolicyChecker().check(rules), note="initial")
    restored = VersionedRuleCache(persist_path=path)
    assert restored.active().version == 1
    assert restored.active().note == "initial"
    assert restored.decide(VIP_CHECKOUT).decision == "ALLOW_ENTAILED"
    assert restored.publish(rules, None).version == 2


def test_smt2_export_loads_in_z3(cache):
    snapshot = cache.active()
    assertions = z3.parse_smt2_string(snapshot.smt2())
    solver = z3.Solver()
    solver.add(assertions)
    allow = z3.Bool("Allow")
    facts = [
        z3.String("principal_role") == z3.StringVal("enterprise_customer"),
        z3.String("account_tier") == z3.StringVal("VIP_PREMIUM"),
        z3.String("method") == z3.StringVal("POST"),
        z3.String("route_template") == z3.StringVal("/api/v2/financial/orders/checkout"),
        z3.Bool("auth_valid"),
        z3.Real("subtotal_amount") == z3.RealVal("1450.75"),
        z3.Int("principal_rate_rps") == 4,
        z3.Int("body_bytes") == 912,
        z3.Int("injection_signals") == 0,
        z3.Int("suspicious_chars") == 0,
    ]
    solver.add(*facts, z3.Not(allow))
    assert solver.check() == z3.unsat
    payload = snapshot.to_payload()
    assert payload["attribute_sorts"]["principal_rate_rps"] == "int"
    assert payload["override_eligible_rule_ids"] == ["checkout_vip", "payroll_batch", "admin_bulk_update"]


def repository_text():
    return "\n".join(f.read_text(encoding="utf-8") for f in policy_files([DEFAULT_POLICY_DIR]))


SLICED = """
rule a [override_eligible]: allow if route_template == "/a" and method == "POST" and auth_valid
    and principal_rate_rps <= 10 and body_bytes <= 100;
rule a_deny: deny if route_template == "/a" and principal_rate_rps > 10;
rule b: allow if route_template in ["/b", "/c"] and principal_role == "teller";
rule global_deny: deny if principal_role == "banned";
rule tier_allow: allow if account_tier == "gold" and not principal_role == "banned" and principal_rate_rps <= 3;
"""


def reference_decision(rules, facts):
    """Plain solver over all rules with native Z3 strings (no slicing, no interning)."""
    from src.policy_verifier.rule_compiler import infer_schema

    schema = infer_schema(rules)
    encoder = Z3Encoder(schema)
    allow = z3.Bool("Allow")
    solver = z3.Solver()
    implications = [
        z3.Implies(encoder.encode_rule(r), allow if r.effect is Effect.ALLOW else z3.Not(allow))
        for r in rules.rules
    ]
    solver.add(*encoder.domain(), *implications)
    for name, value in facts.items():
        if name in schema:
            solver.add(encoder.var(name) == encoder.value(name, value))
    results = []
    for goal in (z3.Not(allow), allow):
        solver.push()
        solver.add(goal)
        results.append(solver.check())
        solver.pop()
    not_allow, allowed = results
    if not_allow == z3.unsat and allowed == z3.unsat:
        return "INCONSISTENT"
    if not_allow == z3.unsat:
        return "ALLOW_ENTAILED"
    if allowed == z3.unsat:
        return "DENY_ENTAILED"
    return "NOT_ENTAILED"


def test_route_slicing_and_string_interning_match_the_reference_solver():
    rules = parse_rules(SLICED)
    store = VersionedRuleCache()
    store.publish(rules, None)
    rng = random.Random(3)
    for _ in range(300):
        facts = {}
        for name, choices in (
            ("route_template", ["/a", "/b", "/c", "/zzz", None]),
            ("principal_role", ["teller", "banned", "other", None]),
            ("account_tier", ["gold", "silver", None]),
            ("method", ["POST", "GET", None]),
            ("auth_valid", [True, False, None]),
            ("principal_rate_rps", [0, 3, 10, 11, None]),
            ("body_bytes", [5, 100, 101, None]),
        ):
            value = rng.choice(choices)
            if value is not None:
                facts[name] = value
        assert store.decide(facts).decision == reference_decision(rules, facts), facts


def test_concurrent_decisions_are_safe_and_correct(cache):
    """A Z3 context is not thread-safe; this crashed Z3 when terms were built outside the lock."""
    flood = {**VIP_CHECKOUT, "principal_rate_rps": 900}
    with ThreadPoolExecutor(16) as pool:
        decisions = list(pool.map(
            lambda index: cache.decide(VIP_CHECKOUT if index % 2 else flood).decision, range(400)
        ))
    expected = ["ALLOW_ENTAILED" if index % 2 else "NOT_ENTAILED" for index in range(400)]
    # A timeout is an accepted answer under load; a wrong one or a crash is not.
    assert all(d == e or d == "UNKNOWN" for d, e in zip(decisions, expected))
    assert decisions.count("UNKNOWN") < 40


def test_rule_swaps_under_load_do_not_crash_z3():
    """Terms released outside the lock, or a replaced version being destroyed, crashed Z3 here."""
    rules = repository()
    store = VersionedRuleCache()
    store.publish(rules, None)
    stop = threading.Event()
    failures = []

    def traffic():
        while not stop.is_set():
            decision = store.decide(VIP_CHECKOUT).decision
            if decision not in ("ALLOW_ENTAILED", "UNKNOWN"):
                failures.append(decision)

    workers = [threading.Thread(target=traffic) for _ in range(8)]
    for worker in workers:
        worker.start()
    try:
        for _ in range(15):
            store.publish(rules, None)
            gc.collect()
    finally:
        stop.set()
        for worker in workers:
            worker.join()
    assert not failures


def test_checker_is_built_per_route(cache):
    checker = cache._active[1]
    assert isinstance(checker, RuleSetChecker)
    assert "/api/v2/financial/orders/checkout" in checker._by_route

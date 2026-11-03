import pytest

from src.policy_verifier.ci_check import DEFAULT_POLICY_DIR, load_ruleset, policy_files
from src.policy_verifier.lark_parser import PolicyDSLError, parse_rules, pretty
from src.policy_verifier.rule_ast import (
    CmpOp,
    Comparison,
    Effect,
    Not,
    Temporal,
    TemporalOp,
)
from src.policy_verifier.rule_compiler import (
    RuleCompileError,
    compile_ruleset,
    infer_schema,
    render_fol,
    render_ltlf,
)
from src.policy_verifier.run_dsl_evaluation import random_corpus

CHECKOUT = """
rule checkout_vip [override_eligible]:
    allow if role is "enterprise_customer" and tier == "VIP_PREMIUM" and method == "POST"
        and path == "/api/v2/financial/orders/checkout" and auth_valid
        and subtotal_amount at most 5000 and principal_rate <= 20 and body_bytes <= 65536;
"""


def test_controlled_english_and_aliases_parse_to_canonical_ast():
    rules = parse_rules(CHECKOUT)
    rule = rules.rules[0]
    assert rule.rule_id == "checkout_vip"
    assert rule.effect is Effect.ALLOW
    assert rule.override_eligible
    operands = rule.condition.operands
    assert operands[0] == Comparison("principal_role", CmpOp.EQ, "enterprise_customer")
    assert Comparison("subtotal_amount", CmpOp.LE, 5000) in operands
    assert Comparison("principal_rate_rps", CmpOp.LE, 20) in operands


def test_round_trip_is_exact_for_repository_and_generated_rules():
    repository = load_ruleset(
        [(str(f), f.read_text(encoding="utf-8")) for f in policy_files([DEFAULT_POLICY_DIR])]
    )
    assert parse_rules(pretty(repository)) == repository
    for ruleset in random_corpus(150, seed=7):
        assert parse_rules(pretty(ruleset)) == ruleset, pretty(ruleset)


def test_precedence_and_nesting_survive_round_trip():
    text = "rule x: allow if not (a and b) and (c or d or e) and not not f and (g or h and i);"
    rules = parse_rules(text)
    assert parse_rules(pretty(rules)) == rules
    assert isinstance(rules.rules[0].condition.operands[0], Not)


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("rule a: allow if", "outside the policy grammar"),
        ("Maybe admins should probably delete accounts.", "outside the policy grammar"),
        ("rule a: allow if and", "Reserved word"),
        ("rule a: allow if once(x)", "bounded [window=N]"),
        ("rule a [window=0]: allow if once(x)", "window must be between"),
        ("rule a [foo]: allow if x", "Unknown rule flag"),
        ("rule a [override_eligible=3]: allow if x", "takes no value"),
        ("rule a: allow if x; rule a: deny if y", "Duplicate rule id"),
    ],
)
def test_text_outside_the_grammar_is_rejected_not_guessed(text, fragment):
    with pytest.raises(PolicyDSLError, match=fragment.replace("[", r"\[")):
        parse_rules(text)


@pytest.mark.parametrize(
    "text, fragment",
    [
        ('rule a: allow if principal_role < "x";', "ordering"),
        ("rule a: allow if principal_rate_rps == true;", "is int but is used as bool"),
        ('rule a: allow if x == 1; rule b: deny if x == "y";', "is real but is used as string"),
        ('rule a: allow if account_tier in ["a", 1];', "mix types"),
        ("rule a: allow if ai_score < 0.5;", "must not depend on the AI score"),
        ('rule a: allow if method == "TRACE";', "not a valid method"),
    ],
)
def test_type_errors_are_reported(text, fragment):
    with pytest.raises(RuleCompileError, match=fragment):
        infer_schema(parse_rules(text))


def test_schema_maps_unified_context_fields_and_numeric_body_fields():
    schema = infer_schema(parse_rules(CHECKOUT))
    assert schema["principal_rate_rps"].type.value == "int"
    assert schema["principal_rate_rps"].source == "unified_context"
    assert schema["subtotal_amount"].type.value == "real"
    assert schema["subtotal_amount"].source == "numeric_fields"


def test_fol_and_ltlf_rendering():
    rules = parse_rules(
        CHECKOUT
        + """
        rule refund [window=50]:
            deny if path == "/refunds" and not once(path == "/orders/complete")
                and since(auth_valid, previously(method == "GET"));
        """
    )
    checkout, refund = rules.rules
    fol = render_fol(checkout)
    assert fol.startswith("∀r (principal_role(r) = \"enterprise_customer\" ∧")
    assert "principal_rate_rps(r) ≤ 20" in fol and fol.endswith("→ Allow(r))")
    assert render_ltlf(checkout) is None
    ltlf = render_ltlf(refund)
    assert '¬O(route_template(e) = "/orders/complete")' in ltlf
    assert "S Y(" in ltlf and "→ ¬Allow" in ltlf and "50 earlier events" in ltlf
    assert refund.condition.operands[1] == Not(
        Temporal(TemporalOp.ONCE, (Comparison("route_template", CmpOp.EQ, "/orders/complete"),))
    )


def test_compile_ruleset_returns_canonical_text_per_rule():
    schema, compiled = compile_ruleset(parse_rules(CHECKOUT))
    assert compiled[0].attributes == tuple(sorted(compiled[0].attributes))
    assert parse_rules(compiled[0].canonical_dsl).rules[0] == compiled[0].rule
    assert "auth_valid" in schema

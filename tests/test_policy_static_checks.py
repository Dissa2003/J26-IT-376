import pytest

from src.policy_verifier.lark_parser import parse_rules
from src.policy_verifier.static_checks import StaticPolicyChecker

ELIGIBLE = """
rule checkout_vip [override_eligible]:
    allow if principal_role == "enterprise_customer" and method == "POST"
        and route_template == "/checkout" and auth_valid
        and principal_rate_rps <= 20 and body_bytes <= 65536 and injection_signals == 0;
"""


def check(text, baseline=None):
    return StaticPolicyChecker().check(
        parse_rules(text), parse_rules(baseline) if baseline is not None else None
    )


def categories(report):
    return {(finding.category, tuple(finding.rule_ids)) for finding in report.findings}


def test_eligible_rule_passes_cleanly():
    report = check(ELIGIBLE)
    assert report.passed
    assert report.findings == []
    assert report.attribute_schema["principal_rate_rps"] == "int"


def test_dead_rule_is_blocking():
    report = check('rule dead: allow if principal_rate_rps < 0;\nrule also_dead: deny if body_bytes > 5 and body_bytes < 3;')
    assert not report.passed
    assert categories(report) == {("dead_rule", ("dead",)), ("dead_rule", ("also_dead",))}


def test_overlapping_allow_and_deny_is_a_contradiction_with_witness():
    report = check(
        ELIGIBLE + 'rule deny_flood: deny if route_template == "/checkout" and principal_rate_rps > 10;'
    )
    assert not report.passed
    (finding,) = [f for f in report.findings if f.category == "contradiction"]
    assert finding.rule_ids == ["checkout_vip", "deny_flood"]
    assert 10 < finding.witness["principal_rate_rps"] <= 20
    assert finding.witness["route_template"] == "/checkout"


def test_rule_fully_inside_an_opposite_rule_is_shadowed():
    report = check(
        ELIGIBLE
        + 'rule deny_one: deny if principal_role == "enterprise_customer" and route_template == "/checkout" '
        'and method == "POST" and auth_valid and principal_rate_rps == 3 and body_bytes == 10 and injection_signals == 0;'
    )
    assert ("shadowed", ("deny_one", "checkout_vip")) in categories(report)
    assert not report.passed


def test_same_effect_subsumption_is_only_a_warning():
    report = check(
        ELIGIBLE
        + 'rule narrower: allow if route_template == "/checkout" and principal_role == "enterprise_customer" '
        'and method == "POST" and auth_valid and principal_rate_rps <= 5 and body_bytes <= 10 and injection_signals == 0;'
    )
    assert report.passed
    assert ("redundant", ("narrower", "checkout_vip")) in categories(report)


def test_disjoint_rules_are_not_conflicts():
    report = check(
        ELIGIBLE
        + 'rule deny_other_route: deny if route_template == "/admin";\n'
        + 'rule deny_unauth: deny if route_template == "/checkout" and not auth_valid;\n'
        + 'rule deny_fast: deny if route_template == "/checkout" and principal_rate_rps > 20;'
    )
    assert report.passed, report.findings
    assert report.pairs_skipped_by_prefilter >= 1


def test_temporal_rules_with_complementary_history_are_disjoint():
    report = check(
        """
        rule refund_needs_order [window=10]:
            deny if route_template == "/refunds" and not once(route_template == "/orders/complete");
        rule refund_after_order [window=10]:
            allow if route_template == "/refunds" and once(route_template == "/orders/complete");
        """
    )
    assert report.passed, report.findings


def test_temporal_overlap_is_found_through_history():
    report = check(
        """
        rule a [window=3]: deny if route_template == "/r" and previously(route_template == "/x");
        rule b [window=3]: allow if route_template == "/r" and once(route_template == "/x");
        """
    )
    (finding,) = [f for f in report.findings if f.category in ("contradiction", "shadowed")]
    assert finding.witness["route_template@1"] == "/x"


@pytest.mark.parametrize(
    "condition, missing",
    [
        ('method == "POST" and route_template == "/c" and auth_valid and body_bytes <= 9', "per-principal rate"),
        ('method == "POST" and route_template == "/c" and auth_valid and principal_rate_rps <= 9', "payload size"),
        ('method == "POST" and auth_valid and principal_rate_rps <= 9 and body_bytes <= 9', "single route_template"),
        ('method in ["POST", "PUT"] and route_template == "/c" and auth_valid and principal_rate_rps <= 9 '
         "and body_bytes <= 9", "single method"),
        ('method == "POST" and route_template == "/c" and principal_rate_rps <= 9 and body_bytes <= 9', "auth_valid"),
        ('method == "POST" and route_template == "/c" and auth_valid and body_bytes <= 9 '
         "and (principal_rate_rps <= 9 or principal_role == \"x\")", "per-principal rate"),
        ('method == "POST" and route_template == "/c" and auth_valid and principal_rate_rps <= 9 '
         "and body_bytes <= 9", "injection signals"),
    ],
)
def test_override_eligibility_lint(condition, missing):
    if missing != "injection signals":
        condition += " and injection_signals == 0"
    report = check(f"rule r [override_eligible]: allow if {condition};")
    (finding,) = [f for f in report.findings if f.category == "override_ineligible"]
    assert missing in finding.message
    assert not report.passed


def test_lint_accepts_bounds_and_pins_that_are_not_top_level_conjuncts():
    report = check(
        'rule r [override_eligible]: allow if (method == "POST" and route_template == "/c") and auth_valid '
        "and injection_signals <= 0 "
        "and ((principal_rate_rps <= 9 and body_bytes <= 9) or (principal_rate_rps <= 3 and body_bytes <= 99));"
    )
    assert report.passed, report.findings


def test_deny_rules_cannot_be_override_eligible():
    report = check('rule r [override_eligible]: deny if route_template == "/c";')
    assert any("only allow rules" in f.message for f in report.findings)


def test_privilege_widening_against_baseline():
    baseline = ELIGIBLE
    widened = ELIGIBLE.replace("principal_rate_rps <= 20", "principal_rate_rps <= 50")
    report = check(widened, baseline)
    (finding,) = [f for f in report.findings if f.category == "privilege_widening"]
    assert finding.severity == "blocking"
    assert 20 < finding.witness["principal_rate_rps"] <= 50
    assert not report.passed

    approved = widened.replace("[override_eligible]", "[override_eligible, approved_widening]")
    report = check(approved, baseline)
    (finding,) = [f for f in report.findings if f.category == "privilege_widening"]
    assert finding.severity == "info"
    assert report.passed


def test_narrowing_and_removing_a_deny_are_judged_against_the_baseline():
    narrowed = ELIGIBLE.replace("principal_rate_rps <= 20", "principal_rate_rps <= 5")
    assert check(narrowed, ELIGIBLE).passed
    with_deny = ELIGIBLE + 'rule deny_unauth: deny if route_template == "/x";'
    reopened = 'rule open_x: allow if route_template == "/x";'
    report = check(reopened, with_deny)
    assert ("privilege_widening", ("open_x",)) in categories(report)


def test_undeclared_attribute_warns():
    report = check('rule r: allow if loyalty_flag == "gold";')
    assert ("undeclared_attribute", ("r",)) in categories(report)
    assert report.passed

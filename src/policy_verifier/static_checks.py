"""Static (pre-deployment) verification of DSL rule sets with Z3.

Rule semantics: an ``allow`` rule asserts ``cond -> Allow(r)`` and a ``deny``
rule asserts ``cond -> not Allow(r)``. Checks, all over the attribute domain:

* dead rule        - ``cond`` is unsatisfiable; the rule can never apply.
* contradiction    - an allow and a deny condition overlap. For such a request
                     the policy is inconsistent, and an inconsistent premise set
                     entails everything (including Allow), so it blocks a merge.
* shadowed         - a rule's whole condition lies inside a rule with the
                     opposite effect (a contradiction that removes the rule).
* redundant        - a rule's condition lies inside a rule with the same effect.
* privilege widening - against a baseline, a request becomes allowed that the
                     baseline did not allow. Blocking unless the rule carries
                     ``approved_widening``.
* override eligibility lint - an ``override_eligible`` rule must be an allow
                     rule, require ``auth_valid``, pin route and method, and put
                     a finite upper bound on per-principal rate, body size and
                     injection signals (safety principle 3).

Any solver ``unknown`` is reported as a blocking ``undecided`` finding.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any, Literal

import z3
from pydantic import BaseModel, Field

from .rule_ast import (
    BoolAttr,
    CmpOp,
    Comparison,
    Effect,
    Expr,
    Membership,
    Not,
    Rule,
    RuleSet,
    And,
    attributes_of,
)
from .rule_compiler import (
    INJECTION_ATTRIBUTE,
    METHOD_ATTRIBUTE,
    PAYLOAD_ATTRIBUTE,
    RATE_ATTRIBUTE,
    ROUTE_ATTRIBUTE,
    AttributeSpec,
    AttrType,
    Z3Encoder,
    infer_schema,
)

Category = Literal[
    "dead_rule",
    "contradiction",
    "shadowed",
    "redundant",
    "privilege_widening",
    "override_ineligible",
    "undeclared_attribute",
    "undecided",
]
Severity = Literal["blocking", "warning", "info"]

DEFAULT_TIMEOUT_MS = 2000


class StaticFinding(BaseModel):
    category: Category
    severity: Severity
    rule_ids: list[str]
    message: str
    witness: dict[str, Any] | None = None


class StaticCheckReport(BaseModel):
    passed: bool
    rule_count: int
    baseline_rule_count: int | None = None
    findings: list[StaticFinding] = Field(default_factory=list)
    attribute_schema: dict[str, str] = Field(default_factory=dict)
    pairs_checked: int = 0
    pairs_skipped_by_prefilter: int = 0
    execution_time_ms: float = 0.0

    def blocking(self) -> list[StaticFinding]:
        return [finding for finding in self.findings if finding.severity == "blocking"]


def _top_conjuncts(expr: Expr) -> tuple[Expr, ...]:
    return expr.operands if isinstance(expr, And) else (expr,)


def pins(rule: Rule) -> dict[str, frozenset[Any]]:
    """Values an attribute must take for the rule to apply (top-level conjuncts only).

    Used only to skip pairs that cannot overlap; it is sound because every
    top-level conjunct is a necessary condition on the current request.
    """
    found: dict[str, frozenset[Any]] = {}

    def restrict(attribute: str, values: frozenset[Any]) -> None:
        found[attribute] = found[attribute] & values if attribute in found else values

    for conjunct in _top_conjuncts(rule.condition):
        if isinstance(conjunct, Comparison) and conjunct.op is CmpOp.EQ:
            restrict(conjunct.attribute, frozenset({_pin_key(conjunct.value)}))
        elif isinstance(conjunct, Membership):
            restrict(conjunct.attribute, frozenset(_pin_key(v) for v in conjunct.values))
        elif isinstance(conjunct, BoolAttr):
            restrict(conjunct.attribute, frozenset({True}))
        elif isinstance(conjunct, Not) and isinstance(conjunct.operand, BoolAttr):
            restrict(conjunct.operand.attribute, frozenset({False}))
    return found


def _pin_key(value: Any) -> Any:
    # 1 and 1.0 denote the same number; True must not collide with 1.
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", float(value))
    return ("str", value)


def _has_upper_bound(conjuncts: tuple[Expr, ...], attribute: str) -> bool:
    return any(
        isinstance(c, Comparison)
        and c.attribute == attribute
        and c.op in (CmpOp.LE, CmpOp.LT, CmpOp.EQ)
        and not isinstance(c.value, (bool, str))
        for c in conjuncts
    )


def _disjoint_by_pins(left: dict[str, frozenset[Any]], right: dict[str, frozenset[Any]]) -> bool:
    return any(not (values & right[attr]) for attr, values in left.items() if attr in right)


def model_values(
    model: z3.ModelRef, variables: dict[str, z3.ExprRef], encoder: Z3Encoder | None = None
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for name, variable in sorted(variables.items()):
        assigned = model.eval(variable, model_completion=False)
        if assigned.eq(variable):
            continue
        value = z3_to_python(assigned)
        values[name] = encoder.decode(name.split("@")[0], value) if encoder else value
    return values


def z3_to_python(value: z3.ExprRef) -> Any:
    if z3.is_true(value):
        return True
    if z3.is_false(value):
        return False
    if z3.is_string_value(value):
        return value.as_string()
    if z3.is_int_value(value):
        return value.as_long()
    if z3.is_rational_value(value):
        fraction = value.as_fraction()
        return int(fraction) if fraction.denominator == 1 else float(fraction)
    if z3.is_algebraic_value(value):
        return float(value.approx(10).as_decimal(10).rstrip("?"))
    return str(value)


class StaticPolicyChecker:
    def __init__(self, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> None:
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        self.timeout_ms = timeout_ms

    def check(self, rules: RuleSet, baseline: RuleSet | None = None) -> StaticCheckReport:
        started = time.perf_counter()
        everything = list(rules.rules) + (list(baseline.rules) if baseline else [])
        schema = infer_schema(everything)
        window = max((rule.window or 0 for rule in everything), default=0)
        encoder = Z3Encoder.interning(schema, everything, window)
        conditions = {rule.rule_id: encoder.encode_rule(rule) for rule in rules.rules}
        baseline_conditions = (
            [(rule, encoder.encode_rule(rule)) for rule in baseline.rules] if baseline else []
        )
        solver = z3.Solver()
        solver.set("timeout", self.timeout_ms)
        solver.add(*encoder.domain())
        variables = encoder.variables()

        findings: list[StaticFinding] = []
        findings.extend(_undeclared(rules, schema))

        def query(*formulas: z3.BoolRef) -> tuple[z3.CheckSatResult, dict[str, Any] | None]:
            solver.push()
            try:
                solver.add(*formulas)
                result = solver.check()
                witness = model_values(solver.model(), variables, encoder) if result == z3.sat else None
                return result, witness
            finally:
                solver.pop()

        def undecided(rule_ids: list[str], what: str) -> StaticFinding:
            return StaticFinding(
                category="undecided",
                severity="blocking",
                rule_ids=rule_ids,
                message=f"Z3 returned unknown while checking {what} within {self.timeout_ms} ms",
            )

        live: list[Rule] = []
        for rule in rules.rules:
            result, _ = query(conditions[rule.rule_id])
            if result == z3.unsat:
                findings.append(StaticFinding(
                    category="dead_rule",
                    severity="blocking",
                    rule_ids=[rule.rule_id],
                    message=f"Rule {rule.rule_id!r} can never apply: its condition is unsatisfiable over the attribute domain",
                ))
            elif result == z3.unknown:
                findings.append(undecided([rule.rule_id], f"whether {rule.rule_id!r} is dead"))
            else:
                live.append(rule)

        pairs_checked = 0
        pairs_skipped = 0
        rule_pins = {rule.rule_id: pins(rule) for rule in live}
        for left, right in _candidate_pairs(live, rule_pins):
            if _disjoint_by_pins(rule_pins[left.rule_id], rule_pins[right.rule_id]):
                pairs_skipped += 1
                continue
            pairs_checked += 1
            findings.extend(
                self._check_pair(left, right, conditions, query, undecided)
            )
        # Pairs never generated (different pinned routes) are skipped too.
        pairs_skipped = len(live) * (len(live) - 1) // 2 - pairs_checked

        for rule in rules.rules:
            if rule.override_eligible:
                findings.extend(self._lint_override(rule, schema, encoder, conditions, query))

        if baseline is not None:
            findings.extend(
                self._widening(rules, baseline_conditions, conditions, query, undecided)
            )

        return StaticCheckReport(
            passed=not any(finding.severity == "blocking" for finding in findings),
            rule_count=len(rules.rules),
            baseline_rule_count=len(baseline.rules) if baseline else None,
            findings=findings,
            attribute_schema={name: spec.type.value for name, spec in sorted(schema.items())},
            pairs_checked=pairs_checked,
            pairs_skipped_by_prefilter=pairs_skipped,
            execution_time_ms=(time.perf_counter() - started) * 1000,
        )

    @staticmethod
    def _check_pair(left: Rule, right: Rule, conditions, query, undecided) -> list[StaticFinding]:
        a, b = conditions[left.rule_id], conditions[right.rule_id]
        ids = [left.rule_id, right.rule_id]
        result, witness = query(a, b)
        if result == z3.unknown:
            return [undecided(ids, f"overlap of {ids[0]!r} and {ids[1]!r}")]
        if result == z3.unsat:
            return []
        left_inside, _ = query(a, z3.Not(b))
        right_inside, _ = query(b, z3.Not(a))
        if z3.unknown in (left_inside, right_inside):
            return [undecided(ids, f"containment of {ids[0]!r} and {ids[1]!r}")]
        opposite = left.effect is not right.effect
        if left_inside == z3.unsat or right_inside == z3.unsat:
            inner, outer = (left, right) if left_inside == z3.unsat else (right, left)
            if opposite:
                return [StaticFinding(
                    category="shadowed",
                    severity="blocking",
                    rule_ids=[inner.rule_id, outer.rule_id],
                    message=(
                        f"Every request matched by {inner.effect.value} rule {inner.rule_id!r} is also "
                        f"matched by {outer.effect.value} rule {outer.rule_id!r}; the rules contradict "
                        f"on all of {inner.rule_id!r}"
                    ),
                    witness=witness,
                )]
            return [StaticFinding(
                category="redundant",
                severity="warning",
                rule_ids=[inner.rule_id, outer.rule_id],
                message=f"Rule {inner.rule_id!r} is subsumed by {outer.rule_id!r} with the same effect",
            )]
        if opposite:
            return [StaticFinding(
                category="contradiction",
                severity="blocking",
                rule_ids=ids,
                message=(
                    f"Rules {ids[0]!r} and {ids[1]!r} allow and deny the same request; the policy is "
                    "inconsistent for it and would entail any decision"
                ),
                witness=witness,
            )]
        return []

    def _lint_override(self, rule, schema, encoder, conditions, query) -> list[StaticFinding]:
        # Each property first tries a sound syntactic check on the top-level
        # conjuncts (they hold for every matching request) and only falls back
        # to Z3 when that does not settle it.
        condition = conditions[rule.rule_id]
        conjuncts = _top_conjuncts(rule.condition)
        rule_pins = pins(rule)
        problems: list[str] = []
        if rule.effect is not Effect.ALLOW:
            problems.append("only allow rules can be override_eligible")
        for attribute, label in (
            (RATE_ATTRIBUTE, "per-principal rate"),
            (PAYLOAD_ATTRIBUTE, "payload size"),
            (INJECTION_ATTRIBUTE, "injection signals"),
        ):
            if _has_upper_bound(conjuncts, attribute):
                continue
            if self._upper_bound(condition, encoder, attribute, schema) is None:
                problems.append(f"it must put a finite upper bound on {label} ({attribute})")
        for attribute in (ROUTE_ATTRIBUTE, METHOD_ATTRIBUTE):
            if len(rule_pins.get(attribute, ())) == 1:
                continue
            if not self._pinned(condition, encoder, attribute, schema, query):
                problems.append(f"it must fix a single {attribute}")
        if rule_pins.get("auth_valid") == frozenset({True}):
            pass
        elif "auth_valid" not in schema:
            problems.append("it must require auth_valid")
        else:
            result, _ = query(condition, z3.Not(encoder.var("auth_valid")))
            if result != z3.unsat:
                problems.append("it must require auth_valid")
        if not problems:
            return []
        return [StaticFinding(
            category="override_ineligible",
            severity="blocking",
            rule_ids=[rule.rule_id],
            message=f"Rule {rule.rule_id!r} is marked override_eligible but " + "; ".join(problems),
        )]

    def _upper_bound(self, condition, encoder, attribute, schema) -> float | None:
        if attribute not in schema or schema[attribute].type not in (AttrType.INT, AttrType.REAL):
            return None
        optimizer = z3.Optimize()
        optimizer.set("timeout", self.timeout_ms)
        variable = encoder.var(attribute)
        optimizer.add(*encoder.domain(), condition)
        handle = optimizer.maximize(variable)
        if optimizer.check() != z3.sat:
            return None
        upper = handle.upper()
        if "oo" in str(upper) or "epsilon" in str(upper):
            return None
        return z3_to_python(upper)

    @staticmethod
    def _pinned(condition, encoder, attribute, schema, query) -> bool:
        if attribute not in schema:
            return False
        variable = encoder.var(attribute)
        result, witness = query(condition)
        if result != z3.sat or witness is None or attribute not in witness:
            return False
        value = encoder.value(attribute, witness[attribute])
        if z3.is_int_value(value) and value.as_long() < 0:
            return False  # the witness is no literal, so the rule does not name one value
        other, _ = query(condition, variable != value)
        return other == z3.unsat

    @staticmethod
    def _widening(rules, baseline_conditions, conditions, query, undecided) -> list[StaticFinding]:
        old_allow = [c for rule, c in baseline_conditions if rule.effect is Effect.ALLOW]
        old_deny = [c for rule, c in baseline_conditions if rule.effect is Effect.DENY]
        false = z3.BoolVal(False)
        old_allowed = z3.And(z3.Or(false, *old_allow), z3.Not(z3.Or(false, *old_deny)))
        new_deny = z3.Or(false, *(conditions[r.rule_id] for r in rules.rules if r.effect is Effect.DENY))
        findings: list[StaticFinding] = []
        for rule in rules.rules:
            if rule.effect is not Effect.ALLOW:
                continue
            result, witness = query(conditions[rule.rule_id], z3.Not(new_deny), z3.Not(old_allowed))
            if result == z3.unknown:
                findings.append(undecided([rule.rule_id], f"privilege widening by {rule.rule_id!r}"))
            elif result == z3.sat:
                scope = {
                    key: witness[key]
                    for key in ("principal_role", ROUTE_ATTRIBUTE, METHOD_ATTRIBUTE)
                    if witness and key in witness
                }
                findings.append(StaticFinding(
                    category="privilege_widening",
                    severity="info" if rule.approved_widening else "blocking",
                    rule_ids=[rule.rule_id],
                    message=(
                        f"Rule {rule.rule_id!r} allows requests the baseline did not allow"
                        + (f" (e.g. {scope})" if scope else "")
                        + ("; approved by the approved_widening flag" if rule.approved_widening
                           else "; add approved_widening after review to accept it")
                    ),
                    witness=witness,
                ))
        return findings


def _candidate_pairs(rules: list[Rule], rule_pins: dict[str, dict[str, frozenset[Any]]]) -> Iterable[tuple[Rule, Rule]]:
    """Pairs that might overlap, bucketed by pinned route so large sets stay tractable."""
    by_route: dict[Any, list[int]] = {}
    unpinned: list[int] = []
    for index, rule in enumerate(rules):
        routes = rule_pins[rule.rule_id].get(ROUTE_ATTRIBUTE)
        if routes is None:
            unpinned.append(index)
        else:
            for route in routes:
                by_route.setdefault(route, []).append(index)
    seen: set[tuple[int, int]] = set()
    for index, rule in enumerate(rules):
        routes = rule_pins[rule.rule_id].get(ROUTE_ATTRIBUTE)
        if routes is None:
            candidates: Iterable[int] = range(index + 1, len(rules))
        else:
            candidates = [j for route in routes for j in by_route[route]] + unpinned
        for other in candidates:
            if other <= index:
                continue
            key = (index, other)
            if key in seen:
                continue
            seen.add(key)
            yield rule, rules[other]


def _undeclared(rules: RuleSet, schema: dict[str, AttributeSpec]) -> list[StaticFinding]:
    findings = []
    for name, spec in sorted(schema.items()):
        if spec.source != "undeclared":
            continue
        users = [rule.rule_id for rule in rules.rules if name in attributes_of(rule.condition)]
        findings.append(StaticFinding(
            category="undeclared_attribute",
            severity="warning",
            rule_ids=users,
            message=(
                f"Attribute {name!r} is not a UnifiedContext v2 field; C1 does not supply it, "
                "so a condition that requires it can never be proven at runtime"
            ),
        ))
    return findings

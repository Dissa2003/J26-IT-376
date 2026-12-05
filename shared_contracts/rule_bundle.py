"""Portable verified rule set (C2 -> C4) and the entailment checker that consumes it.

C2 compiles and statically verifies rules, then publishes a :class:`RuleBundle`.
Each rule travels as SMT-LIB 2, so a consumer needs Z3 and this module but not
the policy compiler. String attributes are interned to integer codes: rules only
compare strings with literals for (in)equality, so this gives the same answers
as the string theory while keeping every query in linear integer arithmetic.

:class:`BundleChecker` implements the runtime query of the research doc
(Section 7.4): pre-warmed solvers with the rule base in a base frame and, per
request, ``push`` -> facts -> ``check`` -> ``pop`` under a hard timeout. Allow is
entailed only when ``Phi and F and not Allow`` is UNSAT *and* ``Phi and F`` is
consistent. A missing attribute stays free, so it can never help prove Allow.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import z3
from pydantic import BaseModel, Field

RUNTIME_TIMEOUT_MS = 5
OTHER_STRING_CODE = -1
_FLATTENED_GROUPS = ("numeric_fields", "structure")

Decision = Literal[
    "ALLOW_ENTAILED",
    "DENY_ENTAILED",
    "NOT_ENTAILED",
    "INCONSISTENT",
    "UNKNOWN",
    "INVALID_FACTS",
    "NO_ACTIVE_RULES",
]


class BundleRule(BaseModel):
    rule_id: str
    effect: Literal["allow", "deny"]
    override_eligible: bool = False
    routes: list[str] | None = Field(
        default=None, description="Route literals the rule is pinned to; null means any route."
    )
    window: int = 0
    variables: list[str] = Field(default_factory=list)
    alignment_tokens: list[str] = Field(default_factory=list)
    domain_smt2: str = ""
    implication_smt2: str


class RuleBundle(BaseModel):
    version: int
    ruleset_hash: str
    window: int = 0
    attribute_sorts: dict[str, str]
    attribute_aliases: dict[str, str] = Field(default_factory=dict)
    string_codes: dict[str, dict[str, int]] = Field(default_factory=dict)
    rules: list[BundleRule]


class EntailmentDecision(BaseModel):
    decision: Decision
    override_permitted: bool
    rule_version: int | None = None
    ruleset_hash: str | None = None
    supporting_rule_ids: list[str] = Field(default_factory=list)
    ignored_facts: list[str] = Field(default_factory=list)
    explanation: str
    solver_time_ms: float = 0.0
    queue_time_ms: float = 0.0


def _rule_literal(rule_id: str) -> str:
    return f"rule:{rule_id}"


def _core_rule_ids(solver: z3.Solver) -> list[str]:
    prefix = _rule_literal("")
    return sorted(str(item)[len(prefix):] for item in solver.unsat_core() if str(item).startswith(prefix))


def _flatten(event: Mapping[str, Any]) -> dict[str, Any]:
    flat = {key: value for key, value in event.items() if key not in _FLATTENED_GROUPS}
    for group in _FLATTENED_GROUPS:
        nested = event.get(group)
        if isinstance(nested, Mapping):
            for key, value in nested.items():
                flat.setdefault(key, value)
    return flat


def _check_type(attribute: str, sort: str, value: Any) -> None:
    ok = {
        "string": isinstance(value, str),
        "bool": isinstance(value, bool),
        "int": (isinstance(value, int) and not isinstance(value, bool))
        or (isinstance(value, float) and math.isfinite(value) and value.is_integer()),
        "real": isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
    }[sort]
    if not ok:
        raise ValueError(f"Fact {attribute!r} must be {sort}, got {value!r}")


class _Slice:
    """One pre-warmed solver over a subset of the rules, in its own Z3 context.

    A private context per slice keeps each solver's internal tables sized to its
    own rules (Z3 indexes them by term id, so a context shared with a large rule
    base makes every solver slow) and keeps slices independent of other threads.
    """

    def __init__(self, bundle: RuleBundle, rules: Sequence[BundleRule], timeout_ms: int) -> None:
        self.ctx = z3.Context()
        self.bundle = bundle
        self.window = max((rule.window for rule in rules), default=0)
        self.allow = z3.Bool("Allow", ctx=self.ctx)
        self.solver = z3.Solver(ctx=self.ctx)
        self.solver.set("unsat_core", True)
        self.variables: set[str] = set()
        self.literals: list[z3.BoolRef] = []
        self.eligible_literals: list[z3.BoolRef] = []
        self.eligible_ids = {rule.rule_id for rule in rules if rule.override_eligible}
        for rule in rules:
            self.variables.update(rule.variables)
            if rule.domain_smt2:
                self.solver.add(z3.parse_smt2_string(rule.domain_smt2, ctx=self.ctx))
            literal = z3.Bool(_rule_literal(rule.rule_id), ctx=self.ctx)
            self.solver.add(
                z3.Implies(literal, z3.And(*z3.parse_smt2_string(rule.implication_smt2, ctx=self.ctx)))
            )
            self.literals.append(literal)
            # Deny rules stay in force for the eligibility query: they keep it consistent.
            if rule.override_eligible or rule.effect == "deny":
                self.eligible_literals.append(literal)
        self.lock = threading.Lock()
        self._prewarm(timeout_ms)

    def _term(self, name: str, sort: str) -> z3.ExprRef:
        factory = {"string": z3.Int, "int": z3.Int, "real": z3.Real, "bool": z3.Bool}[sort]
        return factory(name, ctx=self.ctx)

    def _value(self, attribute: str, sort: str, value: Any) -> z3.ExprRef:
        if sort == "string":
            code = self.bundle.string_codes.get(attribute, {}).get(str(value), OTHER_STRING_CODE)
            return z3.IntVal(code, ctx=self.ctx)
        if sort == "bool":
            return z3.BoolVal(bool(value), ctx=self.ctx)
        if sort == "int":
            return z3.IntVal(int(value), ctx=self.ctx)
        return z3.RealVal(str(value), ctx=self.ctx)

    def _prewarm(self, timeout_ms: int) -> None:
        """Run the queries once on representative facts.

        The first query on a solver is far slower than later ones, so it is paid
        here, without the runtime timeout, instead of on a real request.
        """
        samples = {"string": "", "bool": True, "int": 0, "real": 0}
        facts = [
            self._term(attribute, sort) == self._value(attribute, sort, samples[sort])
            for attribute, sort in self.bundle.attribute_sorts.items()
            if attribute in self.variables
        ]
        self.solver.set("timeout", max(timeout_ms, 10_000))
        self.solver.check()
        for goal in (z3.Not(self.allow), self.allow):
            self.solver.push()
            self.solver.add(*facts)
            self.solver.check(*self.literals, goal)
            self.solver.pop()
        self.solver.set("timeout", timeout_ms)

    def ground(self, events: Sequence[Mapping[str, Any]]) -> list[z3.BoolRef]:
        constraints: list[z3.BoolRef] = []
        sorts = self.bundle.attribute_sorts
        events = events[: self.window + 1]
        for offset, event in enumerate(events):
            for attribute, value in event.items():
                name = attribute if offset == 0 else f"{attribute}@{offset}"
                if name in self.variables:
                    sort = sorts[attribute]
                    constraints.append(self._term(name, sort) == self._value(attribute, sort, value))
        seen = len(events) - 1
        for offset in range(1, self.window + 1):
            name = f"__present@{offset}"
            if name in self.variables:
                present = z3.Bool(name, ctx=self.ctx)
                constraints.append(present if offset <= seen else z3.Not(present))
        return constraints

    def check(
        self, events: Sequence[Mapping[str, Any]]
    ) -> tuple[z3.CheckSatResult, z3.CheckSatResult, list[str], bool, float, float]:
        """Results for ``facts and not Allow`` and ``facts and Allow``, the proof's rules,
        whether the proof holds using only override-eligible allow rules, and the time
        spent queueing for this solver and inside it (ms)."""
        queued = time.perf_counter()
        # A Z3 context is not thread-safe, and that includes releasing a term, which changes
        # its reference count. So terms are built and also dropped under the lock.
        with self.lock:
            started = time.perf_counter()
            constraints = self.ground(events)
            self.solver.push()
            try:
                self.solver.add(*constraints)
                del constraints
                not_allow = self.solver.check(*self.literals, z3.Not(self.allow))
                core = _core_rule_ids(self.solver) if not_allow == z3.unsat else []
                allow = self.solver.check(*self.literals, self.allow)
                if allow == z3.unsat and not_allow == z3.sat:
                    core = _core_rule_ids(self.solver)
                eligible = False
                if not_allow == z3.unsat and allow == z3.sat:
                    eligible = bool(core) and set(core) <= self.eligible_ids
                    if not eligible and self.eligible_ids:
                        result = self.solver.check(*self.eligible_literals, z3.Not(self.allow))
                        if result == z3.unsat:
                            core, eligible = _core_rule_ids(self.solver), True
            finally:
                self.solver.pop()
            finished = time.perf_counter()
        return not_allow, allow, core, eligible, (started - queued) * 1000, (finished - started) * 1000


class BundleChecker:
    """Thread-safe entailment checker for one rule bundle.

    The rule base is sliced by pinned route: for a request on route ``p`` the
    solver holds only the rules pinned to ``p`` plus rules that pin no route. A
    rule pinned to another route has a condition that is false under the request's
    route fact, so its implication is vacuous and dropping it cannot change any
    entailment. A request without a route uses all rules.
    """

    ROUTE_ATTRIBUTE = "route_template"

    def __init__(self, bundle: RuleBundle, timeout_ms: int = RUNTIME_TIMEOUT_MS) -> None:
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        self.bundle = bundle
        self.timeout_ms = timeout_ms
        unpinned = [rule for rule in bundle.rules if rule.routes is None]
        by_route: dict[str, list[BundleRule]] = {}
        for rule in bundle.rules:
            for route in rule.routes or ():
                by_route.setdefault(route, []).append(rule)
        self._all_rules = _Slice(bundle, bundle.rules, timeout_ms)
        self._unpinned = _Slice(bundle, unpinned, timeout_ms)
        self._by_route = {
            route: _Slice(bundle, pinned + unpinned, timeout_ms) for route, pinned in by_route.items()
        }

    def slices(self) -> list[_Slice]:
        return [self._all_rules, self._unpinned, *self._by_route.values()]

    def _slice_for(self, facts: Mapping[str, Any]) -> _Slice:
        route = facts.get(self.ROUTE_ATTRIBUTE)
        if not isinstance(route, str):
            return self._all_rules
        return self._by_route.get(route, self._unpinned)

    def decide(
        self,
        facts: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]] = (),
    ) -> EntailmentDecision:
        """Decide one request. ``history`` is most-recent-first earlier session events."""
        bundle = self.bundle
        base = {"rule_version": bundle.version, "ruleset_hash": bundle.ruleset_hash}
        try:
            events, ignored = self._normalise(facts, history)
        except ValueError as exc:
            return EntailmentDecision(
                decision="INVALID_FACTS", override_permitted=False, explanation=str(exc), **base
            )
        selected = self._slice_for(events[0])
        not_allow, allow, core, eligible, queued, elapsed = selected.check(events)
        common = {"ignored_facts": ignored, "solver_time_ms": elapsed, "queue_time_ms": queued, **base}
        if z3.unknown in (not_allow, allow):
            return EntailmentDecision(
                decision="UNKNOWN", override_permitted=False, **common,
                explanation=f"Z3 returned unknown within {self.timeout_ms} ms; no override",
            )
        if not_allow == z3.unsat and allow == z3.unsat:
            return EntailmentDecision(
                decision="INCONSISTENT", override_permitted=False, **common,
                explanation="The request facts contradict the rule base or attribute domain; no override",
            )
        if not_allow == z3.unsat:
            return EntailmentDecision(
                decision="ALLOW_ENTAILED", override_permitted=eligible, supporting_rule_ids=core, **common,
                explanation=(
                    "Rules and facts with not Allow are unsatisfiable: Allow is entailed"
                    if eligible
                    else "Allow is entailed, but not by override_eligible rules alone; no override"
                ),
            )
        if allow == z3.unsat:
            return EntailmentDecision(
                decision="DENY_ENTAILED", override_permitted=False, supporting_rule_ids=core, **common,
                explanation="Rules and facts with Allow are unsatisfiable: an explicit deny applies",
            )
        return EntailmentDecision(
            decision="NOT_ENTAILED", override_permitted=False, **common,
            explanation="Allow is not entailed by the rules and facts; the AI decision stands",
        )

    def _normalise(
        self, facts: Mapping[str, Any], history: Sequence[Mapping[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Canonical, type-checked events (current first); unknown fact names are reported."""
        aliases = self.bundle.attribute_aliases
        sorts = self.bundle.attribute_sorts
        events: list[dict[str, Any]] = []
        ignored: list[str] = []
        for offset, event in enumerate([facts, *list(history)[: self.bundle.window]]):
            typed: dict[str, Any] = {}
            for name, value in _flatten(event).items():
                attribute = aliases.get(name, name)
                sort = sorts.get(attribute)
                if sort is None:
                    if offset == 0:
                        ignored.append(name)
                    continue
                _check_type(attribute, sort, value)
                typed[attribute] = value
            events.append(typed)
        return events, sorted(ignored)

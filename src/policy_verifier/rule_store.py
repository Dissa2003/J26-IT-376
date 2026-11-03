"""Versioned rule cache and entailment checker for verified DSL rule sets.

Only rule sets whose static check passed are published. Each publish gets a
new monotonically increasing version and an immutable snapshot; the active
snapshot is swapped atomically, so a reader always sees one whole version.

``RuleSetChecker`` is the reference implementation of the runtime query in
the research doc (Section 7.4): a solver per snapshot with the rule base and
domain asserted once in a base frame, and per request ``push`` -> facts ->
``check`` -> ``pop`` with a hard timeout. Allow is entailed only when
``Phi and F and not Allow`` is UNSAT *and* ``Phi and F`` is consistent; a
missing attribute stays free, so it can never help prove Allow.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import z3
from pydantic import BaseModel, Field

from .lark_parser import canonical_attribute, parse_rules, pretty
from .rule_ast import Effect, Rule, RuleSet
from .rule_compiler import (
    ROUTE_ATTRIBUTE,
    AttributeSpec,
    AttrType,
    Z3Encoder,
    infer_schema,
    render_fol,
    render_ltlf,
    string_literals,
)
from .static_checks import StaticCheckReport, pins

RUNTIME_TIMEOUT_MS = 5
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


class EntailmentDecision(BaseModel):
    decision: Decision
    override_permitted: bool
    rule_version: int | None = None
    ruleset_hash: str | None = None
    supporting_rule_ids: list[str] = Field(default_factory=list)
    ignored_facts: list[str] = Field(default_factory=list)
    explanation: str
    solver_time_ms: float = 0.0


@dataclass(frozen=True)
class RuleSnapshot:
    version: int
    ruleset_hash: str
    rules: RuleSet
    canonical_dsl: str
    schema: dict[str, AttributeSpec]
    published_at: str
    report: StaticCheckReport | None = None
    note: str = ""

    @property
    def window(self) -> int:
        return max((rule.window or 0 for rule in self.rules.rules), default=0)

    def metadata(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "ruleset_hash": self.ruleset_hash,
            "rule_count": len(self.rules.rules),
            "override_eligible_rule_ids": [
                rule.rule_id for rule in self.rules.rules if rule.override_eligible
            ],
            "published_at": self.published_at,
            "note": self.note,
        }

    def smt2(self) -> str:
        """The rule base as SMT-LIB 2 (domain axioms plus one implication per rule).

        ``Allow`` is a Boolean constant; attributes are constants named as in
        ``attribute_sorts``. A consumer such as C4 can load it with
        ``z3.parse_smt2_string`` and add request facts.
        """
        encoder = Z3Encoder(self.schema, self.window)
        allow = z3.Bool("Allow")
        implications = [
            z3.Implies(encoder.encode_rule(rule), allow if rule.effect is Effect.ALLOW else z3.Not(allow))
            for rule in self.rules.rules
        ]
        solver = z3.Solver()
        solver.add(*encoder.domain(), *implications)
        return solver.to_smt2()

    def to_payload(self, include_smt2: bool = True) -> dict[str, Any]:
        payload = self.metadata()
        payload.update({
            "canonical_dsl": self.canonical_dsl,
            "attribute_sorts": {name: spec.type.value for name, spec in sorted(self.schema.items())},
            "window": self.window,
            "rules": [
                {
                    "rule_id": rule.rule_id,
                    "effect": rule.effect.value,
                    "override_eligible": rule.override_eligible,
                    "window": rule.window,
                    "fol": render_fol(rule),
                    "ltlf": render_ltlf(rule),
                }
                for rule in self.rules.rules
            ],
        })
        if include_smt2:
            payload["smt2"] = self.smt2()
        return payload


def ruleset_hash(rules: RuleSet) -> str:
    return hashlib.sha256(pretty(rules).encode("utf-8")).hexdigest()


class _Slice:
    """One pre-warmed solver over a subset of the rules, in its own Z3 context.

    A private context per slice keeps each solver's internal tables sized to
    its own rules (Z3 indexes them by term id, so a context shared with a large
    rule base makes every solver slow) and keeps slices independent of other
    threads' Z3 use.
    """

    def __init__(
        self,
        snapshot: "RuleSnapshot",
        rules: Sequence[Rule],
        string_codes: Mapping[str, Mapping[str, int]],
        timeout_ms: int,
    ) -> None:
        self.ctx = z3.Context()
        self.encoder = Z3Encoder(snapshot.schema, snapshot.window, self.ctx, string_codes)
        self.allow = z3.Bool("Allow", ctx=self.ctx)
        self.solver = z3.Solver(ctx=self.ctx)
        self.solver.set("unsat_core", True)
        implications = []
        for rule in rules:
            conclusion = self.allow if rule.effect is Effect.ALLOW else z3.Not(self.allow)
            implications.append((rule.rule_id, z3.Implies(self.encoder.encode_rule(rule), conclusion)))
        self.solver.add(*self.encoder.domain())
        for rule_id, implication in implications:
            self.solver.assert_and_track(implication, z3.Bool(f"rule:{rule_id}", ctx=self.ctx))
        self.lock = threading.Lock()
        self._prewarm(snapshot.schema, timeout_ms)

    def _prewarm(self, schema: Mapping[str, AttributeSpec], timeout_ms: int) -> None:
        """Run both entailment queries once on representative facts.

        The first query on a solver is far slower than later ones, so it is
        paid here, without the runtime timeout, instead of on a real request.
        """
        facts = []
        for (attribute, offset), variable in list(self.encoder._vars.items()):
            if offset != 0:
                continue
            spec = schema[attribute]
            sample = {
                AttrType.STRING: (spec.allowed_values or ("",))[0],
                AttrType.BOOL: True,
                AttrType.INT: 0,
                AttrType.REAL: 0,
            }[spec.type]
            facts.append(variable == self.encoder.value(attribute, sample))
        self.solver.set("timeout", max(timeout_ms, 10_000))
        self.solver.check()
        for goal in (z3.Not(self.allow), self.allow):
            self.solver.push()
            self.solver.add(*facts, goal)
            self.solver.check()
            self.solver.pop()
        self.solver.set("timeout", timeout_ms)

    def ground(
        self, events: Sequence[Mapping[str, Any]], window: int
    ) -> list[z3.BoolRef]:
        constraints: list[z3.BoolRef] = []
        for offset, event in enumerate(events):
            for attribute, value in event.items():
                if self.encoder.has_var(attribute, offset):
                    constraints.append(
                        self.encoder.var(attribute, offset) == self.encoder.value(attribute, value)
                    )
        if window:
            seen = len(events) - 1
            for offset in range(1, window + 1):
                present = self.encoder.present(offset)
                constraints.append(present if offset <= seen else z3.Not(present))
        return constraints

    def check(self, constraints: list[z3.BoolRef]) -> tuple[z3.CheckSatResult, z3.CheckSatResult, list[str]]:
        """Return the results for ``facts and not Allow`` and ``facts and Allow`` plus the rule core."""
        with self.lock:
            self.solver.push()
            try:
                self.solver.add(*constraints)
                self.solver.push()
                self.solver.add(z3.Not(self.allow))
                not_allow = self.solver.check()
                core = _core_rule_ids(self.solver) if not_allow == z3.unsat else []
                self.solver.pop()
                self.solver.push()
                self.solver.add(self.allow)
                allow = self.solver.check()
                if allow == z3.unsat and not_allow == z3.sat:
                    core = _core_rule_ids(self.solver)
                self.solver.pop()
            finally:
                self.solver.pop()
        return not_allow, allow, core


class RuleSetChecker:
    """Pre-warmed incremental entailment checker for one snapshot (thread-safe).

    The rule base is sliced by pinned route: for a request on route ``p`` the
    solver holds only the rules pinned to ``p`` plus rules that pin no route.
    A rule pinned to another route has a condition that is false under the
    request's route fact, so its implication is vacuous and dropping it cannot
    change any entailment. A request without a route uses all rules.
    """

    def __init__(self, snapshot: RuleSnapshot, timeout_ms: int = RUNTIME_TIMEOUT_MS) -> None:
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        self.snapshot = snapshot
        self.timeout_ms = timeout_ms
        rules = snapshot.rules.rules
        codes = string_literals(rules, snapshot.schema)
        unpinned: list[Rule] = []
        by_route: dict[str, list[Rule]] = {}
        for rule in rules:
            pinned = pins(rule).get(ROUTE_ATTRIBUTE)
            if pinned is None:
                unpinned.append(rule)
                continue
            for kind, value in pinned:
                if kind == "str":
                    by_route.setdefault(value, []).append(rule)
        self._all_rules = _Slice(snapshot, rules, codes, timeout_ms)
        self._unpinned = _Slice(snapshot, unpinned, codes, timeout_ms)
        self._by_route = {
            route: _Slice(snapshot, pinned_rules + unpinned, codes, timeout_ms)
            for route, pinned_rules in by_route.items()
        }

    def slices(self) -> list[_Slice]:
        return [self._all_rules, self._unpinned, *self._by_route.values()]

    def _slice_for(self, facts: Mapping[str, Any]) -> _Slice:
        route = facts.get(ROUTE_ATTRIBUTE)
        if not isinstance(route, str):
            return self._all_rules
        return self._by_route.get(route, self._unpinned)

    def decide(
        self,
        facts: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]] = (),
    ) -> EntailmentDecision:
        """Decide one request. ``history`` is most-recent-first earlier session events."""
        snapshot = self.snapshot
        base = {"rule_version": snapshot.version, "ruleset_hash": snapshot.ruleset_hash}
        try:
            events, ignored = self._normalise(facts, history)
        except ValueError as exc:
            return EntailmentDecision(
                decision="INVALID_FACTS", override_permitted=False, explanation=str(exc), **base
            )
        selected = self._slice_for(events[0])
        constraints = selected.ground(events, snapshot.window)
        started = time.perf_counter()
        not_allow, allow, core = selected.check(constraints)
        elapsed = (time.perf_counter() - started) * 1000
        common = {"ignored_facts": ignored, "solver_time_ms": elapsed, **base}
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
                decision="ALLOW_ENTAILED", override_permitted=True, supporting_rule_ids=core, **common,
                explanation="Rules and facts with not Allow are unsatisfiable: Allow is entailed",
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
        events: list[dict[str, Any]] = []
        ignored: list[str] = []
        for offset, event in enumerate([facts, *list(history)[: self.snapshot.window]]):
            typed: dict[str, Any] = {}
            for name, value in _flatten(event).items():
                attribute = canonical_attribute(name)
                spec = self.snapshot.schema.get(attribute)
                if spec is None:
                    if offset == 0:
                        ignored.append(name)
                    continue
                _check_type(attribute, spec, value)
                typed[attribute] = value
            events.append(typed)
        return events, sorted(ignored)


def _flatten(event: Mapping[str, Any]) -> dict[str, Any]:
    flat = {key: value for key, value in event.items() if key not in _FLATTENED_GROUPS}
    for group in _FLATTENED_GROUPS:
        nested = event.get(group)
        if isinstance(nested, Mapping):
            for key, value in nested.items():
                flat.setdefault(key, value)
    return flat


def _check_type(attribute: str, spec: AttributeSpec, value: Any) -> None:
    ok = {
        AttrType.STRING: isinstance(value, str),
        AttrType.BOOL: isinstance(value, bool),
        AttrType.INT: isinstance(value, int) and not isinstance(value, bool)
        or isinstance(value, float) and value.is_integer(),
        AttrType.REAL: isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value),
    }[spec.type]
    if not ok:
        raise ValueError(f"Fact {attribute!r} must be {spec.type.value}, got {value!r}")


def _core_rule_ids(solver: z3.Solver) -> list[str]:
    return sorted(
        str(item)[len("rule:"):] for item in solver.unsat_core() if str(item).startswith("rule:")
    )


@dataclass
class VersionedRuleCache:
    """Process-local rule cache with atomic version swaps and optional JSON persistence."""

    checker_timeout_ms: int = RUNTIME_TIMEOUT_MS
    history_limit: int = 20
    persist_path: Path | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _active: tuple[RuleSnapshot, RuleSetChecker] | None = field(default=None, repr=False)
    _history: list[RuleSnapshot] = field(default_factory=list, repr=False)
    _next_version: int = 1

    def __post_init__(self) -> None:
        if self.persist_path is not None and Path(self.persist_path).exists():
            self._load()

    def publish(
        self, rules: RuleSet, report: StaticCheckReport | None, note: str = ""
    ) -> RuleSnapshot:
        if report is not None and not report.passed:
            raise ValueError("Only rule sets whose static check passed can be published")
        with self._lock:
            version = self._next_version
            self._next_version += 1
        snapshot = RuleSnapshot(
            version=version,
            ruleset_hash=ruleset_hash(rules),
            rules=rules,
            canonical_dsl=pretty(rules),
            schema=infer_schema(rules),
            published_at=datetime.now(timezone.utc).isoformat(),
            report=report,
            note=note,
        )
        checker = RuleSetChecker(snapshot, self.checker_timeout_ms)  # built before the swap
        with self._lock:
            if self._active is None or self._active[0].version < version:
                self._active = (snapshot, checker)
            self._history.append(snapshot)
            del self._history[: -self.history_limit]
        self._save()
        return snapshot

    def rollback(self, version: int) -> RuleSnapshot:
        """Re-activate an earlier rule set; it is published again under a new version."""
        previous = next((s for s in self._history if s.version == version), None)
        if previous is None:
            raise KeyError(version)
        return self.publish(previous.rules, previous.report, note=f"rollback to version {version}")

    def active(self) -> RuleSnapshot | None:
        current = self._active
        return current[0] if current else None

    def versions(self) -> list[dict[str, Any]]:
        return [snapshot.metadata() for snapshot in reversed(self._history)]

    def get(self, version: int) -> RuleSnapshot | None:
        return next((s for s in self._history if s.version == version), None)

    def decide(
        self, facts: Mapping[str, Any], history: Sequence[Mapping[str, Any]] = ()
    ) -> EntailmentDecision:
        current = self._active
        if current is None:
            return EntailmentDecision(
                decision="NO_ACTIVE_RULES", override_permitted=False,
                explanation="No verified rule set is published; the AI decision stands",
            )
        return current[1].decide(facts, history)

    def _save(self) -> None:
        if self.persist_path is None:
            return
        data = {
            "next_version": self._next_version,
            "snapshots": [
                {
                    "version": s.version,
                    "canonical_dsl": s.canonical_dsl,
                    "published_at": s.published_at,
                    "note": s.note,
                    "report": s.report.model_dump() if s.report else None,
                }
                for s in self._history
            ],
            "active_version": self._active[0].version if self._active else None,
        }
        path = Path(self.persist_path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(path)

    def _load(self) -> None:
        data = json.loads(Path(self.persist_path).read_text(encoding="utf-8"))
        for item in data["snapshots"]:
            rules = parse_rules(item["canonical_dsl"])
            snapshot = RuleSnapshot(
                version=item["version"],
                ruleset_hash=ruleset_hash(rules),
                rules=rules,
                canonical_dsl=item["canonical_dsl"],
                schema=infer_schema(rules),
                published_at=item["published_at"],
                report=StaticCheckReport.model_validate(item["report"]) if item["report"] else None,
                note=item.get("note", ""),
            )
            self._history.append(snapshot)
            if snapshot.version == data.get("active_version"):
                self._active = (snapshot, RuleSetChecker(snapshot, self.checker_timeout_ms))
        self._next_version = data["next_version"]

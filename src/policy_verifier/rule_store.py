"""Versioned rule cache for verified DSL rule sets.

Only rule sets whose static check passed are published. Each publish gets a
new monotonically increasing version and an immutable snapshot; the active
snapshot is swapped atomically, so a reader always sees one whole version.
A snapshot exports a :class:`~shared_contracts.rule_bundle.RuleBundle`, the form
C4 loads; ``RuleSetChecker`` answers the same query here for dry runs.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Any

import z3

from shared_contracts.rule_bundle import (
    RUNTIME_TIMEOUT_MS,
    BundleChecker,
    BundleRule,
    EntailmentDecision,
    RuleBundle,
)

from .alignment_tokens import rule_alignment_tokens
from .lark_parser import ATTRIBUTE_ALIASES, parse_rules, pretty
from .rule_ast import Effect, RuleSet
from .rule_compiler import (
    ROUTE_ATTRIBUTE,
    AttributeSpec,
    Z3Encoder,
    infer_schema,
    render_fol,
    render_ltlf,
    string_literals,
)
from .static_checks import StaticCheckReport, pins

__all__ = ["EntailmentDecision", "RuleSetChecker", "RuleSnapshot", "VersionedRuleCache", "ruleset_hash"]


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

    @cached_property
    def bundle(self) -> RuleBundle:
        """The rule set in the portable form C4 loads (interned string codes, one script per rule)."""
        codes = string_literals(self.rules.rules, self.schema)
        rules: list[BundleRule] = []
        for rule in self.rules.rules:
            encoder = Z3Encoder(self.schema, rule.window or 0, string_codes=codes)
            allow = z3.Bool("Allow")
            condition = encoder.encode_rule(rule)
            implication = z3.Implies(condition, allow if rule.effect is Effect.ALLOW else z3.Not(allow))
            domain = encoder.domain()
            pinned = pins(rule).get(ROUTE_ATTRIBUTE)
            variables = sorted(encoder.variables())
            variables.extend(f"__present@{k}" for k in range(1, (rule.window or 0) + 1))
            rules.append(BundleRule(
                rule_id=rule.rule_id,
                effect=rule.effect.value,
                override_eligible=rule.override_eligible,
                routes=None if pinned is None else sorted(v for kind, v in pinned if kind == "str"),
                window=rule.window or 0,
                variables=variables,
                alignment_tokens=rule_alignment_tokens(rule),
                domain_smt2=_script(domain) if domain else "",
                implication_smt2=_script([implication]),
            ))
        return RuleBundle(
            version=self.version,
            ruleset_hash=self.ruleset_hash,
            window=self.window,
            attribute_sorts={name: spec.type.value for name, spec in sorted(self.schema.items())},
            attribute_aliases=dict(ATTRIBUTE_ALIASES),
            string_codes=codes,
            rules=rules,
        )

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


def _script(assertions: list[z3.BoolRef]) -> str:
    solver = z3.Solver()
    solver.add(*assertions)
    return solver.to_smt2()


def ruleset_hash(rules: RuleSet) -> str:
    return hashlib.sha256(pretty(rules).encode("utf-8")).hexdigest()


class RuleSetChecker(BundleChecker):
    """Entailment checker for one snapshot; the same code C4 runs on the bundle."""

    def __init__(self, snapshot: RuleSnapshot, timeout_ms: int = RUNTIME_TIMEOUT_MS) -> None:
        self.snapshot = snapshot
        super().__init__(snapshot.bundle, timeout_ms)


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

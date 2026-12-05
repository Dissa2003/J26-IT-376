"""Inline entailment verification against the verified rule set published by C2.

The verifier never reads rules from a request and never evaluates rule text: the
only rules it knows are those of a :class:`RuleBundle` that passed C2's static
checks. A new bundle is compiled and pre-warmed first, then swapped in atomically,
so a request always sees one whole version.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from shared_contracts.rule_bundle import (
    RUNTIME_TIMEOUT_MS,
    BundleChecker,
    EntailmentDecision,
    RuleBundle,
)

# z3_status reports the entailment query, Phi and F and not Allow.
_Z3_STATUS = {
    "ALLOW_ENTAILED": "UNSAT",
    "INCONSISTENT": "UNSAT",
    "DENY_ENTAILED": "SAT",
    "NOT_ENTAILED": "SAT",
}
_DECISION = {
    "ALLOW_ENTAILED": "ALLOW",
    "DENY_ENTAILED": "BLOCK",
    "NOT_ENTAILED": "NOT_ENTAILED",
}


class RuntimeVerificationResult(BaseModel):
    """The result of checking one request's facts against the verified rules."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    z3_status: str = Field(pattern="^(SAT|UNSAT|UNKNOWN)$")
    decision: str = Field(pattern="^(ALLOW|BLOCK|NOT_ENTAILED|FALLBACK)$")
    entailment: str
    override_permitted: bool = False
    supporting_rule_ids: list[str] = Field(default_factory=list)
    rule_version: int | None = None
    ruleset_hash: str | None = None
    ignored_facts: list[str] = Field(default_factory=list)
    proof_summary: str
    execution_time_ms: float
    queue_time_ms: float = 0.0


def to_result(event_id: str, outcome: EntailmentDecision) -> RuntimeVerificationResult:
    return RuntimeVerificationResult(
        event_id=event_id,
        z3_status=_Z3_STATUS.get(outcome.decision, "UNKNOWN"),
        decision=_DECISION.get(outcome.decision, "FALLBACK"),
        entailment=outcome.decision,
        override_permitted=outcome.override_permitted,
        supporting_rule_ids=outcome.supporting_rule_ids,
        rule_version=outcome.rule_version,
        ruleset_hash=outcome.ruleset_hash,
        ignored_facts=outcome.ignored_facts,
        proof_summary=outcome.explanation,
        execution_time_ms=outcome.solver_time_ms,
        queue_time_ms=outcome.queue_time_ms,
    )


class RuntimeLTLVerifier:
    """Check ground request facts against the active rule bundle.

    Rules may be first-order or bounded past-time LTLf, so ``history`` carries the
    earlier events of the session, most recent first.
    """

    def __init__(self, bundle: RuleBundle | None = None, timeout_ms: int = RUNTIME_TIMEOUT_MS) -> None:
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        self.timeout_ms = timeout_ms
        self._checker: BundleChecker | None = None
        if bundle is not None:
            self.load_bundle(bundle)

    @property
    def rule_version(self) -> int | None:
        current = self._checker
        return current.bundle.version if current else None

    @property
    def attribute_sorts(self) -> dict[str, str]:
        current = self._checker
        return dict(current.bundle.attribute_sorts) if current else {}

    def load_bundle(self, bundle: RuleBundle) -> None:
        """Pre-warm the new version off the request path, then swap it in atomically."""
        self._checker = BundleChecker(bundle, self.timeout_ms)

    def verify(
        self,
        event_id: str,
        facts: Mapping[str, Any] | None = None,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> RuntimeVerificationResult:
        checker = self._checker
        if checker is None:
            return to_result(event_id, EntailmentDecision(
                decision="NO_ACTIVE_RULES",
                override_permitted=False,
                explanation="No verified rule set is loaded; the AI decision stands",
            ))
        return to_result(event_id, checker.decide(facts or {}, history))

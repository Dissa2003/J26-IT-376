"""Entailment-based override and deterministic safety fallback (research doc, Section 7.4).

Decision table (``y`` is the AI score, ``theta`` the anomaly threshold):

=========  =======================  ==============================================
y          Z3 result                Action
=========  =======================  ==============================================
y < theta  explicit deny entailed   BLOCK
y < theta  anything else            ALLOW (the AI decision)
y >= theta Allow entailed           ALLOW, override (eligible rules only)
y >= theta not entailed             BLOCK, the AI decision stands
any        unknown, error, slow,    the AI decision stands
           y_status != PRESENT
=========  =======================  ==============================================

An override only ever relaxes an AI block, and only on a proof completed within
the latency budget. While the circuit is open Z3 is skipped, so the AI decision
stands; the circuit never fails open.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from shared_contracts.models import Label

from .verifier import RuntimeLTLVerifier, RuntimeVerificationResult

log = logging.getLogger("engine.circuit_breaker")

DEFAULT_MAX_LATENCY_MS = 5.0


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class HybridDecisionResult(BaseModel):
    """Final decision after combining the AI score and formal verification."""

    model_config = ConfigDict(frozen=True)

    label: Label | None
    decision: str = Field(pattern="^(ALLOW|BLOCK|DEFER_TO_AI)$")
    ai_decision: str = Field(pattern="^(ALLOW|BLOCK|UNAVAILABLE)$")
    override_applied: bool
    override_reason: str
    verification: RuntimeVerificationResult | None = None


class HybridCircuitBreaker:
    """Protect the request path from slow or unavailable formal verification."""

    def __init__(
        self,
        verifier: RuntimeLTLVerifier | None = None,
        *,
        failure_threshold: int = 3,
        recovery_timeout_ms: float = 1000.0,
        max_latency_ms: float = DEFAULT_MAX_LATENCY_MS,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if recovery_timeout_ms < 0 or max_latency_ms < 0:
            raise ValueError("recovery_timeout_ms and max_latency_ms must be non-negative")
        self.verifier = verifier or RuntimeLTLVerifier()
        self.failure_threshold = failure_threshold
        self.recovery_timeout_ms = recovery_timeout_ms
        self.max_latency_ms = max_latency_ms
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self._opened_at_ms: float | None = None
        self._probe_in_flight = False
        self._lock = threading.Lock()

        self.total_evaluations = 0
        self.entailed_count = 0
        self.not_entailed_count = 0
        self.deny_count = 0
        self.timeout_count = 0
        self.fast_path_count = 0
        self.overrides_applied = 0

    def _admit(self) -> bool:
        """Whether this request may reach Z3; an open circuit admits one recovery probe."""
        with self._lock:
            self.total_evaluations += 1
            if self.state is CircuitState.CLOSED:
                return True
            now_ms = time.perf_counter() * 1000
            if self.state is CircuitState.OPEN:
                if self._opened_at_ms is not None and now_ms - self._opened_at_ms < self.recovery_timeout_ms:
                    self.fast_path_count += 1
                    return False
                self.state = CircuitState.HALF_OPEN
                self._probe_in_flight = True
                return True
            if self._probe_in_flight:
                self.fast_path_count += 1
                return False
            self._probe_in_flight = True
            return True

    def verify(
        self,
        event_id: str,
        facts: Mapping[str, Any] | None = None,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> RuntimeVerificationResult:
        """Run formal verification, or report the circuit-open fallback without calling Z3."""
        if not self._admit():
            return self._fallback(event_id, "Circuit breaker open; the AI decision stands")
        try:
            result = self.verifier.verify(event_id, facts, history)
        except Exception as exc:  # any verifier failure must fall back to the AI decision
            log.exception("Runtime verification failed; using circuit fallback")
            self._record_failure()
            return self._fallback(event_id, f"Verifier error: {type(exc).__name__}")

        if result.entailment == "UNKNOWN":
            self._record_failure()
            return result
        if result.execution_time_ms > self.max_latency_ms:
            self._record_failure()
            return self._fallback(
                event_id,
                f"Verification took {result.execution_time_ms:.2f} ms, over the "
                f"{self.max_latency_ms:g} ms budget; no override",
                result,
            )
        self._record_success()
        with self._lock:
            if result.entailment == "ALLOW_ENTAILED":
                self.entailed_count += 1
            elif result.entailment == "DENY_ENTAILED":
                self.deny_count += 1
            elif result.entailment == "NOT_ENTAILED":
                self.not_entailed_count += 1
        return result

    def evaluate_hybrid_decision(
        self,
        event_id: str,
        score: float | None,
        anomaly_threshold: float,
        facts: Mapping[str, Any] | None = None,
        history: Sequence[Mapping[str, Any]] = (),
        y_status: str = "PRESENT",
    ) -> HybridDecisionResult:
        """Apply the decision table above."""
        ai_blocks = score is not None and score >= anomaly_threshold
        ai_decision = "UNAVAILABLE" if score is None else ("BLOCK" if ai_blocks else "ALLOW")

        if score is None or y_status != "PRESENT":
            # No fused score: nothing may be overridden. A score known to the
            # caller (for example one that arrived late) is still the AI's decision.
            return HybridDecisionResult(
                label=None if score is None else (Label.ANOMALY if ai_blocks else Label.NORMAL),
                decision="DEFER_TO_AI" if score is None else ai_decision,
                ai_decision=ai_decision,
                override_applied=False,
                override_reason=f"y_status_{y_status.lower()}",
            )

        verification = self.verify(event_id, facts, history)
        entailment = verification.entailment

        if not ai_blocks:
            if entailment == "DENY_ENTAILED":
                self.overrides_applied += 1
                return self._result("BLOCK", ai_decision, True, "explicit_policy_deny", verification)
            return self._result("ALLOW", ai_decision, False, "ai_below_threshold", verification)

        if entailment == "ALLOW_ENTAILED" and verification.override_permitted:
            self.overrides_applied += 1
            return self._result("ALLOW", ai_decision, True, "z3_formal_allow_override", verification)
        reason = {
            "ALLOW_ENTAILED": "entailed_by_ineligible_rule",
            "DENY_ENTAILED": "explicit_policy_deny",
            "NOT_ENTAILED": "not_entailed",
        }.get(entailment, "circuit_breaker_fast_path" if entailment == "CIRCUIT_OPEN" else f"no_proof_{entailment.lower()}")
        return self._result("BLOCK", ai_decision, False, reason, verification)

    @staticmethod
    def _result(
        decision: str,
        ai_decision: str,
        override: bool,
        reason: str,
        verification: RuntimeVerificationResult,
    ) -> HybridDecisionResult:
        return HybridDecisionResult(
            label=Label.NORMAL if decision == "ALLOW" else Label.ANOMALY,
            decision=decision,
            ai_decision=ai_decision,
            override_applied=override,
            override_reason=reason,
            verification=verification,
        )

    def _record_failure(self) -> None:
        with self._lock:
            self.timeout_count += 1
            self.failure_count += 1
            self._probe_in_flight = False
            if self.state is CircuitState.HALF_OPEN or self.failure_count >= self.failure_threshold:
                self.state = CircuitState.OPEN
                self._opened_at_ms = time.perf_counter() * 1000

    def _record_success(self) -> None:
        with self._lock:
            self._probe_in_flight = False
            self.state = CircuitState.CLOSED
            self.failure_count = 0
            self._opened_at_ms = None

    @staticmethod
    def _fallback(
        event_id: str, summary: str, measured: RuntimeVerificationResult | None = None
    ) -> RuntimeVerificationResult:
        return RuntimeVerificationResult(
            event_id=event_id,
            z3_status="UNKNOWN",
            decision="FALLBACK",
            entailment="CIRCUIT_OPEN" if measured is None and summary.startswith("Circuit") else "UNKNOWN",
            rule_version=measured.rule_version if measured else None,
            ruleset_hash=measured.ruleset_hash if measured else None,
            proof_summary=summary,
            execution_time_ms=measured.execution_time_ms if measured else 0.0,
        )

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "failure_count": self.failure_count,
            "total_evaluations": self.total_evaluations,
            "entailed_count": self.entailed_count,
            "not_entailed_count": self.not_entailed_count,
            "deny_count": self.deny_count,
            "timeout_count": self.timeout_count,
            "fast_path_count": self.fast_path_count,
            "overrides_applied": self.overrides_applied,
            "max_latency_ms": self.max_latency_ms,
            "rule_version": self.verifier.rule_version,
        }

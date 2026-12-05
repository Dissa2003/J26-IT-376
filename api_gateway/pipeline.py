"""The inline fast path: one request through AI-WAF, C1, C3 and C4 to a decision.

Capture -> mask and fuse -> ground -> incremental Z3 entailment -> decision. The AI score
arrives on its own channel and is joined by C1. Safety principle 2 is implemented here as
well as inside each component: any timeout, missing score, parse error, eviction or
failing component means no override, and the AI-WAF decision stands.

Each stage is reached through a small client interface, so the same pipeline runs over
HTTP (one service per component, as in the architecture figure) or in one process.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections import deque
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from shared_contracts.unified_context import AuditTrace, CaptureResponse, UnifiedContext

log = logging.getLogger("gateway.pipeline")

DEFAULT_THETA = 0.8
DEFAULT_AI_WAIT_S = 0.25


class AIWafClient(Protocol):
    def score(self, event_id: str, method: str, path: str, body: bytes, claims: Mapping[str, Any]) -> float: ...


class ContextClient(Protocol):
    def capture(
        self, event_id: str, method: str, path: str, body: bytes,
        claims: Mapping[str, Any], auth_valid: bool, session_id: str | None,
    ) -> CaptureResponse: ...

    def deliver_score(self, event_id: str, score: float) -> None: ...

    def commit(self, session_id: str, route: str, method: str) -> None: ...


class GroundingClient(Protocol):
    def ground(self, context: UnifiedContext) -> tuple[dict[str, Any], list[dict[str, Any]]]: ...

    def eta(self, context: UnifiedContext) -> tuple[float | None, list[str]]: ...


class VerifierClient(Protocol):
    def verify(
        self, event_id: str, score: float, y_status: str,
        facts: Mapping[str, Any], history: list[dict[str, Any]],
    ) -> dict[str, Any]: ...


class Upstream(Protocol):
    def forward(self, method: str, path: str, body: bytes, headers: Mapping[str, str]) -> tuple[int, bytes, str]: ...


@dataclass
class EchoUpstream:
    """Stand-in protected application for demonstrations and tests."""

    def forward(self, method: str, path: str, body: bytes, headers: Mapping[str, str]) -> tuple[int, bytes, str]:
        return 200, b'{"status":"processed"}', "application/json"


@dataclass
class GatewayResponse:
    status: int
    body: bytes
    content_type: str
    trace: AuditTrace
    headers: dict[str, str] = field(default_factory=dict)


class AuditLog:
    """Recent decisions for the SOC view; bounded, and PII-free by construction."""

    def __init__(self, size: int = 2048) -> None:
        self._traces: deque[AuditTrace] = deque(maxlen=size)
        self._lock = threading.Lock()
        self.sequence = 0
        self.totals = {"ALLOW": 0, "BLOCK": 0, "overrides": 0, "no_override_failures": 0}

    def add(self, trace: AuditTrace) -> None:
        with self._lock:
            self._traces.append(trace)
            self.sequence += 1
            self.totals[trace.decision] = self.totals.get(trace.decision, 0) + 1
            self.totals["overrides"] += trace.override_applied and trace.decision == "ALLOW"
            self.totals["no_override_failures"] += trace.override_reason in _FAILSAFE_REASONS

    def recent(self, limit: int = 100) -> list[AuditTrace]:
        with self._lock:
            return list(self._traces)[-limit:][::-1]


_FAILSAFE_REASONS = frozenset({
    "y_status_missing", "y_status_late", "parse_error", "not_admitted",
    "grounding_unavailable", "verifier_unavailable", "ai_unavailable",
})


class InlinePipeline:
    def __init__(
        self,
        context: ContextClient,
        waf: AIWafClient,
        grounding: GroundingClient,
        verifier: VerifierClient,
        upstream: Upstream | None = None,
        *,
        theta: float = DEFAULT_THETA,
        ai_wait_s: float = DEFAULT_AI_WAIT_S,
        fail_open_without_ai: bool = False,
        audit: AuditLog | None = None,
        workers: int = 32,
    ) -> None:
        self.context = context
        self.waf = waf
        self.grounding = grounding
        self.verifier = verifier
        self.upstream = upstream or EchoUpstream()
        self.theta = theta
        self.ai_wait_s = ai_wait_s
        self.fail_open_without_ai = fail_open_without_ai
        self.audit = audit or AuditLog()
        self._ai_pool = ThreadPoolExecutor(workers, thread_name_prefix="ai-waf")
        self._shadow_pool = ThreadPoolExecutor(4, thread_name_prefix="shadow")

    def close(self) -> None:
        self._ai_pool.shutdown(wait=False, cancel_futures=True)
        self._shadow_pool.shutdown(wait=False, cancel_futures=True)

    def _score_channel(self, event_id: str, method: str, path: str, body: bytes, claims) -> float:
        """The AI channel, independent of the request path; forwards the score to C1."""
        score = self.waf.score(event_id, method, path, body, claims)
        try:
            self.context.deliver_score(event_id, score)
        except Exception:
            log.warning("Could not deliver the AI score for %s", event_id)
        return score

    def _ai_decision(self, future: Future) -> tuple[float | None, str]:
        """The AI-WAF's own decision, waiting for it if needed; it stands when nothing overrides it."""
        try:
            score = future.result(timeout=self.ai_wait_s)
        except (TimeoutError, Exception) as exc:  # noqa: B014 - a failed AI call is any exception
            log.warning("AI-WAF gave no decision: %s", type(exc).__name__)
            return None, "ALLOW" if self.fail_open_without_ai else "BLOCK"
        return score, "BLOCK" if score >= self.theta else "ALLOW"

    def handle(
        self,
        method: str,
        path: str,
        body: bytes,
        claims: Mapping[str, Any] | None = None,
        auth_valid: bool = False,
        event_id: str | None = None,
    ) -> GatewayResponse:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        claims = dict(claims or {})
        session_id = str(claims.get("sid") or claims.get("sub") or "") or None
        if event_id is None:
            event_id = str(secrets.randbits(64))
        future = self._ai_pool.submit(self._score_channel, event_id, method, path, body, claims)

        t = time.perf_counter()
        context: UnifiedContext | None = None
        try:
            captured = self.context.capture(event_id, method, path, body, claims, auth_valid, session_id)
            context = captured.context
            for stage, value in captured.stage_timings_ms.items():
                timings[f"c1_{stage}"] = value
        except Exception:
            log.exception("C1 capture failed for %s", event_id)
        timings["c1_call"] = (time.perf_counter() - t) * 1000

        decision: dict[str, Any] | None = None
        facts: dict[str, Any] = {}
        reason: str | None = None
        if context is None:
            reason = "not_admitted"
        elif not context.parse_ok:
            reason = "parse_error" if context.admitted else "not_admitted"
        elif not context.admitted:
            reason = "not_admitted"
        elif context.y_status != "PRESENT" or context.ai_score is None:
            reason = f"y_status_{context.y_status.lower()}"
        else:
            history: list[dict[str, Any]] = []
            t = time.perf_counter()
            try:
                facts, history = self.grounding.ground(context)
            except Exception:
                log.exception("Grounding failed for %s", event_id)
                reason = "grounding_unavailable"
            timings["c3_ground"] = (time.perf_counter() - t) * 1000
            if reason is None:
                t = time.perf_counter()
                try:
                    decision = self.verifier.verify(event_id, context.ai_score, "PRESENT", facts, history)
                except Exception:
                    log.exception("Verifier failed for %s", event_id)
                    reason = "verifier_unavailable"
                timings["c4_verify"] = (time.perf_counter() - t) * 1000

        if decision is not None:
            final = decision["decision"]
            ai_decision = decision["ai_decision"]
            ai_score = context.ai_score
            override = decision["override_applied"]
            reason = decision["override_reason"]
        else:
            t = time.perf_counter()
            ai_score, final = self._ai_decision(future)
            timings["ai_wait"] = (time.perf_counter() - t) * 1000
            ai_decision = final if ai_score is not None else "UNAVAILABLE"
            override = False
            if ai_score is None and reason != "not_admitted":
                reason = "ai_unavailable"

        decided_ms = (time.perf_counter() - started) * 1000
        timings["decision_total"] = decided_ms

        upstream_status: int | None = None
        if final == "ALLOW":
            t = time.perf_counter()
            status, response_body, content_type = self.upstream.forward(method, path, body, {})
            timings["upstream"] = (time.perf_counter() - t) * 1000
            upstream_status = status
            if session_id and context is not None and status < 400:
                self._shadow_pool.submit(self._commit, session_id, context.route_template, context.method)
        else:
            status, content_type = 403, "application/json"
            response_body = (
                '{"decision":"BLOCK","event_id":"%s","reason":"%s"}' % (event_id, reason)
            ).encode()

        trace = AuditTrace(
            event_id=event_id,
            decision=final,
            ai_decision=ai_decision,
            ai_score=ai_score,
            y_status=context.y_status if context else "MISSING",
            override_applied=override,
            override_reason=reason or "none",
            z3_status=decision.get("z3_status") if decision else None,
            entailment=decision.get("entailment") if decision else None,
            supporting_rule_ids=decision.get("supporting_rule_ids", []) if decision else [],
            rule_version=decision.get("rule_version") if decision else None,
            ruleset_hash=decision.get("ruleset_hash") if decision else None,
            facts=facts,
            stage_timings_ms=timings,
            total_ms=decided_ms,
            route_template=context.route_template if context else path.split("?", 1)[0],
            method=method,
            upstream_status=upstream_status,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.audit.add(trace)
        if context is not None:
            self._shadow_pool.submit(self._shadow, context, trace)
        return GatewayResponse(
            status=status,
            body=response_body,
            content_type=content_type,
            trace=trace,
            headers={"x-tv-decision": final, "x-tv-event-id": event_id, "x-tv-override": str(override).lower()},
        )

    def _commit(self, session_id: str, route: str, method: str) -> None:
        try:
            self.context.commit(session_id, route, method)
        except Exception:
            log.warning("Could not record the session event for %s", session_id)

    def _shadow(self, context: UnifiedContext, trace: AuditTrace) -> None:
        """Advisory eta and explanation; off the request path and never decides."""
        try:
            eta, tokens = self.grounding.eta(context)
        except Exception:
            log.debug("Shadow analysis failed for %s", context.event_id, exc_info=True)
            return
        trace.eta = eta
        trace.eta_top_tokens = tokens

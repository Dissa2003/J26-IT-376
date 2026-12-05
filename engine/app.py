from __future__ import annotations

import logging
import os
import queue
import threading
from collections.abc import Callable
from typing import Any, Literal

import httpx
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from shared_contracts.config import get_settings, tune_for_low_latency
from shared_contracts.http_clients import HttpAlertClient
from shared_contracts.interfaces import AlertClient, PredictionService
from shared_contracts.models import Alert, FeatureVector, Label, Prediction, Severity
from shared_contracts.rule_bundle import RUNTIME_TIMEOUT_MS

from .circuit_breaker import DEFAULT_MAX_LATENCY_MS, CircuitState, HybridCircuitBreaker
from .rule_sync import RuleBundleSubscriber
from .service import HybridVerificationService, StubModel, ThresholdPredictionService
from .verifier import RuntimeLTLVerifier

log = logging.getLogger("engine")


class AlertDispatcher:
    """Delivers alerts on its own thread, off the request path.

    A FastAPI background task would hold the keep-alive connection until delivery ends,
    so a slow receiver would stall the next verification on that connection. When the
    bounded queue is full an alert is dropped and counted: decisions never wait for it.
    """

    def __init__(self, deliver: Callable[[Alert], None], capacity: int = 1024) -> None:
        self._deliver = deliver
        self._queue: queue.Queue[Alert] = queue.Queue(capacity)
        self.dropped = 0
        threading.Thread(target=self._run, name="engine-alerts", daemon=True).start()

    def submit(self, alert: Alert) -> None:
        try:
            self._queue.put_nowait(alert)
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        while True:
            self._deliver(self._queue.get())


class RuntimeVerifyRequest(BaseModel):
    """One request's typed facts. Rules are never accepted from the caller: they come
    only from C2's verified rule cache."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    threat_score: float | None = Field(default=None, ge=0.0, le=1.0)
    y_status: Literal["PRESENT", "MISSING", "LATE"] = "PRESENT"
    facts: dict[str, Any] = Field(default_factory=dict)
    history: list[dict[str, Any]] = Field(default_factory=list, max_length=256)


class RuntimeVerifyResponse(BaseModel):
    event_id: str
    score: float | None
    label: Label | None
    decision: str = Field(pattern="^(ALLOW|BLOCK|DEFER_TO_AI)$")
    ai_decision: str
    z3_status: str
    entailment: str | None
    circuit_state: CircuitState
    override_applied: bool
    override_reason: str
    supporting_rule_ids: list[str]
    rule_version: int | None
    ruleset_hash: str | None
    proof_summary: str | None
    execution_time_ms: float


def create_app(
    service: PredictionService | None = None,
    alerts: AlertClient | None = None,
    hybrid_service: HybridVerificationService | None = None,
    rule_subscriber: RuleBundleSubscriber | None = None,
) -> FastAPI:
    tune_for_low_latency()
    s = get_settings()
    service = service or ThresholdPredictionService(StubModel(), s.anomaly_threshold, s.model_version)
    hybrid_service = hybrid_service or HybridVerificationService(
        StubModel(),
        s.anomaly_threshold,
        s.model_version,
        circuit_breaker=HybridCircuitBreaker(
            RuntimeLTLVerifier(timeout_ms=int(os.environ.get("ENGINE_SOLVER_TIMEOUT_MS", RUNTIME_TIMEOUT_MS))),
            max_latency_ms=float(os.environ.get("ENGINE_MAX_LATENCY_MS", DEFAULT_MAX_LATENCY_MS)),
        ),
    )
    alerts = alerts or HttpAlertClient(s.gateway_url)
    subscriber = rule_subscriber or RuleBundleSubscriber(
        hybrid_service.circuit_breaker.verifier,
        s.policy_url,
        float(os.environ.get("ENGINE_RULE_POLL_SECONDS", "1.0")),
    )
    app = FastAPI(
        title="engine",
        on_startup=[subscriber.start],
        on_shutdown=[subscriber.stop],
    )

    def deliver_alert(alert: Alert) -> None:
        try:
            alerts.send_alert(alert)
        except httpx.HTTPError:
            log.exception("alert delivery failed")  # the decision must still stand

    dispatcher = AlertDispatcher(deliver_alert)

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "engine"}

    @app.post("/v1/predict")
    def predict(features: FeatureVector) -> Prediction:
        pred = service.predict(features)
        if pred.label == Label.ANOMALY:
            deliver_alert(Alert(
                event_id=pred.event_id, score=pred.score,
                severity=Severity.CRITICAL if pred.score >= 0.95 else Severity.HIGH,
                message=f"Anomaly score {pred.score:.2f} >= {pred.threshold}"))
        return pred

    @app.post("/v1/verify/runtime", response_model=RuntimeVerifyResponse)
    def verify_runtime(request: RuntimeVerifyRequest) -> RuntimeVerifyResponse:
        result = hybrid_service.evaluate_runtime(
            event_id=request.event_id,
            score=request.threat_score,
            facts=request.facts,
            history=request.history,
            y_status=request.y_status,
        )
        if result.decision == "BLOCK":
            score = request.threat_score if request.threat_score is not None else 0.0
            dispatcher.submit(Alert(
                event_id=request.event_id,
                score=score,
                severity=Severity.CRITICAL if score >= 0.95 else Severity.HIGH,
                message=f"Request blocked: {result.override_reason} (score {score:.2f})",
            ))
        verification = result.verification
        return RuntimeVerifyResponse(
            event_id=request.event_id,
            score=request.threat_score,
            label=result.label,
            decision=result.decision,
            ai_decision=result.ai_decision,
            z3_status=verification.z3_status if verification else "UNKNOWN",
            entailment=verification.entailment if verification else None,
            circuit_state=hybrid_service.circuit_breaker.state,
            override_applied=result.override_applied,
            override_reason=result.override_reason,
            supporting_rule_ids=verification.supporting_rule_ids if verification else [],
            rule_version=verification.rule_version if verification else None,
            ruleset_hash=verification.ruleset_hash if verification else None,
            proof_summary=verification.proof_summary if verification else None,
            execution_time_ms=verification.execution_time_ms if verification else 0.0,
        )

    @app.get("/v1/circuit-breaker/status")
    def circuit_breaker_status() -> dict[str, Any]:
        return {**hybrid_service.circuit_breaker.status(), "rule_sync_error": subscriber.last_error}

    @app.post("/v1/rules/sync")
    def sync_rules() -> dict[str, Any]:
        """Load the newest published rule version now instead of at the next poll."""
        loaded = subscriber.sync_once()
        return {
            "loaded": loaded,
            "rule_version": hybrid_service.circuit_breaker.verifier.rule_version,
            "error": subscriber.last_error,
        }

    return app


app = create_app()

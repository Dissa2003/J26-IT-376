from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from shared_contracts.interfaces import InferenceModel, PredictionService
from shared_contracts.models import FeatureVector, Label, Prediction

from .circuit_breaker import HybridCircuitBreaker, HybridDecisionResult
from .verifier import RuntimeLTLVerifier


class StubModel(InferenceModel):
    """Placeholder: score = max feature value clipped to [0,1]. Swap for a real model."""

    def score(self, features: FeatureVector) -> float:
        return min(1.0, max(0.0, max(features.features.values(), default=0.0)))


class ThresholdPredictionService(PredictionService):
    def __init__(self, model: InferenceModel, threshold: float, model_version: str):
        self._model, self._threshold, self._version = model, threshold, model_version

    def predict(self, features: FeatureVector) -> Prediction:
        s = self._model.score(features)
        return Prediction(
            event_id=features.event_id, score=s,
            label=Label.ANOMALY if s >= self._threshold else Label.NORMAL,
            threshold=self._threshold, model_version=self._version,
        )


class HybridVerificationService(PredictionService):
    """Combine an AI score with runtime formal verification."""

    def __init__(
        self,
        model: InferenceModel,
        threshold: float,
        model_version: str,
        verifier: RuntimeLTLVerifier | None = None,
        circuit_breaker: HybridCircuitBreaker | None = None,
    ) -> None:
        self._model = model
        self._threshold = threshold
        self._version = model_version
        self.circuit_breaker = circuit_breaker or HybridCircuitBreaker(verifier)

    def predict(self, features: FeatureVector) -> Prediction:
        score = self._model.score(features)
        decision = self.evaluate_runtime(
            event_id=features.event_id,
            score=score,
            facts=features.features,
        )
        return Prediction(
            event_id=features.event_id,
            score=score,
            label=decision.label or Label.ANOMALY,
            threshold=self._threshold,
            model_version=self._version,
        )

    def evaluate_runtime(
        self,
        event_id: str,
        score: float | None,
        facts: Mapping[str, Any] | None = None,
        history: Sequence[Mapping[str, Any]] = (),
        y_status: str = "PRESENT",
    ) -> HybridDecisionResult:
        return self.circuit_breaker.evaluate_hybrid_decision(
            event_id,
            score,
            self._threshold,
            facts,
            history,
            y_status,
        )

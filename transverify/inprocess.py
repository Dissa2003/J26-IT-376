"""All components in one process, with no network hops between them.

Used by tests and experiments, and as the deployment with the lowest latency. The inline
pipeline is the same code as in the one-service-per-component deployment.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai_waf.model import StandInWaf
from api_gateway.pipeline import InlinePipeline
from engine.circuit_breaker import DEFAULT_MAX_LATENCY_MS, HybridCircuitBreaker
from engine.service import HybridVerificationService, StubModel
from engine.verifier import RuntimeLTLVerifier
from ingestion.context_v2 import CaptureRequest, ContextPipelineV2
from ingestion.secure_mask import SecureBufferPool
from shared_contracts.config import tune_for_low_latency
from shared_contracts.rule_bundle import RuleBundle
from shared_contracts.unified_context import CaptureResponse, UnifiedContext
from src.policy_verifier.ci_check import DEFAULT_POLICY_DIR, load_ruleset, policy_files
from src.policy_verifier.lark_parser import parse_rules
from src.policy_verifier.rule_store import VersionedRuleCache
from src.policy_verifier.static_checks import StaticPolicyChecker
from tokenization_ai.alignment import AlignmentService
from tokenization_ai.grounding import RuleVocabulary, ground_context


class LocalContext:
    def __init__(self, pipeline: ContextPipelineV2) -> None:
        self.pipeline = pipeline

    def capture(
        self, event_id: str, method: str, path: str, body: bytes,
        claims: Mapping[str, Any], auth_valid: bool, session_id: str | None,
    ) -> CaptureResponse:
        result = self.pipeline.capture(CaptureRequest(
            method=method, path=path, body=body, claims=claims, auth_valid=auth_valid,
            event_id=int(event_id), session_id=session_id,
        ))
        return CaptureResponse(
            context=result.context,
            protobuf_bytes=len(result.protobuf),
            stage_timings_ms={stage: value / 1e6 for stage, value in result.timings_ns.items()},
        )

    def deliver_score(self, event_id: str, score: float) -> None:
        self.pipeline.deliver_score(int(event_id), score)

    def commit(self, session_id: str, route: str, method: str) -> None:
        self.pipeline.commit(session_id, route, method)


class LocalWaf:
    def __init__(self, waf: StandInWaf) -> None:
        self.waf = waf

    def score(self, event_id: str, method: str, path: str, body: bytes, claims: Mapping[str, Any]) -> float:
        return self.waf.score(method, path, body, claims.get("sub"))


class LocalGrounding:
    def __init__(self, vocabulary: RuleVocabulary, alignment: AlignmentService | None) -> None:
        self.vocabulary = vocabulary
        self.alignment = alignment

    def ground(self, context: UnifiedContext) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        grounded = ground_context(context, self.vocabulary.sorts, self.vocabulary.rule_version)
        return grounded.facts, grounded.history

    def eta(self, context: UnifiedContext) -> tuple[float | None, list[str]]:
        if self.alignment is None:
            return None, []
        result = self.alignment.analyze(context)
        return result.eta, [item.token for item in result.attributions]


class LocalVerifier:
    def __init__(self, service: HybridVerificationService) -> None:
        self.service = service

    def verify(
        self, event_id: str, score: float, y_status: str,
        facts: Mapping[str, Any], history: list[dict[str, Any]],
    ) -> dict[str, Any]:
        result = self.service.evaluate_runtime(event_id, score, facts, history, y_status)
        verification = result.verification
        return {
            "decision": result.decision,
            "ai_decision": result.ai_decision,
            "override_applied": result.override_applied,
            "override_reason": result.override_reason,
            "z3_status": verification.z3_status if verification else "UNKNOWN",
            "entailment": verification.entailment if verification else None,
            "supporting_rule_ids": verification.supporting_rule_ids if verification else [],
            "rule_version": verification.rule_version if verification else None,
            "ruleset_hash": verification.ruleset_hash if verification else None,
            "execution_time_ms": verification.execution_time_ms if verification else 0.0,
        }


def repository_rules(directory: Path = DEFAULT_POLICY_DIR):
    return load_ruleset([(str(f), f.read_text(encoding="utf-8")) for f in policy_files([directory])])


@dataclass
class Stack:
    pipeline: InlinePipeline
    cache: VersionedRuleCache
    breaker: HybridCircuitBreaker
    context: ContextPipelineV2
    waf: StandInWaf
    vocabulary: RuleVocabulary
    alignment: AlignmentService | None

    def publish(self, text: str | None = None, *, check: bool = True, note: str = "") -> RuleBundle:
        """Compile and verify rules, publish them, and hot-swap them everywhere."""
        rules = parse_rules(text) if text is not None else repository_rules()
        active = self.cache.active()
        report = StaticPolicyChecker().check(rules, active.rules if active else None) if check else None
        snapshot = self.cache.publish(rules, report, note=note)
        self.load(snapshot.bundle)
        return snapshot.bundle

    def load(self, bundle: RuleBundle) -> None:
        self.breaker.verifier.load_bundle(bundle)
        self.vocabulary.load_bundle(bundle)
        if self.alignment is not None:
            self.alignment.load_bundle(bundle)

    def close(self) -> None:
        self.pipeline.close()


def build_stack(
    *,
    rules: str | None = None,
    fusion_window_ms: float = 2.0,
    model: str = "logistic",
    theta: float = 0.8,
    max_latency_ms: float = DEFAULT_MAX_LATENCY_MS,
    solver_timeout_ms: int = 5,
    with_alignment: bool = True,
    pool: SecureBufferPool | None = None,
    **pipeline_options: Any,
) -> Stack:
    """A published, ready stack; ``rules`` defaults to the policy repository."""
    tune_for_low_latency()
    context = ContextPipelineV2(fusion_window_ms=fusion_window_ms, pool=pool)
    waf = StandInWaf.load(model)
    verifier = RuntimeLTLVerifier(timeout_ms=solver_timeout_ms)
    breaker = HybridCircuitBreaker(verifier, max_latency_ms=max_latency_ms)
    service = HybridVerificationService(StubModel(), theta, "stand-in", circuit_breaker=breaker)
    vocabulary = RuleVocabulary()
    alignment = AlignmentService() if with_alignment else None
    pipeline = InlinePipeline(
        LocalContext(context),
        LocalWaf(waf),
        LocalGrounding(vocabulary, alignment),
        LocalVerifier(service),
        theta=theta,
        **pipeline_options,
    )
    stack = Stack(pipeline, VersionedRuleCache(), breaker, context, waf, vocabulary, alignment)
    stack.publish(rules)
    return stack

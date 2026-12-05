"""Neural-symbolic alignment and the deviation score eta (research doc, Section 7.3).

Requests and rules are embedded into one space, trained with a contrastive objective
(InfoNCE) so a request lands near a rule that permits it. ``eta`` is the cosine distance
between a request and its nearest permitting rule.

**Advisory only.** eta feeds explanations, drift monitoring and rule suggestions on the
shadow path; nothing on the decision path reads it, and overrides are decided by Z3 alone.

The vocabulary is fixed when the model is fitted: at most ``max_vocab_size`` tokens by
frequency, and anything unseen maps to ``<UNK>``, so fuzzed input cannot grow memory.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field

from shared_contracts.alignment import request_tokens
from shared_contracts.rule_bundle import RuleBundle
from shared_contracts.unified_context import UnifiedContext

UNK = "<UNK>"
DEFAULT_MAX_VOCAB = 2048
# Signals a permitted request does not show. Training pulls them away from every rule, so
# they are not unknown tokens at inference: this is what makes eta react to a violation.
VIOLATION_TOKENS = (
    "rate:elevated", "rate:flood", "signals:some", "auth:invalid", "size:large", "size:huge", UNK,
)
_NO_RULE = "__no_permitting_rule__"
# A route, role or tier no rule names is a deviation, so it maps to <UNK> and counts. Extra
# body fields and masked classes are ordinary request detail, so unseen ones are ignored.
_IGNORED_WHEN_UNSEEN = ("key:", "pii:")


class TokenAttribution(BaseModel):
    token: str
    delta_eta: float = Field(description="How much eta falls if this token is removed")


class EtaResult(BaseModel):
    event_id: str | None = None
    eta: float | None
    nearest_rule_id: str | None = None
    rule_version: int | None = None
    attributions: list[TokenAttribution] = Field(default_factory=list)
    advisory: bool = True


@dataclass(frozen=True)
class RuleTokens:
    rule_id: str
    tokens: tuple[str, ...]


class AlignmentModel:
    def __init__(self, dim: int = 32, max_vocab_size: int = DEFAULT_MAX_VOCAB, seed: int = 376) -> None:
        if dim < 2 or max_vocab_size < 2:
            raise ValueError("dim and max_vocab_size must be at least 2")
        self.dim = dim
        self.max_vocab_size = max_vocab_size
        self.seed = seed
        self.vocabulary: dict[str, int] = {UNK: 0}
        self.embeddings: np.ndarray | None = None
        self.rule_ids: list[str] = []
        self.rule_matrix: np.ndarray | None = None
        self.loss_history: list[float] = []

    def _build_vocabulary(self, corpus: Iterable[Iterable[str]]) -> None:
        counts: Counter[str] = Counter()
        for tokens in corpus:
            counts.update(tokens)
        counts.pop(UNK, None)
        kept = counts.most_common(self.max_vocab_size - 1)
        self.vocabulary = {UNK: 0, **{token: i + 1 for i, (token, _) in enumerate(kept)}}

    def _ids(self, tokens: Iterable[str]) -> np.ndarray:
        lookup = self.vocabulary
        ids = [lookup.get(t, 0) for t in tokens if t in lookup or not t.startswith(_IGNORED_WHEN_UNSEEN)]
        return np.array(ids, dtype=np.int64)

    def _encode_ids(self, ids: np.ndarray) -> np.ndarray:
        vector = self.embeddings[ids].mean(axis=0) if len(ids) else np.zeros(self.dim)
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector

    def encode(self, tokens: Iterable[str]) -> np.ndarray:
        return self._encode_ids(self._ids(tokens))

    def fit(
        self,
        rules: Sequence[RuleTokens],
        pairs: Sequence[tuple[Sequence[str], int]],
        *,
        epochs: int = 40,
        batch_size: int = 32,
        learning_rate: float = 0.5,
        temperature: float = 0.2,
    ) -> "AlignmentModel":
        """Train on (request tokens, index of a permitting rule) pairs with InfoNCE."""
        if not rules or not pairs:
            raise ValueError("fit needs at least one rule and one pair")
        rng = np.random.default_rng(self.seed)
        self._build_vocabulary([r.tokens for r in rules] + [tokens for tokens, _ in pairs])
        self.embeddings = rng.normal(0.0, 0.1, (len(self.vocabulary), self.dim))
        request_ids = [self._ids(tokens) for tokens, _ in pairs]
        targets = np.array([target for _, target in pairs])
        rule_ids = [self._ids(rule.tokens) for rule in rules]
        order = np.arange(len(pairs))
        for _ in range(epochs):
            rng.shuffle(order)
            total, batches = 0.0, 0
            for start in range(0, len(order), batch_size):
                total += self._step(
                    [request_ids[i] for i in order[start:start + batch_size]],
                    targets[order[start:start + batch_size]],
                    rule_ids, learning_rate, temperature,
                )
                batches += 1
            self.loss_history.append(total / batches)
        kept = [i for i, rule in enumerate(rules) if rule.rule_id != _NO_RULE]
        self.rule_ids = [rules[i].rule_id for i in kept]
        self.rule_matrix = np.vstack([self._encode_ids(rule_ids[i]) for i in kept])
        return self

    def _step(self, requests, targets, rule_ids, learning_rate: float, temperature: float) -> float:
        def unit(ids):
            raw = self.embeddings[ids].mean(axis=0)
            norm = np.linalg.norm(raw) or 1.0
            return raw / norm, norm

        encoded = [unit(ids) for ids in requests]
        encoded_rules = [unit(ids) for ids in rule_ids]
        anchors = np.vstack([e[0] for e in encoded])
        keys = np.vstack([e[0] for e in encoded_rules])
        logits = anchors @ keys.T / temperature
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        rows = np.arange(len(requests))
        loss = float(-np.log(probabilities[rows, targets] + 1e-12).mean())

        error = probabilities.copy()
        error[rows, targets] -= 1.0
        anchor_grad = error @ keys / temperature
        key_grad = error.T @ anchors / temperature
        gradient = np.zeros_like(self.embeddings)

        def backward(ids, vector, norm, grad):
            # Chain rule through the normalisation and the mean over tokens.
            tangent = (grad - vector * (vector @ grad)) / norm
            np.add.at(gradient, ids, tangent / max(len(ids), 1))

        for (vector, norm), ids, grad in zip(encoded, requests, anchor_grad):
            backward(ids, vector, norm, grad)
        for (vector, norm), ids, grad in zip(encoded_rules, rule_ids, key_grad):
            backward(ids, vector, norm, grad)
        self.embeddings -= learning_rate * gradient / len(requests)
        return loss

    def eta(self, tokens: Sequence[str]) -> tuple[float, str]:
        """Cosine distance to the nearest permitting rule, and that rule's id."""
        if self.rule_matrix is None:
            raise RuntimeError("the alignment model is not fitted")
        similarities = self.rule_matrix @ self.encode(tokens)
        best = int(np.argmax(similarities))
        return float(1.0 - similarities[best]), self.rule_ids[best]

    def attributions(self, tokens: Sequence[str], top: int = 5) -> list[TokenAttribution]:
        """Leave-one-out effect of each token on eta, largest reduction first."""
        base, _ = self.eta(tokens)
        scored = []
        for index, token in enumerate(tokens):
            remainder = [*tokens[:index], *tokens[index + 1:]]
            if remainder:
                scored.append((token, base - self.eta(remainder)[0]))
        scored.sort(key=lambda item: -item[1])
        return [TokenAttribution(token=token, delta_eta=delta) for token, delta in scored[:top]]


def synthetic_pairs(
    rules: Sequence[RuleTokens], *, per_rule: int = 40, seed: int = 376
) -> list[tuple[list[str], int]]:
    """Request-like views of each rule: token dropout, as real requests omit optional fields."""
    rng = np.random.default_rng(seed)
    pairs: list[tuple[list[str], int]] = []
    for index, rule in enumerate(rules):
        tokens = list(rule.tokens)
        for _ in range(per_rule):
            keep = rng.random(len(tokens)) > 0.2
            view = [t for t, k in zip(tokens, keep) if k] or tokens[:1]
            pairs.append((view, index))
    return pairs


def with_violations(
    rules: Sequence[RuleTokens], *, per_rule: int = 40, seed: int = 377
) -> tuple[list[RuleTokens], list[tuple[list[str], int]]]:
    """Add a pseudo-rule that views with a violation are trained towards.

    A rule's request with a rate flood or an injection signal is not permitted by that rule,
    so its positive is "no permitting rule"; the pseudo-rule is dropped after training.
    """
    rng = np.random.default_rng(seed)
    extended = [*rules, RuleTokens(_NO_RULE, VIOLATION_TOKENS)]
    pairs = synthetic_pairs(extended, per_rule=per_rule, seed=seed)
    target = len(rules)
    # (tokens replaced, what replaces them): a wrong route or role is an unknown token.
    violations = [(f"{token.split(':')[0]}:", token) for token in VIOLATION_TOKENS if token != UNK]
    violations += [("route:", UNK), ("role:", UNK), ("tier:", UNK)]
    for rule in rules:
        for _ in range(per_rule):
            prefix, token = violations[rng.integers(len(violations))]
            kept = [t for t in rule.tokens if not t.startswith(prefix) and rng.random() > 0.2]
            pairs.append(([*kept, token], target))
    return extended, pairs


class AlignmentService:
    """Fit on each new rule version; a rule-bundle consumer."""

    def __init__(self, dim: int = 32, max_vocab_size: int = DEFAULT_MAX_VOCAB) -> None:
        self.dim, self.max_vocab_size = dim, max_vocab_size
        self.rule_version: int | None = None
        self._model: AlignmentModel | None = None
        self._lock = threading.Lock()

    def load_bundle(self, bundle: RuleBundle) -> None:
        permitted = [
            RuleTokens(rule.rule_id, tuple(rule.alignment_tokens))
            for rule in bundle.rules
            if rule.effect == "allow" and rule.alignment_tokens
        ]
        model = None
        if permitted:
            extended, pairs = with_violations(permitted)
            model = AlignmentModel(self.dim, self.max_vocab_size).fit(extended, pairs)
        with self._lock:
            self._model = model
            self.rule_version = bundle.version

    def analyze(self, context: UnifiedContext, top: int = 5) -> EtaResult:
        model = self._model
        if model is None:
            return EtaResult(event_id=context.event_id, eta=None, rule_version=self.rule_version)
        tokens = request_tokens(context)
        eta, nearest = model.eta(tokens)
        return EtaResult(
            event_id=context.event_id,
            eta=eta,
            nearest_rule_id=nearest,
            rule_version=self.rule_version,
            attributions=model.attributions(tokens, top),
        )

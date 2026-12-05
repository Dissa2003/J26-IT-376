"""Deterministic symbolic grounding of a UnifiedContext (research doc, Section 7.3).

Typed context fields are mapped directly to typed facts in the rule vocabulary of C2.
No learned model is involved, so the decision path cannot depend on one. A field whose
type disagrees with the vocabulary, or that the record does not have, is left out: it
stays a free variable in Z3 and can never help prove Allow. The AI score is never a fact.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import z3
from pydantic import BaseModel, Field

from shared_contracts.rule_bundle import RuleBundle
from shared_contracts.unified_context import TypedFact, UnifiedContext

_SORTS = {"string": z3.StringVal, "int": z3.IntVal, "real": z3.RealVal, "bool": z3.BoolVal}


class GroundedFacts(BaseModel):
    event_id: str
    facts: dict[str, Any] = Field(default_factory=dict)
    typed_facts: list[TypedFact] = Field(default_factory=list)
    history: list[dict[str, Any]] = Field(default_factory=list)
    rule_version: int | None = None
    skipped: list[str] = Field(default_factory=list)


def _declared_fields(context: UnifiedContext) -> dict[str, Any]:
    """Every attribute the record states. An empty identity field was not stated."""
    fields: dict[str, Any] = {
        "method": context.method,
        "route_template": context.route_template,
        "auth_valid": context.auth_valid,
        "principal_rate_rps": context.principal_rate_rps,
        "endpoint_rate_rps": context.endpoint_rate_rps,
        "injection_signals": context.injection_signals,
        "suspicious_chars": context.suspicious_chars,
        "body_bytes": context.structure.body_bytes,
        "node_count": context.structure.node_count,
        "max_depth": context.structure.max_depth,
        "array_count": context.structure.array_count,
    }
    if context.principal_role:
        fields["principal_role"] = context.principal_role
    if context.account_tier:
        fields["account_tier"] = context.account_tier
    # Declared fields win: a body field must not be able to pose as request metadata.
    for name, value in context.numeric_fields.items():
        fields.setdefault(name, value)
    return fields


def _matches(sort: str, value: Any) -> bool:
    if sort == "string":
        return isinstance(value, str)
    if sort == "bool":
        return isinstance(value, bool)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False
    return sort == "real" or float(value).is_integer()


def _natural_sort(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, str):
        return "string"
    return "int" if isinstance(value, int) else "real"


def ground_context(
    context: UnifiedContext, vocabulary: Mapping[str, str] | None = None, rule_version: int | None = None
) -> GroundedFacts:
    """Ground a record; with ``vocabulary`` only attributes the rules use, type-checked."""
    fields = _declared_fields(context)
    facts: dict[str, Any] = {}
    typed: list[TypedFact] = []
    skipped: list[str] = []
    for name, value in fields.items():
        if vocabulary is None:
            sort = _natural_sort(value)
        else:
            sort = vocabulary.get(name)
            if sort is None:
                continue
            if not _matches(sort, value):
                skipped.append(name)
                continue
            if sort == "int":
                value = int(value)
        facts[name] = value
        typed.append(TypedFact(name=name, sort=sort, value=value))
    return GroundedFacts(
        event_id=context.event_id,
        facts=facts,
        typed_facts=typed,
        history=[event.model_dump() for event in context.history],
        rule_version=rule_version,
        skipped=skipped,
    )


def to_z3_constants(facts: list[TypedFact], ctx: z3.Context | None = None) -> dict[str, z3.ExprRef]:
    """The typed facts as Z3 constants (``StringVal``, ``RealVal``, ``IntVal``, ``BoolVal``)."""
    constants = {}
    for fact in facts:
        value = str(fact.value) if fact.sort == "real" else fact.value
        constants[fact.name] = _SORTS[fact.sort](value, ctx=ctx)
    return constants


class RuleVocabulary:
    """The attribute vocabulary of the newest rule set; a rule-bundle consumer."""

    def __init__(self) -> None:
        self.rule_version: int | None = None
        self.sorts: dict[str, str] | None = None
        self.bundle: RuleBundle | None = None

    def load_bundle(self, bundle: RuleBundle) -> None:
        self.sorts = dict(bundle.attribute_sorts)
        self.bundle = bundle
        self.rule_version = bundle.version

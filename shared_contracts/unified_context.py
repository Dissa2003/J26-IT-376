"""UnifiedContext v2: the typed record C1 emits for C3 and C4 (research doc, Section 7.1.6).

Identity fields come only from verified JWT claims; client-controlled telemetry is
excluded because the client can forge it. Personal data never appears here: masked
leaves are listed by path, class and length only.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION_V2 = 2

ScoreStatus = Literal["PRESENT", "MISSING", "LATE"]


class MaskedField(BaseModel):
    json_path: str
    pii_class: str
    length: int


class Structure(BaseModel):
    node_count: int = 0
    max_depth: int = 0
    array_count: int = 0
    body_bytes: int = 0
    srr: float = 1.0


class SessionEvent(BaseModel):
    """One earlier allowed request of the session, for bounded LTLf rules."""

    route_template: str
    method: str


class UnifiedContext(BaseModel):
    event_id: str = Field(description="64-bit id as a decimal string")
    recv_ts_ns: int
    y_status: ScoreStatus
    ai_score: float | None = None
    method: str
    route_template: str
    principal_role: str = ""
    account_tier: str = ""
    auth_valid: bool = False
    principal_rate_rps: int = 0
    endpoint_rate_rps: int = 0
    injection_signals: int = 0
    suspicious_chars: int = 0
    numeric_fields: dict[str, float] = Field(default_factory=dict)
    masked: list[MaskedField] = Field(default_factory=list)
    structure: Structure = Field(default_factory=Structure)
    dense_features: list[float] = Field(default_factory=list)
    schema_version: int = SCHEMA_VERSION_V2
    parse_ok: bool = True
    admitted: bool = True
    history: list[SessionEvent] = Field(default_factory=list)
    masked_body: Any = None


class CaptureResponse(BaseModel):
    context: UnifiedContext
    protobuf_bytes: int
    stage_timings_ms: dict[str, float]


class TypedFact(BaseModel):
    name: str
    sort: Literal["string", "int", "real", "bool"]
    value: str | int | float | bool


class AuditTrace(BaseModel):
    """One decision: rule ids, PII-free facts, solver result and per-stage timings."""

    event_id: str
    decision: str
    ai_decision: str
    ai_score: float | None
    y_status: str
    override_applied: bool
    override_reason: str
    z3_status: str | None = None
    entailment: str | None = None
    supporting_rule_ids: list[str] = Field(default_factory=list)
    rule_version: int | None = None
    ruleset_hash: str | None = None
    facts: dict[str, Any] = Field(default_factory=dict)
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    total_ms: float = 0.0
    eta: float | None = None
    eta_top_tokens: list[str] = Field(default_factory=list)
    route_template: str = ""
    method: str = ""
    upstream_status: int | None = None
    created_at: str = ""

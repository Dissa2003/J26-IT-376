"""Shared token vocabulary of the advisory alignment model (C2 rules, C3 requests).

Tokens are bounded by construction: routes are templates, rates and sizes are buckets,
and no literal body value or personal data ever becomes a token.
"""

from __future__ import annotations

from collections.abc import Iterable

from .unified_context import UnifiedContext

RATE_BUCKETS: tuple[tuple[str, float], ...] = (
    ("idle", 5),
    ("normal", 20),
    ("elevated", 100),
    ("flood", float("inf")),
)
SIZE_BUCKETS: tuple[tuple[str, float], ...] = (
    ("small", 1024),
    ("medium", 65_536),
    ("large", 1_048_576),
    ("huge", float("inf")),
)
_FIELD_PREFIX = {
    "principal_role": "role",
    "account_tier": "tier",
    "route_template": "route",
    "method": "method",
}


def bucket(buckets: Iterable[tuple[str, float]], value: float) -> str:
    for name, high in buckets:
        if value <= high:
            return name
    raise ValueError(f"{value} is outside every bucket")


def field_token(attribute: str, value: object) -> str:
    if attribute == "auth_valid":
        return f"auth:{'valid' if value else 'invalid'}"
    if attribute == "injection_signals":
        return f"signals:{'none' if value == 0 else 'some'}"
    prefix = _FIELD_PREFIX.get(attribute)
    return f"{prefix}:{value}" if prefix else f"key:{attribute}"


def request_tokens(context: UnifiedContext) -> list[str]:
    tokens = [
        field_token("method", context.method),
        field_token("route_template", context.route_template),
        field_token("auth_valid", context.auth_valid),
        field_token("injection_signals", context.injection_signals),
        f"rate:{bucket(RATE_BUCKETS, context.principal_rate_rps)}",
        f"size:{bucket(SIZE_BUCKETS, context.structure.body_bytes)}",
    ]
    if context.principal_role:
        tokens.append(field_token("principal_role", context.principal_role))
    if context.account_tier:
        tokens.append(field_token("account_tier", context.account_tier))
    tokens.extend(f"key:{name}" for name in sorted(context.numeric_fields))
    tokens.extend(f"pii:{item.pii_class}" for item in context.masked)
    return tokens

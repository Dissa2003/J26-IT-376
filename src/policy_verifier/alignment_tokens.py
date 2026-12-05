"""Rule tokens for C3's advisory alignment model, in the request token vocabulary."""

from __future__ import annotations

from shared_contracts.alignment import RATE_BUCKETS, SIZE_BUCKETS, field_token

from .rule_ast import And, BoolAttr, CmpOp, Comparison, Expr, Membership, Not, Or, Rule, Temporal

_BUCKETED = {"principal_rate_rps": ("rate", RATE_BUCKETS), "body_bytes": ("size", SIZE_BUCKETS)}


def _covered(prefix: str, buckets, limit: float) -> list[str]:
    tokens = []
    low = 0
    for name, high in buckets:
        if low <= limit:
            tokens.append(f"{prefix}:{name}")
        low = high + 1
    return tokens


def _expr_tokens(expr: Expr) -> list[str]:
    if isinstance(expr, (And, Or)):
        return [token for operand in expr.operands for token in _expr_tokens(operand)]
    if isinstance(expr, Temporal):
        return [f"history:{token}" for operand in expr.operands for token in _expr_tokens(operand)]
    if isinstance(expr, Not):
        return [f"not:{token}" for token in _expr_tokens(expr.operand)]
    if isinstance(expr, BoolAttr):
        return [field_token(expr.attribute, True)]
    if isinstance(expr, Membership):
        return [field_token(expr.attribute, value) for value in expr.values]
    if isinstance(expr, Comparison):
        if expr.attribute in _BUCKETED and expr.op in (CmpOp.LE, CmpOp.LT, CmpOp.EQ):
            prefix, buckets = _BUCKETED[expr.attribute]
            return _covered(prefix, buckets, float(expr.value))
        if expr.op is CmpOp.EQ or expr.attribute == "injection_signals":
            return [field_token(expr.attribute, expr.value)]
        return [f"key:{expr.attribute}"]
    return []


def rule_alignment_tokens(rule: Rule) -> list[str]:
    """The tokens a request conforming to this rule would show."""
    return sorted(set(_expr_tokens(rule.condition)))

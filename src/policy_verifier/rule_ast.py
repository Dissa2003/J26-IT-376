"""Typed AST for the attribute policy DSL (see ``GRAMMAR.md``, "Attribute rule DSL").

Nodes are frozen dataclasses so that two parses of the same canonical text
compare equal; the round-trip property (parse -> pretty-print -> parse) is
checked on these values.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Union

Value = Union[str, int, float, bool]


class Effect(str, Enum):
    ALLOW = "allow"
    DENY = "deny"


class CmpOp(str, Enum):
    EQ = "=="
    NE = "!="
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="


class TemporalOp(str, Enum):
    ONCE = "once"
    HISTORICALLY = "historically"
    PREVIOUSLY = "previously"
    SINCE = "since"


@dataclass(frozen=True)
class Comparison:
    attribute: str
    op: CmpOp
    value: Value


@dataclass(frozen=True)
class Membership:
    attribute: str
    values: tuple[Value, ...]


@dataclass(frozen=True)
class BoolAttr:
    attribute: str


@dataclass(frozen=True)
class Const:
    value: bool


@dataclass(frozen=True)
class Not:
    operand: "Expr"


@dataclass(frozen=True)
class And:
    operands: tuple["Expr", ...]


@dataclass(frozen=True)
class Or:
    operands: tuple["Expr", ...]


@dataclass(frozen=True)
class Temporal:
    op: TemporalOp
    operands: tuple["Expr", ...]


Expr = Union[Comparison, Membership, BoolAttr, Const, Not, And, Or, Temporal]


@dataclass(frozen=True)
class Rule:
    rule_id: str
    effect: Effect
    condition: Expr
    override_eligible: bool = False
    approved_widening: bool = False
    window: int | None = None

    @property
    def is_temporal(self) -> bool:
        return contains_temporal(self.condition)


@dataclass(frozen=True)
class RuleSet:
    rules: tuple[Rule, ...]

    def get(self, rule_id: str) -> Rule | None:
        return next((rule for rule in self.rules if rule.rule_id == rule_id), None)


def children(expr: Expr) -> tuple[Expr, ...]:
    if isinstance(expr, Not):
        return (expr.operand,)
    if isinstance(expr, (And, Or, Temporal)):
        return expr.operands
    return ()


def contains_temporal(expr: Expr) -> bool:
    return isinstance(expr, Temporal) or any(contains_temporal(c) for c in children(expr))


def attributes_of(expr: Expr) -> set[str]:
    if isinstance(expr, (Comparison, Membership, BoolAttr)):
        return {expr.attribute}
    found: set[str] = set()
    for child in children(expr):
        found |= attributes_of(child)
    return found

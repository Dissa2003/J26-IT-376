"""Lark grammar and parser for the attribute policy DSL.

The grammar is deterministic (LALR): text either parses into exactly one
:class:`~.rule_ast.RuleSet` or is rejected with a line/column error. Nothing is
inferred from free text. ``pretty`` prints the canonical form, and
``parse_rules(pretty(rules)) == rules`` holds for every parsed rule set.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

from lark import Lark, Token, Transformer, v_args
from lark.exceptions import LarkError, UnexpectedInput, VisitError

from .rule_ast import (
    And,
    BoolAttr,
    CmpOp,
    Comparison,
    Const,
    Effect,
    Expr,
    Membership,
    Not,
    Or,
    Rule,
    RuleSet,
    Temporal,
    TemporalOp,
    Value,
)

MAX_WINDOW = 256

GRAMMAR = r"""
start: rule*

rule: "rule" RULE_ID flags? ":" effect "if" expr ";"?

flags: "[" flag ("," flag)* "]"
flag: FLAG_NAME ("=" INT)?

effect: "allow" -> allow
      | "deny"  -> deny

?expr: or_expr
?or_expr: and_expr ("or" and_expr)*
?and_expr: unary ("and" unary)*
?unary: "not" unary -> negation
      | atom
?atom: comparison
     | membership
     | temporal
     | "true"  -> true
     | "false" -> false
     | "(" expr ")"
     | ATTR    -> bool_attr

comparison: ATTR comp_op value
membership: ATTR "in" "[" value ("," value)* "]"

temporal: "once" "(" expr ")"         -> once
        | "historically" "(" expr ")" -> historically
        | "previously" "(" expr ")"   -> previously
        | "since" "(" expr "," expr ")" -> since

comp_op: "==" -> eq
       | "!=" -> ne
       | "<=" -> le
       | ">=" -> ge
       | "<"  -> lt
       | ">"  -> gt
       | "is" "not" -> ne
       | "is" -> eq
       | "at" "most" -> le
       | "at" "least" -> ge
       | "above" -> gt
       | "below" -> lt

?value: ESCAPED_STRING -> string
      | SIGNED_NUMBER  -> number
      | "true"  -> true
      | "false" -> false

ATTR: /[a-z_][a-z0-9_]*/
RULE_ID: /[A-Za-z_][A-Za-z0-9_\-]*/
FLAG_NAME: /[a-z_]+/
COMMENT: /#[^\n]*/

%import common.ESCAPED_STRING
%import common.SIGNED_NUMBER
%import common.INT
%import common.WS
%ignore WS
%ignore COMMENT
"""

# Readable names accepted in rules, mapped to UnifiedContext v2 field names.
ATTRIBUTE_ALIASES: dict[str, str] = {
    "role": "principal_role",
    "tier": "account_tier",
    "path": "route_template",
    "route": "route_template",
    "principal_rate": "principal_rate_rps",
    "endpoint_rate": "endpoint_rate_rps",
    "payload_size": "body_bytes",
    "body_size": "body_bytes",
}

_KNOWN_FLAGS = {"override_eligible", "approved_widening", "window"}
RESERVED_WORDS = frozenset({
    "rule", "allow", "deny", "if", "and", "or", "not", "true", "false", "in",
    "is", "at", "most", "least", "above", "below",
    "once", "historically", "previously", "since",
})


class PolicyDSLError(ValueError):
    """Raised for text outside the grammar or a semantically invalid rule header."""

    def __init__(self, message: str, line: int | None = None, column: int | None = None) -> None:
        location = f" (line {line}, column {column})" if line is not None else ""
        super().__init__(f"{message}{location}")
        self.line = line
        self.column = column


def canonical_attribute(name: str) -> str:
    return ATTRIBUTE_ALIASES.get(name, name)


def _attribute(token: Token) -> str:
    name = str(token)
    if name in RESERVED_WORDS:
        raise PolicyDSLError(f"Reserved word {name!r} cannot be an attribute", token.line, token.column)
    return canonical_attribute(name)


@v_args(inline=True)
class _ToAst(Transformer):
    def start(self, *rules: Rule) -> RuleSet:
        seen: set[str] = set()
        for rule in rules:
            if rule.rule_id in seen:
                raise PolicyDSLError(f"Duplicate rule id {rule.rule_id!r}")
            seen.add(rule.rule_id)
        return RuleSet(rules=tuple(rules))

    def rule(self, rule_id: Token, *rest):
        flags: dict[str, int | bool] = {}
        if len(rest) == 3:
            flags, effect, condition = rest
        else:
            effect, condition = rest
        window = flags.get("window")
        rule = Rule(
            rule_id=str(rule_id),
            effect=effect,
            condition=condition,
            override_eligible=bool(flags.get("override_eligible", False)),
            approved_widening=bool(flags.get("approved_widening", False)),
            window=None if window is None else int(window),
        )
        if rule.is_temporal and rule.window is None:
            raise PolicyDSLError(
                f"Rule {rule.rule_id!r} uses temporal operators and needs a bounded [window=N]",
                rule_id.line,
                rule_id.column,
            )
        if rule.window is not None and not 1 <= rule.window <= MAX_WINDOW:
            raise PolicyDSLError(
                f"Rule {rule.rule_id!r}: window must be between 1 and {MAX_WINDOW}",
                rule_id.line,
                rule_id.column,
            )
        return rule

    def flags(self, *items: tuple[str, int | bool]) -> dict[str, int | bool]:
        result: dict[str, int | bool] = {}
        for name, value in items:
            if name in result:
                raise PolicyDSLError(f"Duplicate flag {name!r}")
            result[name] = value
        return result

    def flag(self, name: Token, value: Token | None = None) -> tuple[str, int | bool]:
        key = str(name)
        if key not in _KNOWN_FLAGS:
            raise PolicyDSLError(f"Unknown rule flag {key!r}", name.line, name.column)
        if key == "window":
            if value is None:
                raise PolicyDSLError("window flag needs a value, e.g. [window=20]", name.line, name.column)
            return key, int(value)
        if value is not None:
            raise PolicyDSLError(f"Flag {key!r} takes no value", name.line, name.column)
        return key, True

    def allow(self) -> Effect:
        return Effect.ALLOW

    def deny(self) -> Effect:
        return Effect.DENY

    def or_expr(self, *operands: Expr) -> Expr:
        return Or(operands=tuple(operands))

    def and_expr(self, *operands: Expr) -> Expr:
        return And(operands=tuple(operands))

    def negation(self, operand: Expr) -> Expr:
        return Not(operand=operand)

    def true(self) -> Const:
        return Const(True)

    def false(self) -> Const:
        return Const(False)

    def bool_attr(self, name: Token) -> BoolAttr:
        return BoolAttr(attribute=_attribute(name))

    def comparison(self, name: Token, op: CmpOp, value: Value | Const) -> Comparison:
        return Comparison(
            attribute=_attribute(name), op=op, value=_plain(value)
        )

    def membership(self, name: Token, *values: Value | Const) -> Membership:
        plain = tuple(_plain(value) for value in values)
        return Membership(attribute=_attribute(name), values=plain)

    def once(self, operand: Expr) -> Temporal:
        return Temporal(TemporalOp.ONCE, (operand,))

    def historically(self, operand: Expr) -> Temporal:
        return Temporal(TemporalOp.HISTORICALLY, (operand,))

    def previously(self, operand: Expr) -> Temporal:
        return Temporal(TemporalOp.PREVIOUSLY, (operand,))

    def since(self, left: Expr, right: Expr) -> Temporal:
        return Temporal(TemporalOp.SINCE, (left, right))

    def eq(self) -> CmpOp:
        return CmpOp.EQ

    def ne(self) -> CmpOp:
        return CmpOp.NE

    def lt(self) -> CmpOp:
        return CmpOp.LT

    def le(self) -> CmpOp:
        return CmpOp.LE

    def gt(self) -> CmpOp:
        return CmpOp.GT

    def ge(self) -> CmpOp:
        return CmpOp.GE

    def string(self, token: Token) -> str:
        try:
            value = json.loads(str(token))
        except json.JSONDecodeError as exc:
            raise PolicyDSLError(f"Invalid string literal {token!s}", token.line, token.column) from exc
        return value

    def number(self, token: Token) -> int | float:
        text = str(token)
        if any(marker in text for marker in ".eE"):
            return float(text)
        return int(text)


def _plain(value: Value | Const) -> Value:
    return value.value if isinstance(value, Const) else value


_PARSER = Lark(GRAMMAR, parser="lalr", maybe_placeholders=False)


def parse_rules(text: str) -> RuleSet:
    """Parse DSL text into a rule set or raise :class:`PolicyDSLError`."""
    try:
        tree = _PARSER.parse(text)
    except UnexpectedInput as exc:
        raise PolicyDSLError(
            f"Text is outside the policy grammar: {exc.__class__.__name__}",
            getattr(exc, "line", None),
            getattr(exc, "column", None),
        ) from exc
    except LarkError as exc:
        raise PolicyDSLError(f"Text is outside the policy grammar: {exc}") from exc
    try:
        return _ToAst().transform(tree)
    except VisitError as exc:
        if isinstance(exc.orig_exc, PolicyDSLError):
            raise exc.orig_exc from None
        raise


# --- canonical pretty printer -------------------------------------------------

_PRECEDENCE = {Or: 1, And: 2, Not: 3}


def format_value(value: Value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return repr(value)


def pretty_expr(expr: Expr, parent_precedence: int = 0) -> str:
    if isinstance(expr, Comparison):
        return f"{expr.attribute} {expr.op.value} {format_value(expr.value)}"
    if isinstance(expr, Membership):
        return f"{expr.attribute} in [{', '.join(format_value(v) for v in expr.values)}]"
    if isinstance(expr, BoolAttr):
        return expr.attribute
    if isinstance(expr, Const):
        return "true" if expr.value else "false"
    if isinstance(expr, Temporal):
        args = ", ".join(pretty_expr(operand) for operand in expr.operands)
        return f"{expr.op.value}({args})"
    precedence = _PRECEDENCE[type(expr)]
    if isinstance(expr, Not):
        text = f"not {pretty_expr(expr.operand, precedence)}"
    else:
        joiner = " or " if isinstance(expr, Or) else " and "
        # Same-precedence children are parenthesised so the tree shape survives
        # a round trip (the parser flattens a or b or c into one node).
        text = joiner.join(pretty_expr(operand, precedence + 1) for operand in expr.operands)
    return f"({text})" if precedence < parent_precedence else text


def pretty_rule(rule: Rule) -> str:
    flags: list[str] = []
    if rule.override_eligible:
        flags.append("override_eligible")
    if rule.approved_widening:
        flags.append("approved_widening")
    if rule.window is not None:
        flags.append(f"window={rule.window}")
    header = f"rule {rule.rule_id}" + (f" [{', '.join(flags)}]" if flags else "")
    return f"{header}:\n    {rule.effect.value} if {pretty_expr(rule.condition)};\n"


def pretty(rules: RuleSet | Iterable[Rule]) -> str:
    items = rules.rules if isinstance(rules, RuleSet) else tuple(rules)
    return "\n".join(pretty_rule(rule) for rule in items)

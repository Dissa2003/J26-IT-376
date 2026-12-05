"""Type checking and translation of DSL rules to FOL, LTLf and Z3.

Single-request rules are quantifier-free formulas over typed request
attributes. Rules that use ``once``/``historically``/``previously``/``since``
are past-time LTL over a finite trace (LTLf), unrolled over a bounded session
window: offset 0 is the current request and offset ``k`` is the event ``k``
steps earlier. ``__present@k`` marks whether that history slot exists, so one
encoding covers every history length from 0 to the window.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

import z3

from .lark_parser import PolicyDSLError, format_value, pretty_rule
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
    attributes_of,
    children,
)


class AttrType(str, Enum):
    STRING = "string"
    INT = "int"
    REAL = "real"
    BOOL = "bool"


@dataclass(frozen=True)
class AttributeSpec:
    name: str
    type: AttrType
    source: str  # "unified_context", "numeric_fields" or "undeclared"
    non_negative: bool = False
    allowed_values: tuple[str, ...] | None = None


# Request attributes C1 supplies in UnifiedContext v2 (research doc, Section 7.1.6).
UNIFIED_CONTEXT_ATTRIBUTES: dict[str, AttributeSpec] = {
    spec.name: spec
    for spec in (
        AttributeSpec("method", AttrType.STRING, "unified_context",
                      allowed_values=("GET", "POST", "PUT", "PATCH", "DELETE")),
        AttributeSpec("route_template", AttrType.STRING, "unified_context"),
        AttributeSpec("principal_role", AttrType.STRING, "unified_context"),
        AttributeSpec("account_tier", AttrType.STRING, "unified_context"),
        AttributeSpec("auth_valid", AttrType.BOOL, "unified_context"),
        AttributeSpec("principal_rate_rps", AttrType.INT, "unified_context", non_negative=True),
        AttributeSpec("endpoint_rate_rps", AttrType.INT, "unified_context", non_negative=True),
        AttributeSpec("injection_signals", AttrType.INT, "unified_context", non_negative=True),
        AttributeSpec("suspicious_chars", AttrType.INT, "unified_context", non_negative=True),
        AttributeSpec("body_bytes", AttrType.INT, "unified_context", non_negative=True),
        AttributeSpec("node_count", AttrType.INT, "unified_context", non_negative=True),
        AttributeSpec("max_depth", AttrType.INT, "unified_context", non_negative=True),
        AttributeSpec("array_count", AttrType.INT, "unified_context", non_negative=True),
    )
}

# The override must be independent of the AI score it corrects (safety principle 1).
FORBIDDEN_ATTRIBUTES = frozenset({"ai_score", "threat_score", "y_status", "dense_features"})

RATE_ATTRIBUTE = "principal_rate_rps"
PAYLOAD_ATTRIBUTE = "body_bytes"
INJECTION_ATTRIBUTE = "injection_signals"
ROUTE_ATTRIBUTE = "route_template"
METHOD_ATTRIBUTE = "method"


class RuleCompileError(PolicyDSLError):
    """A rule parses but is not well typed."""


def _value_type(value: Value) -> AttrType:
    if isinstance(value, bool):
        return AttrType.BOOL
    if isinstance(value, str):
        return AttrType.STRING
    return AttrType.REAL


def _compatible(declared: AttrType, used: AttrType) -> bool:
    if declared in (AttrType.INT, AttrType.REAL):
        return used in (AttrType.INT, AttrType.REAL)
    return declared == used


def infer_schema(rules: RuleSet | Iterable[Rule]) -> dict[str, AttributeSpec]:
    """Return the typed attribute vocabulary used by ``rules``.

    Declared UnifiedContext fields keep their declared type; any other
    attribute takes the type of its first use and every later use must agree.
    Raises :class:`RuleCompileError` on a type error or a forbidden attribute.
    """
    items = rules.rules if isinstance(rules, RuleSet) else tuple(rules)
    schema: dict[str, AttributeSpec] = {}

    def use(rule: Rule, name: str, used: AttrType, op: CmpOp | None = None) -> None:
        if name in FORBIDDEN_ATTRIBUTES:
            raise RuleCompileError(
                f"Rule {rule.rule_id!r}: {name!r} cannot appear in a policy rule; "
                "an override must not depend on the AI score it corrects"
            )
        spec = schema.get(name) or UNIFIED_CONTEXT_ATTRIBUTES.get(name)
        if spec is None:
            spec = AttributeSpec(
                name,
                used,
                "numeric_fields" if used is AttrType.REAL else "undeclared",
            )
        if not _compatible(spec.type, used):
            raise RuleCompileError(
                f"Rule {rule.rule_id!r}: attribute {name!r} is {spec.type.value} "
                f"but is used as {used.value}"
            )
        if op is not None and spec.type in (AttrType.STRING, AttrType.BOOL) and op not in (
            CmpOp.EQ,
            CmpOp.NE,
        ):
            raise RuleCompileError(
                f"Rule {rule.rule_id!r}: ordering {op.value!r} is not defined for "
                f"{spec.type.value} attribute {name!r}"
            )
        schema[name] = spec

    def visit(rule: Rule, expr: Expr) -> None:
        if isinstance(expr, Comparison):
            use(rule, expr.attribute, _value_type(expr.value), expr.op)
        elif isinstance(expr, Membership):
            kinds = {_value_type(value) for value in expr.values}
            if len(kinds) != 1:
                raise RuleCompileError(
                    f"Rule {rule.rule_id!r}: values for {expr.attribute!r} mix types"
                )
            use(rule, expr.attribute, kinds.pop())
        elif isinstance(expr, BoolAttr):
            use(rule, expr.attribute, AttrType.BOOL)
        for child in children(expr):
            visit(rule, child)

    for rule in items:
        visit(rule, rule.condition)
    for spec in schema.values():
        if spec.allowed_values is None:
            continue
        for rule in items:
            for value in _literal_values(rule.condition, spec.name):
                if value not in spec.allowed_values:
                    raise RuleCompileError(
                        f"Rule {rule.rule_id!r}: {value!r} is not a valid {spec.name} "
                        f"(expected one of {', '.join(spec.allowed_values)})"
                    )
    return schema


def _literal_values(expr: Expr, attribute: str) -> list[Value]:
    found: list[Value] = []
    if isinstance(expr, Comparison) and expr.attribute == attribute:
        found.append(expr.value)
    elif isinstance(expr, Membership) and expr.attribute == attribute:
        found.extend(expr.values)
    for child in children(expr):
        found.extend(_literal_values(child, attribute))
    return found


def var_name(attribute: str, offset: int) -> str:
    return attribute if offset == 0 else f"{attribute}@{offset}"


def present_name(offset: int) -> str:
    return f"__present@{offset}"


OTHER_STRING_CODE = -1
OTHER_STRING = "<other value>"


def string_literals(rules: Iterable[Rule], schema: Mapping[str, AttributeSpec]) -> dict[str, dict[str, int]]:
    """Integer code for every string literal a rule set compares an attribute with."""
    literals: dict[str, set[str]] = {
        name: set(spec.allowed_values or ())
        for name, spec in schema.items()
        if spec.type is AttrType.STRING
    }
    for rule in rules:
        for name in literals:
            literals[name].update(str(v) for v in _literal_values(rule.condition, name))
    return {
        name: {value: code for code, value in enumerate(sorted(values))}
        for name, values in literals.items()
    }


class Z3Encoder:
    """Build Z3 terms for rules over one attribute vocabulary.

    Variables are created on first use and shared, so several rules encoded by
    one encoder talk about the same request. ``domain`` returns the attribute
    domain axioms for every variable created so far.

    With ``string_codes`` (see :meth:`interning`) string attributes are encoded
    as integers: each literal used by the rules gets a code and every other
    string maps to ``OTHER_STRING_CODE``. Rules only compare strings with
    literals for (in)equality, so this gives the same answers as the string
    theory while keeping every query in linear integer arithmetic.
    """

    def __init__(
        self,
        schema: Mapping[str, AttributeSpec],
        window: int = 0,
        ctx: z3.Context | None = None,
        string_codes: Mapping[str, Mapping[str, int]] | None = None,
    ) -> None:
        self.schema = dict(schema)
        self.window = window
        self.ctx = ctx
        self.string_codes = (
            None if string_codes is None
            else {name: dict(codes) for name, codes in string_codes.items()}
        )
        self._bound = window
        self._vars: dict[tuple[str, int], z3.ExprRef] = {}

    @classmethod
    def interning(
        cls,
        schema: Mapping[str, AttributeSpec],
        rules: Iterable[Rule],
        window: int = 0,
        ctx: z3.Context | None = None,
    ) -> "Z3Encoder":
        return cls(schema, window, ctx, string_literals(rules, schema))

    def _interned(self, spec: AttributeSpec) -> bool:
        return self.string_codes is not None and spec.type is AttrType.STRING

    def decode(self, attribute: str, value: object) -> object:
        """Map a model value back to the attribute's own type (string codes to strings)."""
        spec = self.schema.get(attribute)
        if spec is None or not self._interned(spec) or not isinstance(value, int):
            return value
        names = {code: text for text, code in self.string_codes.get(attribute, {}).items()}
        return names.get(value, OTHER_STRING)

    def encode_rule(self, rule: Rule) -> z3.BoolRef:
        """Encode a rule's condition with temporal operators bounded by its own window."""
        window = rule.window or 0
        if window > self.window:
            raise ValueError(f"Rule {rule.rule_id!r} window {window} exceeds encoder window {self.window}")
        self._bound = window
        try:
            return self.encode(rule.condition)
        finally:
            self._bound = self.window

    def var(self, attribute: str, offset: int = 0) -> z3.ExprRef:
        key = (attribute, offset)
        if key not in self._vars:
            spec = self.schema[attribute]
            name = var_name(attribute, offset)
            factory = {
                AttrType.STRING: z3.Int if self._interned(spec) else z3.String,
                AttrType.INT: z3.Int,
                AttrType.REAL: z3.Real,
                AttrType.BOOL: z3.Bool,
            }[spec.type]
            self._vars[key] = factory(name, ctx=self.ctx)
        return self._vars[key]

    def has_var(self, attribute: str, offset: int = 0) -> bool:
        return (attribute, offset) in self._vars

    def present(self, offset: int) -> z3.BoolRef:
        if offset == 0:
            return z3.BoolVal(True, ctx=self.ctx)
        return z3.Bool(present_name(offset), ctx=self.ctx)

    def value(self, attribute: str, value: Value) -> z3.ExprRef:
        spec = self.schema[attribute]
        if self._interned(spec):
            code = self.string_codes.get(attribute, {}).get(str(value), OTHER_STRING_CODE)
            return z3.IntVal(code, ctx=self.ctx)
        if spec.type is AttrType.STRING:
            return z3.StringVal(str(value), ctx=self.ctx)
        if spec.type is AttrType.BOOL:
            return z3.BoolVal(bool(value), ctx=self.ctx)
        if spec.type is AttrType.INT and isinstance(value, int):
            return z3.IntVal(value, ctx=self.ctx)
        return z3.RealVal(str(value), ctx=self.ctx)

    def encode(self, expr: Expr, offset: int = 0) -> z3.BoolRef:
        if isinstance(expr, Const):
            return z3.BoolVal(expr.value, ctx=self.ctx)
        if isinstance(expr, BoolAttr):
            return self.var(expr.attribute, offset)
        if isinstance(expr, Comparison):
            left = self.var(expr.attribute, offset)
            right = self.value(expr.attribute, expr.value)
            return {
                CmpOp.EQ: lambda: left == right,
                CmpOp.NE: lambda: left != right,
                CmpOp.LT: lambda: left < right,
                CmpOp.LE: lambda: left <= right,
                CmpOp.GT: lambda: left > right,
                CmpOp.GE: lambda: left >= right,
            }[expr.op]()
        if isinstance(expr, Membership):
            target = self.var(expr.attribute, offset)
            return z3.Or(*(target == self.value(expr.attribute, v) for v in expr.values))
        if isinstance(expr, Not):
            return z3.Not(self.encode(expr.operand, offset))
        if isinstance(expr, And):
            return z3.And(*(self.encode(operand, offset) for operand in expr.operands))
        if isinstance(expr, Or):
            return z3.Or(*(self.encode(operand, offset) for operand in expr.operands))
        if isinstance(expr, Temporal):
            return self._temporal(expr, offset)
        raise TypeError(f"Unknown expression node {expr!r}")

    def _temporal(self, expr: Temporal, offset: int) -> z3.BoolRef:
        false = z3.BoolVal(False, ctx=self.ctx)
        steps = range(offset, self._bound + 1)
        if expr.op is TemporalOp.ONCE:
            (operand,) = expr.operands
            return z3.Or(false, *(z3.And(self.present(k), self.encode(operand, k)) for k in steps))
        if expr.op is TemporalOp.HISTORICALLY:
            (operand,) = expr.operands
            return z3.And(
                z3.BoolVal(True, ctx=self.ctx),
                *(z3.Implies(self.present(k), self.encode(operand, k)) for k in steps),
            )
        if expr.op is TemporalOp.PREVIOUSLY:
            (operand,) = expr.operands
            if offset + 1 > self._bound:
                return false
            return z3.And(self.present(offset + 1), self.encode(operand, offset + 1))
        if expr.op is TemporalOp.SINCE:
            left, right = expr.operands
            disjuncts = []
            for k in steps:
                held = [self.encode(left, m) for m in range(offset, k)]
                disjuncts.append(z3.And(self.present(k), self.encode(right, k), *held))
            return z3.Or(false, *disjuncts)
        raise TypeError(f"Unknown temporal operator {expr.op!r}")

    def domain(self) -> list[z3.BoolRef]:
        axioms: list[z3.BoolRef] = []
        for (attribute, _), variable in self._vars.items():
            spec = self.schema[attribute]
            if spec.non_negative:
                axioms.append(variable >= 0)
            if spec.allowed_values:
                axioms.append(
                    z3.Or(*(variable == self.value(attribute, v) for v in spec.allowed_values))
                )
        # A slot can only exist if every more recent slot exists.
        for offset in range(1, self.window):
            axioms.append(z3.Implies(self.present(offset + 1), self.present(offset)))
        return axioms

    def variables(self) -> dict[str, z3.ExprRef]:
        return {var_name(attr, offset): v for (attr, offset), v in self._vars.items()}


# --- FOL / LTLf rendering -----------------------------------------------------

_LTL_SYMBOL = {
    TemporalOp.ONCE: "O",
    TemporalOp.HISTORICALLY: "H",
    TemporalOp.PREVIOUSLY: "Y",
}
_FOL_OP = {
    CmpOp.EQ: "=",
    CmpOp.NE: "≠",
    CmpOp.LT: "<",
    CmpOp.LE: "≤",
    CmpOp.GT: ">",
    CmpOp.GE: "≥",
}


def render_condition(expr: Expr, var: str = "r") -> str:
    if isinstance(expr, Comparison):
        return f"{expr.attribute}({var}) {_FOL_OP[expr.op]} {format_value(expr.value)}"
    if isinstance(expr, Membership):
        values = ", ".join(format_value(v) for v in expr.values)
        return f"{expr.attribute}({var}) ∈ {{{values}}}"
    if isinstance(expr, BoolAttr):
        return f"{expr.attribute}({var})"
    if isinstance(expr, Const):
        return "⊤" if expr.value else "⊥"
    if isinstance(expr, Not):
        return f"¬{_wrap(expr.operand, var)}"
    if isinstance(expr, And):
        return " ∧ ".join(_wrap(operand, var) for operand in expr.operands)
    if isinstance(expr, Or):
        return " ∨ ".join(_wrap(operand, var) for operand in expr.operands)
    if isinstance(expr, Temporal):
        if expr.op is TemporalOp.SINCE:
            left, right = expr.operands
            return f"({_wrap(left, var)} S {_wrap(right, var)})"
        return f"{_LTL_SYMBOL[expr.op]}({render_condition(expr.operands[0], var)})"
    raise TypeError(f"Unknown expression node {expr!r}")


def _wrap(expr: Expr, var: str) -> str:
    text = render_condition(expr, var)
    return f"({text})" if isinstance(expr, (And, Or)) else text


def render_fol(rule: Rule) -> str:
    conclusion = "Allow(r)" if rule.effect is Effect.ALLOW else "¬Allow(r)"
    return f"∀r ({render_condition(rule.condition)} → {conclusion})"


def render_ltlf(rule: Rule) -> str | None:
    if not rule.is_temporal:
        return None
    conclusion = "Allow" if rule.effect is Effect.ALLOW else "¬Allow"
    return (
        f"{render_condition(rule.condition, 'e')} → {conclusion}  "
        f"[past-time LTLf, evaluated at the current event of a session trace "
        f"of at most {rule.window} earlier events]"
    )


@dataclass(frozen=True)
class CompiledRule:
    rule: Rule
    canonical_dsl: str
    fol: str
    ltlf: str | None
    attributes: tuple[str, ...]


def compile_ruleset(rules: RuleSet) -> tuple[dict[str, AttributeSpec], list[CompiledRule]]:
    """Type-check a rule set and render each rule; raises on any type error."""
    schema = infer_schema(rules)
    compiled = [
        CompiledRule(
            rule=rule,
            canonical_dsl=pretty_rule(rule),
            fol=render_fol(rule),
            ltlf=render_ltlf(rule),
            attributes=tuple(sorted(attributes_of(rule.condition))),
        )
        for rule in rules.rules
    ]
    return schema, compiled

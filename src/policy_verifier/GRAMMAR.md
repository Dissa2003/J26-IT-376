# Supported policy grammar

The parser intentionally supports a small deterministic grammar. It does not
infer policy meaning from arbitrary natural language.

```text
<role> can <action> <resource>.
only <role> can <action> <resource>.
<role> cannot <action> <resource>.
```

Whitespace and capitalization are normalized. Roles and resources may contain
letters, digits, spaces, and hyphens; actions are single words.

## Semantics

- `<role> can ...` produces
  `∀x (Role(x) → CanAction(x, Resource))`.
- `only <role> can ...` produces
  `∀x (CanAction(x, Resource) → Role(x))`.
- `<role> cannot ...` produces
  `∀x (Role(x) → ¬CanAction(x, Resource))`.

The first two forms are deliberately not equivalent. Text outside these forms
returns an unsupported-policy error and is never converted by guessing.

## Consistency modelling assumptions

The consistency verifier additionally supports two explicit modelling
assumptions, enabled by default and independently toggleable:

- **Role witnesses:** every role named by a policy has at least one individual
  member.
- **Mutually exclusive roles:** no individual belongs to two distinct named
  roles.

These assumptions are not part of the three policy formulas. They are
verification-world assumptions used when evaluating a finite policy set. With
both enabled, a guest grant conflicts with `only administrators can ...`
because the guest witness is permitted to act but cannot also be an
administrator. With either assumption disabled, that conflict may have a
countermodel.

Independent request checking keeps the role-witness axiom enabled by default,
so each role named by a policy or request has a witness. It deliberately
disables the role-exclusivity axiom: a caller's complete role assignment is
encoded directly for the requested subject, and roles may overlap unless a
policy formula itself prohibits the combination.

# Attribute rule DSL

The three sentence forms above stay unchanged. Runtime rules that the inline
verifier (C4) can use for overrides are written in a second, attribute-based
DSL defined as a Lark LALR grammar in `lark_parser.py`. It is deterministic:
text parses into exactly one rule set or is rejected with a line and column.

```text
# comment
rule <id> [<flag>, ...]:
    allow if <condition>;
rule <id>:
    deny if <condition>;
```

Flags: `override_eligible`, `approved_widening`, `window=N` (1 to 256).

Conditions combine `and`, `or`, `not` and parentheses over:

- comparisons `attr == value` with `!=`, `<`, `<=`, `>`, `>=`, or the words
  `is`, `is not`, `at most`, `at least`, `above`, `below`;
- membership `attr in ["GET", "POST"]`;
- a Boolean attribute on its own, such as `auth_valid`;
- past-time temporal operators over the session: `once(c)`, `historically(c)`,
  `previously(c)` and `since(c1, c2)`. A rule that uses them must declare
  `[window=N]`.

Values are JSON strings, numbers, `true` or `false`. Reserved words cannot be
attribute names.

## Attributes and types

Attribute names are the UnifiedContext v2 fields: `method` (one of GET, POST,
PUT, PATCH, DELETE), `route_template`, `principal_role`, `account_tier`,
`auth_valid`, `principal_rate_rps`, `endpoint_rate_rps`, `injection_signals`, `suspicious_chars`, `body_bytes`,
`node_count`, `max_depth` and `array_count`. The aliases `role`, `tier`,
`path`/`route`, `principal_rate`, `endpoint_rate` and
`payload_size`/`body_size` are mapped to these names when parsed. Any other
attribute compared with a number is a numeric body field (`numeric_fields`).
Any other string or Boolean attribute gives an `undeclared_attribute` warning,
because C1 does not supply it.

Strings and Booleans allow only `==` and `!=`. `ai_score`, `threat_score`,
`y_status` and `dense_features` are rejected: an override must not depend on
the AI score it corrects.

## Semantics

- `allow if c` means `∀r (c(r) → Allow(r))`; `deny if c` means
  `∀r (c(r) → ¬Allow(r))`.
- A rule without temporal operators is a quantifier-free formula over one
  request.
- A temporal rule is past-time LTLf. It is evaluated at the current request
  over at most `window` earlier events of the same session. History slots are
  unrolled with presence flags, so one encoding covers every history length
  up to the window.
- At runtime, Allow is entailed only if `Φ ∧ F ∧ ¬Allow` is UNSAT and
  `Φ ∧ F ∧ Allow` is SAT. If both are UNSAT, the facts are inconsistent and
  nothing is overridden. A missing fact stays a free variable, so it can never
  help prove Allow.

`parse_rules(pretty(rules)) == rules` holds for every parsed rule set.

## Static checks (`static_checks.py`, run in CI)

| Check | Severity |
|---|---|
| Dead rule: the condition is unsatisfiable over the attribute domain | blocking |
| Contradiction: an allow condition and a deny condition overlap (a witness request is reported) | blocking |
| Shadowed: a rule lies wholly inside a rule with the opposite effect | blocking |
| Redundant: a rule lies wholly inside a rule with the same effect | warning |
| Privilege widening against a baseline: a request becomes allowed that was not allowed before | blocking, or info with `approved_widening` |
| `override_eligible` lint: the rule must be an allow rule, require `auth_valid`, fix one `route_template` and one `method`, and bound `principal_rate_rps`, `body_bytes` and `injection_signals` from above | blocking |
| Solver `unknown` on any check | blocking |

Overlap counts as a contradiction rather than "deny wins" for safety. For a
request in the overlap, the premises are inconsistent, and inconsistent
premises entail every conclusion, including Allow.

## Tools

- `python -m src.policy_verifier.ci_check [paths] [--baseline-ref origin/main]`
  is the CI gate. It exits with 0 on pass, 1 on blocking findings and 2 on
  parse or type errors.
- `python -m src.policy_verifier.run_dsl_evaluation` runs experiment E7. It
  measures the round-trip rate, seeded-conflict precision and recall, and
  compile, check and decision time against rule count.
- API endpoints:
  - `POST /api/v1/rules/compile`
  - `POST /api/v1/rules/verify` (alias `POST /verify/policy`)
  - `POST /api/v1/rules/publish`
  - `GET /api/v1/rule-cache/active` (includes SMT-LIB 2 for C4)
  - `GET /api/v1/rule-cache/versions`
  - `POST /api/v1/rule-cache/rollback/{version}`
  - `POST /api/v1/rules/check-request`

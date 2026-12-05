"""Experiment E7 (research doc, Section 9.4): policy compiler evaluation, hypothesis H5.

``python -m src.policy_verifier.run_dsl_evaluation [--sizes 10 100 1000 5000] [--out e7.json]``

1. Round trip: DSL -> AST -> canonical DSL -> AST must be identical, on the
   policy repository and on a seeded random corpus.
2. Seeded conflicts: allow/deny pairs whose overlap is decided by a separate
   interval-arithmetic oracle (not by Z3); reports precision and recall of the
   contradiction/shadowing check and of dead-rule detection.
3. Scaling: parse, static check, checker build and runtime decision latency
   against rule-set size.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import time
from pathlib import Path
from typing import Any

import z3

from .ci_check import DEFAULT_POLICY_DIR, policy_files
from .lark_parser import parse_rules, pretty
from .rule_ast import (
    And,
    BoolAttr,
    CmpOp,
    Comparison,
    Effect,
    Membership,
    Not,
    Or,
    Rule,
    RuleSet,
    Temporal,
    TemporalOp,
)
from .rule_store import VersionedRuleCache
from .static_checks import StaticPolicyChecker

_STRING_ATTRS = ("principal_role", "account_tier", "route_template")
_NUMBER_ATTRS = ("principal_rate_rps", "body_bytes", "subtotal_amount")


def _random_atom(rng: random.Random, depth: int, temporal: bool):
    kind = rng.random()
    if temporal and depth < 2 and kind < 0.15:
        op = rng.choice(list(TemporalOp))
        arity = 2 if op is TemporalOp.SINCE else 1
        return Temporal(op, tuple(_random_expr(rng, depth + 1, temporal) for _ in range(arity)))
    if kind < 0.45:
        return Comparison(rng.choice(_STRING_ATTRS), rng.choice([CmpOp.EQ, CmpOp.NE]), f"v{rng.randint(0, 9)}")
    if kind < 0.8:
        value = rng.choice([rng.randint(0, 10_000), round(rng.uniform(0, 5000), 2)])
        return Comparison(rng.choice(_NUMBER_ATTRS), rng.choice(list(CmpOp)), value)
    if kind < 0.9:
        return Membership("method", tuple(rng.sample(["GET", "POST", "PUT", "PATCH", "DELETE"], 2)))
    return BoolAttr("auth_valid")


def _random_expr(rng: random.Random, depth: int = 0, temporal: bool = False):
    roll = rng.random()
    if depth >= 3 or roll < 0.4:
        return _random_atom(rng, depth, temporal)
    if roll < 0.55:
        return Not(_random_expr(rng, depth + 1, temporal))
    node = And if roll < 0.8 else Or
    return node(tuple(_random_expr(rng, depth + 1, temporal) for _ in range(rng.randint(2, 4))))


def random_corpus(count: int, seed: int) -> list[RuleSet]:
    rng = random.Random(seed)
    corpus = []
    for index in range(count):
        temporal = rng.random() < 0.3
        rule = Rule(
            rule_id=f"r{index}",
            effect=rng.choice(list(Effect)),
            condition=_random_expr(rng, temporal=temporal),
            window=rng.randint(1, 20) if temporal else None,
        )
        corpus.append(RuleSet(rules=(rule,)))
    return corpus


def round_trip(seed: int, count: int) -> dict[str, Any]:
    repository = [parse_rules(f.read_text(encoding="utf-8")) for f in policy_files([DEFAULT_POLICY_DIR])]
    # Generated rules are already ASTs, so they are printed first: AST -> DSL -> AST.
    generated = random_corpus(count, seed)
    failures = []
    for ruleset in repository + generated:
        if parse_rules(pretty(ruleset)) != ruleset:
            failures.append(pretty(ruleset))
    total = len(repository) + len(generated)
    return {
        "repository_files": len(repository),
        "generated_rules": len(generated),
        "passed": total - len(failures),
        "total": total,
        "rate": (total - len(failures)) / total if total else 1.0,
        "failures": failures[:5],
    }


def _interval_rule(rule_id: str, effect: Effect, role: str, route: str, low: int, high: int) -> str:
    return (
        f'rule {rule_id}: {effect.value} if principal_role == "{role}" and route_template == "{route}" '
        f"and principal_rate_rps >= {low} and principal_rate_rps <= {high};"
    )


def seeded_conflicts(cases: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    checker = StaticPolicyChecker()
    tp = fp = fn = tn = 0
    dead_tp = dead_fp = dead_fn = 0
    for index in range(cases):
        rules = []
        spec = []
        for effect in (Effect.ALLOW, Effect.DENY):
            role = rng.choice(["teller", "auditor"])
            route = rng.choice(["/a", "/b"])
            low = rng.randint(0, 40)
            high = low + rng.randint(-5, 40)  # a negative width seeds a dead rule
            spec.append((role, route, low, high))
            rules.append(_interval_rule(f"{effect.value}_{index}", effect, role, route, low, high))
        (r1, p1, l1, h1), (r2, p2, l2, h2) = spec
        dead = {i for i, (_, _, low, high) in enumerate(spec) if low > high}
        # Oracle: independent of Z3.
        expected = not dead and r1 == r2 and p1 == p2 and max(l1, l2) <= min(h1, h2)
        report = checker.check(parse_rules("\n".join(rules)))
        found = any(f.category in ("contradiction", "shadowed") for f in report.findings)
        found_dead = {f.rule_ids[0] for f in report.findings if f.category == "dead_rule"}
        expected_dead = {f"{('allow', 'deny')[i]}_{index}" for i in dead}
        dead_tp += len(found_dead & expected_dead)
        dead_fp += len(found_dead - expected_dead)
        dead_fn += len(expected_dead - found_dead)
        tp += found and expected
        fp += found and not expected
        fn += expected and not found
        tn += not found and not expected

    def ratio(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    return {
        "cases": cases,
        "conflict": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn)},
        "dead_rule": {"tp": dead_tp, "fp": dead_fp, "fn": dead_fn,
                      "precision": ratio(dead_tp, dead_tp + dead_fp),
                      "recall": ratio(dead_tp, dead_tp + dead_fn)},
    }


def scaling_ruleset(size: int, seed: int) -> str:
    """A conflict-free repository of ``size`` rules over many routes, as in a real API."""
    rng = random.Random(seed)
    lines = []
    routes = max(1, size // 4)
    for index in range(size):
        route = f"/api/v1/r{index % routes}"
        slot = index // routes
        if slot % 2 == 0:
            limit = rng.randint(5, 50)
            lines.append(
                f'rule allow_{index} [override_eligible]: allow if principal_role == "role{slot}" '
                f'and method == "POST" and route_template == "{route}" and auth_valid '
                f"and principal_rate_rps <= {limit} and body_bytes <= {rng.randint(1, 64) * 1024} "
                "and injection_signals == 0;"
            )
        else:
            lines.append(
                f'rule deny_{index}: deny if principal_role == "role{slot}" '
                f'and route_template == "{route}" and not auth_valid;'
            )
    return "\n".join(lines)


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def scaling(sizes: list[int], runs: int, decisions: int, seed: int) -> list[dict[str, Any]]:
    results = []
    for size in sizes:
        text = scaling_ruleset(size, seed)
        parse_ms, check_ms, build_ms, latencies, outcomes = [], [], [], [], {}
        for run in range(runs):
            started = time.perf_counter()
            rules = parse_rules(text)
            parse_ms.append((time.perf_counter() - started) * 1000)
            started = time.perf_counter()
            report = StaticPolicyChecker(timeout_ms=10_000).check(rules)
            check_ms.append((time.perf_counter() - started) * 1000)
            cache = VersionedRuleCache()
            started = time.perf_counter()
            cache.publish(rules, report)
            build_ms.append((time.perf_counter() - started) * 1000)
            rng = random.Random(seed + run)
            routes = max(1, size // 4)
            for _ in range(decisions):
                route_index = rng.randrange(routes)
                facts = {
                    "principal_role": f"role{rng.randrange(0, max(1, size // routes), 2)}",
                    "method": "POST",
                    "route_template": f"/api/v1/r{route_index}",
                    "auth_valid": rng.random() < 0.9,
                    "principal_rate_rps": rng.randint(0, 80),
                    "body_bytes": rng.randint(0, 70_000),
                    "injection_signals": 0,
                }
                decision = cache.decide(facts)
                latencies.append(decision.solver_time_ms)
                outcomes[decision.decision] = outcomes.get(decision.decision, 0) + 1
        results.append({
            "rules": size,
            "static_check_passed": report.passed,
            "pairs_checked": report.pairs_checked,
            "parse_ms_median": statistics.median(parse_ms),
            "static_check_ms_median": statistics.median(check_ms),
            "checker_build_ms_median": statistics.median(build_ms),
            "decision_ms_p50": _percentile(latencies, 0.50),
            "decision_ms_p95": _percentile(latencies, 0.95),
            "decision_ms_p99": _percentile(latencies, 0.99),
            "decision_outcomes": outcomes,
        })
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E7 policy compiler evaluation")
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 100, 500, 1000])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--decisions", type=int, default=200)
    parser.add_argument("--round-trip-rules", type=int, default=500)
    parser.add_argument("--conflict-cases", type=int, default=200)
    parser.add_argument("--seed", type=int, default=376)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    result = {
        "experiment": "E7",
        "environment": {
            "python": platform.python_version(),
            "z3": z3.get_version_string(),
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "seed": args.seed,
        "round_trip": round_trip(args.seed, args.round_trip_rules),
        "seeded_conflicts": seeded_conflicts(args.conflict_cases, args.seed),
        "scaling": scaling(args.sizes, args.runs, args.decisions, args.seed),
    }
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

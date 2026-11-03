"""CI gate for the policy repository: ``python -m src.policy_verifier.ci_check [paths]``.

Parses every ``*.policy`` file, checks the canonical round trip, runs the
static checks and, given a baseline (directory or git ref), privilege
widening. Exit status: 0 passed, 1 blocking findings, 2 parse/type errors.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .lark_parser import PolicyDSLError, parse_rules, pretty
from .rule_ast import RuleSet
from .static_checks import DEFAULT_TIMEOUT_MS, StaticPolicyChecker

DEFAULT_POLICY_DIR = Path(__file__).parent / "policies"
SUFFIX = ".policy"


def policy_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        files.extend(sorted(path.rglob(f"*{SUFFIX}")) if path.is_dir() else [path])
    return files


def load_ruleset(sources: list[tuple[str, str]]) -> RuleSet:
    """Parse several files as one repository; rule ids must be unique across files."""
    rules = []
    owners: dict[str, str] = {}
    for name, text in sources:
        try:
            parsed = parse_rules(text)
        except PolicyDSLError as exc:
            raise PolicyDSLError(f"{name}: {exc}") from exc
        if parse_rules(pretty(parsed)) != parsed:
            raise PolicyDSLError(f"{name}: canonical round trip changed the rules")
        for rule in parsed.rules:
            if rule.rule_id in owners:
                raise PolicyDSLError(
                    f"{name}: rule id {rule.rule_id!r} already defined in {owners[rule.rule_id]}"
                )
            owners[rule.rule_id] = name
            rules.append(rule)
    return RuleSet(rules=tuple(rules))


def git_baseline(ref: str, paths: list[Path]) -> list[tuple[str, str]] | None:
    """Policy files at ``ref``; ``None`` when the ref has none (first deployment)."""
    root = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
        ).stdout.strip()
    )
    sources: list[tuple[str, str]] = []
    for path in paths:
        relative = path.resolve().relative_to(root).as_posix()
        listed = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", ref, "--", relative],
            capture_output=True, text=True, cwd=root,
        )
        if listed.returncode != 0:
            raise RuntimeError(f"cannot list {relative} at {ref}: {listed.stderr.strip()}")
        for name in listed.stdout.split():
            if name.endswith(SUFFIX):
                shown = subprocess.run(
                    ["git", "show", f"{ref}:{name}"], capture_output=True, text=True,
                    cwd=root, check=True, encoding="utf-8",
                )
                sources.append((f"{ref}:{name}", shown.stdout))
    return sources or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", type=Path, default=[DEFAULT_POLICY_DIR])
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--baseline-dir", type=Path, help="previous policy repository")
    baseline.add_argument("--baseline-ref", help="git ref holding the previous policies, e.g. origin/main")
    parser.add_argument("--timeout-ms", type=int, default=DEFAULT_TIMEOUT_MS)
    parser.add_argument("--json", type=Path, help="write the full report to this file")
    args = parser.parse_args(argv)

    files = policy_files(args.paths)
    if not files:
        print("No *.policy files found", file=sys.stderr)
        return 2
    try:
        rules = load_ruleset([(str(f), f.read_text(encoding="utf-8")) for f in files])
        base_sources = None
        if args.baseline_dir:
            base_files = policy_files([args.baseline_dir])
            base_sources = [(str(f), f.read_text(encoding="utf-8")) for f in base_files] or None
        elif args.baseline_ref:
            base_sources = git_baseline(args.baseline_ref, args.paths)
        base_rules = load_ruleset(base_sources) if base_sources else None
        report = StaticPolicyChecker(args.timeout_ms).check(rules, base_rules)
    except PolicyDSLError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2

    print(f"{len(files)} file(s), {report.rule_count} rule(s), "
          f"{report.pairs_checked} pair(s) checked in {report.execution_time_ms:.1f} ms")
    if base_rules is None:
        print("No baseline: privilege-widening check skipped")
    for finding in report.findings:
        print(f"{finding.severity.upper():8} {finding.category:22} {', '.join(finding.rule_ids)}: {finding.message}")
    if args.json:
        args.json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print("PASSED" if report.passed else f"FAILED: {len(report.blocking())} blocking finding(s)")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())

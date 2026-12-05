import pytest
import z3
from fastapi.testclient import TestClient

from api import routes
from api.routes import app
from src.policy_verifier import ci_check
from src.policy_verifier.rule_store import VersionedRuleCache
from src.policy_verifier.verifier import DEFAULT_SOLVER_TIMEOUT_MS, PolicyVerificationEngine

client = TestClient(app)

RULES = """
rule checkout_vip [override_eligible]:
    allow if role == "enterprise_customer" and method == "POST" and path == "/checkout"
        and auth_valid and principal_rate <= 20 and body_bytes <= 65536 and injection_signals == 0;
"""
CONFLICT = RULES + 'rule deny_flood: deny if path == "/checkout" and principal_rate_rps > 10;'
FACTS = {
    "principal_role": "enterprise_customer",
    "method": "POST",
    "route_template": "/checkout",
    "auth_valid": True,
    "principal_rate_rps": 4,
    "injection_signals": 0,
    "structure": {"body_bytes": 300},
}


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(routes, "versioned_rule_cache", VersionedRuleCache())


def test_compile_returns_fol_canonical_text_and_types():
    response = client.post("/api/v1/rules/compile", json={"dsl": RULES})
    assert response.status_code == 200
    body = response.json()
    assert body["round_trip_ok"] is True
    rule = body["rules"][0]
    assert rule["fol"].endswith("→ Allow(r))")
    assert rule["canonical_dsl"].startswith("rule checkout_vip [override_eligible]:")
    assert body["attribute_schema"]["principal_rate_rps"] == {"type": "int", "source": "unified_context"}


def test_dsl_errors_are_422_with_location():
    response = client.post("/api/v1/rules/compile", json={"dsl": "rule a: allow if and"})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "policy_dsl_error"
    assert detail["line"] == 1
    response = client.post("/api/v1/rules/verify", json={"dsl": "rule a: allow if ai_score < 1;"})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "policy_type_error"


@pytest.mark.parametrize("path", ["/api/v1/rules/verify", "/verify/policy"])
def test_verify_reports_blocking_findings(path):
    response = client.post(path, json={"dsl": CONFLICT})
    assert response.status_code == 200
    report = response.json()
    assert report["passed"] is False
    assert report["findings"][0]["category"] == "contradiction"


def test_publish_check_request_and_versions():
    assert client.get("/api/v1/rule-cache/active").status_code == 404
    assert client.post("/api/v1/rules/check-request", json={"facts": FACTS}).json()["decision"] == "NO_ACTIVE_RULES"

    published = client.post("/api/v1/rules/publish", json={"dsl": RULES, "note": "first"})
    assert published.status_code == 200
    assert published.json()["published"]["version"] == 1

    decision = client.post("/api/v1/rules/check-request", json={"facts": FACTS}).json()
    assert decision["decision"] == "ALLOW_ENTAILED"
    assert decision["supporting_rule_ids"] == ["checkout_vip"]
    flood = {**FACTS, "principal_rate_rps": 900}
    assert client.post("/api/v1/rules/check-request", json={"facts": flood}).json()["override_permitted"] is False

    active = client.get("/api/v1/rule-cache/active").json()
    assert active["version"] == 1 and "declare-fun" in active["smt2"]
    assert "smt2" not in client.get("/api/v1/rule-cache/active?include_smt2=false").json()


def test_publish_rejects_conflicts_and_unapproved_widening():
    rejected = client.post("/api/v1/rules/publish", json={"dsl": CONFLICT})
    assert rejected.status_code == 409
    assert client.post("/api/v1/rules/publish", json={"dsl": RULES}).status_code == 200

    wider = RULES.replace("principal_rate <= 20", "principal_rate <= 40")
    response = client.post("/api/v1/rules/publish", json={"dsl": wider})
    assert response.status_code == 409
    categories = [f["category"] for f in response.json()["detail"]["report"]["findings"]]
    assert categories == ["privilege_widening"]

    approved = wider.replace("[override_eligible]", "[override_eligible, approved_widening]")
    assert client.post("/api/v1/rules/publish", json={"dsl": approved}).json()["published"]["version"] == 2

    rolled = client.post("/api/v1/rule-cache/rollback/1")
    assert rolled.json()["version"] == 3
    assert [v["version"] for v in client.get("/api/v1/rule-cache/versions").json()] == [3, 2, 1]
    assert client.post("/api/v1/rule-cache/rollback/99").status_code == 404


def test_verify_can_use_active_rules_as_baseline():
    client.post("/api/v1/rules/publish", json={"dsl": RULES})
    wider = RULES.replace("principal_rate <= 20", "principal_rate <= 40")
    report = client.post("/api/v1/rules/verify", json={"dsl": wider, "use_active_baseline": True}).json()
    assert report["baseline_rule_count"] == 1
    assert report["passed"] is False


def test_ci_check_exit_codes(tmp_path, capsys):
    assert ci_check.main([str(ci_check.DEFAULT_POLICY_DIR)]) == 0

    conflict = tmp_path / "conflict"
    conflict.mkdir()
    (conflict / "rules.policy").write_text(CONFLICT, encoding="utf-8")
    assert ci_check.main([str(conflict)]) == 1

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "rules.policy").write_text("rule a: allow if", encoding="utf-8")
    assert ci_check.main([str(broken)]) == 2

    duplicate = tmp_path / "duplicate"
    duplicate.mkdir()
    (duplicate / "a.policy").write_text(RULES, encoding="utf-8")
    (duplicate / "b.policy").write_text(RULES, encoding="utf-8")
    assert ci_check.main([str(duplicate)]) == 2
    assert "already defined" in capsys.readouterr().err


def test_ci_check_widening_against_baseline_dir(tmp_path):
    baseline = tmp_path / "base"
    current = tmp_path / "current"
    baseline.mkdir()
    current.mkdir()
    (baseline / "r.policy").write_text(RULES, encoding="utf-8")
    (current / "r.policy").write_text(RULES.replace("<= 20", "<= 40"), encoding="utf-8")
    report_path = tmp_path / "report.json"
    assert ci_check.main([str(current), "--baseline-dir", str(baseline), "--json", str(report_path)]) == 1
    assert "privilege_widening" in report_path.read_text(encoding="utf-8")


def test_policy_engine_solvers_have_a_timeout(monkeypatch):
    calls = []
    original = z3.Solver.set

    def recording_set(self, *args, **kwargs):
        calls.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(z3.Solver, "set", recording_set)
    PolicyVerificationEngine()._solver_factory()
    assert ("timeout", DEFAULT_SOLVER_TIMEOUT_MS) in calls

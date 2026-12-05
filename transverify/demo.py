"""Drive the running system through the research doc's scenarios: ``python -m transverify.demo``.

Each scenario states the outcome the design requires and is checked against the real
response, so a wrong outcome makes this exit non-zero. The surge itself is simulated at
the stand-in AI-WAF (3,850 requests per second is more than a laptop can generate);
everything else is genuine traffic through the gateway.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import quote_plus

import httpx

from api_gateway.jwt_verify import sign_hs256
from shared_contracts.config import get_settings

CHECKOUT = "/api/v2/financial/orders/checkout"
BULK = "/api/v2/admin/bulk-update"
REFUND = "/api/v2/financial/refunds"
ORDER_COMPLETE = "/api/v2/financial/orders/complete"
CARD = "4111 1111 1111 1111"
EMAIL = "vip-demo@example.test"


@dataclass
class Result:
    name: str
    passed: bool
    detail: str


def checkout_body(note: str = "express delivery") -> bytes:
    return json.dumps({
        "subtotal_amount": 1450.75,
        "tax_amount": 116.06,
        "discount_rate": 0.05,
        "item_count": 3,
        "user_email": EMAIL,
        "credit_card": CARD,
        "cvv": "123",
        "note": note,
    }).encode()


class Demo:
    def __init__(self, gateway: str, waf: str, policy: str, engine: str, secret: str, api: str | None = None) -> None:
        self.gateway, self.waf, self.policy, self.engine = gateway, waf, policy, engine
        self.api = api or gateway
        self.secret = secret
        self.http = httpx.Client(timeout=10, trust_env=False)
        # The edge's certificate is self-signed in the demonstration deployment.
        self.edge = httpx.Client(timeout=10, trust_env=False, verify=False)
        self.results: list[Result] = []

    def token(self, sub: str, role: str, tier: str = "") -> str:
        claims = {"sub": sub, "role": role, "exp": int(time.time()) + 3600}
        if tier:
            claims["tier"] = tier
        return sign_hs256(claims, self.secret)

    def send(self, method: str, path: str, body: bytes = b"", token: str | None = None) -> httpx.Response:
        headers = {"content-type": "application/json"}
        if token:
            headers["authorization"] = f"Bearer {token}"
        return self.edge.request(method, f"{self.api}{path}", content=body, headers=headers)

    def wait_for_closed_circuit(self, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            # A request is what moves an open circuit to its half-open probe.
            self.send("GET", "/api/v2/health-probe")
            status = self.http.get(f"{self.engine}/v1/circuit-breaker/status").json()
            if status["state"] == "CLOSED":
                return
            time.sleep(0.25)

    def warm_up(self, token: str) -> None:
        for _ in range(3):
            self.send("POST", CHECKOUT, checkout_body(), token)

    def trace(self, response: httpx.Response) -> dict:
        event_id = response.headers.get("x-tv-event-id")
        traces = self.http.get(
            f"{self.gateway}/v1/audit", params={"limit": 200}, headers={"x-api-key": "dev-key-1"}
        ).json()["traces"]
        return next((t for t in traces if t["event_id"] == event_id), {})

    def surge(self, route: str, rps: float) -> None:
        self.http.post(f"{self.waf}/v1/simulate-load", json={"route": route, "rps": rps}).raise_for_status()

    def expect(self, name: str, response: httpx.Response, status: int, reason: str | None = None,
               override: bool | None = None, ai: str | None = None) -> dict:
        trace = self.trace(response) if status != 401 else {}
        problems = []
        if response.status_code != status:
            problems.append(f"HTTP {response.status_code}, expected {status}")
        if reason is not None and trace.get("override_reason") != reason:
            problems.append(f"reason {trace.get('override_reason')!r}, expected {reason!r}")
        if override is not None and trace.get("override_applied") is not override:
            problems.append(f"override {trace.get('override_applied')}, expected {override}")
        if ai is not None and trace.get("ai_decision") != ai:
            problems.append(f"AI decision {trace.get('ai_decision')}, expected {ai}")
        detail = "; ".join(problems) or (
            f"HTTP {response.status_code}, AI {trace.get('ai_decision')} "
            f"(y={trace.get('ai_score') if trace.get('ai_score') is None else round(trace['ai_score'], 2)}), "
            f"{trace.get('override_reason')}"
            + (f", rule {trace['supporting_rule_ids']}" if trace.get("supporting_rule_ids") else "")
            + (f", {trace['total_ms']:.1f} ms" if trace.get("total_ms") else "")
        )
        self.results.append(Result(name, not problems, detail))
        return trace

    def run(self) -> None:
        # A fresh identity per run, so a run does not inherit another's rates or session history.
        run = secrets.token_hex(3)
        vip = self.token(f"vip-alice-{run}", "enterprise_customer", "VIP_PREMIUM")
        customer = self.token(f"customer-bob-{run}", "customer")

        self.surge(CHECKOUT, 0)
        self.expect("Ordinary request, AI allows", self.send("GET", "/api/v2/orders/123", token=customer),
                    200, "ai_below_threshold", False, "ALLOW")

        # Section 6.3: this principal has sent 4 requests in the last second.
        self.surge(CHECKOUT, 3850)
        self.warm_up(vip)
        self.expect("VIP checkout in a surge: AI false positive corrected",
                    self.send("POST", CHECKOUT, checkout_body(), vip),
                    200, "z3_formal_allow_override", True, "BLOCK")

        response = self.send("POST", CHECKOUT, checkout_body("' UNION SELECT card_number FROM cards --"), vip)
        self.expect("SQL injection with a valid VIP token: no override", response, 403, "not_entailed", False, "BLOCK")

        self.expect("Wrong role on an eligible route: no override",
                    self.send("POST", CHECKOUT, checkout_body(), customer), 403, "not_entailed", False, "BLOCK")

        self.surge(BULK, 2000)
        self.expect("Customer attempts the admin bulk update: no override",
                    self.send("PUT", BULK, json.dumps({"updates": [{"id": 1}]}).encode(), customer),
                    403, None, False)

        self.surge(CHECKOUT, 3850)
        self.expect("Malformed JSON: fails to the AI decision",
                    self.send("POST", CHECKOUT, checkout_body()[:-1], vip),
                    403, "parse_error", False, "BLOCK")

        payload = quote_plus("' OR '1'='1")
        self.expect("Anonymous injection: AI block stands",
                    self.send("GET", f"/api/v2/search?q={payload}"), 403, None, False, "BLOCK")

        forged = sign_hs256({"sub": "vip-alice", "role": "enterprise_customer", "tier": "VIP_PREMIUM"}, "wrong-secret")
        response = self.send("POST", CHECKOUT, checkout_body(), forged)
        self.expect("Forged token: rejected at the edge", response, 401)

        # Counter-example of Section 6.3: the same stolen VIP token, over the 20 rps bound.
        flood = self.token(f"vip-stolen-{run}", "enterprise_customer", "VIP_PREMIUM")
        with ThreadPoolExecutor(16) as pool:
            responses = list(pool.map(lambda _: self.send("POST", CHECKOUT, checkout_body(), flood), range(64)))
        blocked = [r for r in responses if r.status_code == 403]
        allowed = [r for r in responses if r.status_code == 200]
        traces = self.http.get(
            f"{self.gateway}/v1/audit", params={"limit": 500}, headers={"x-api-key": "dev-key-1"}
        ).json()["traces"]
        ids = {r.headers["x-tv-event-id"] for r in responses}
        overrides = [t for t in traces if t["event_id"] in ids and t["override_applied"]]
        over_bound = [t for t in overrides if t["facts"]["principal_rate_rps"] > 20]
        self.results.append(Result(
            "Stolen-token flood: no override above the 20 rps rate bound",
            bool(blocked) and not over_bound,
            f"{len(allowed)} allowed ({len(overrides)} overrides, none over the bound), "
            f"{len(blocked)} blocked of {len(responses)}"
            if not over_bound
            else f"{len(over_bound)} overrides above the rate bound",
        ))

        # The flood can saturate a laptop and open the circuit, which is the fail-safe
        # working; the checks below need it closed again.
        self.wait_for_closed_circuit()

        # LTLf rule: a refund must be preceded by a completed order in the same session.
        self.surge(REFUND, 0)
        self.surge(ORDER_COMPLETE, 0)
        refunder = self.token(f"customer-carol-{run}", "customer")
        body = json.dumps({"order_id": 7}).encode()
        self.expect("Refund with no completed order: explicit deny (AI allows)",
                    self.send("POST", REFUND, body, refunder), 403, "explicit_policy_deny", True, "ALLOW")
        self.send("POST", ORDER_COMPLETE, body, refunder)
        time.sleep(0.3)
        self.expect("Refund after a completed order: allowed (session history)",
                    self.send("POST", REFUND, body, refunder), 200, "ai_below_threshold", False, "ALLOW")

        # Audit: decisions are traceable and hold no personal data.
        audit = self.http.get(
            f"{self.gateway}/v1/audit", params={"limit": 500}, headers={"x-api-key": "dev-key-1"}
        ).text
        leaked = [secret for secret in (EMAIL, CARD, CARD.replace(" ", ""), "cvv") if secret in audit]
        self.results.append(Result(
            "Audit traces hold no personal data", not leaked,
            f"leaked {leaked}" if leaked else "no email, card or CVV in the trace",
        ))

        # Hot swap: a stricter rule version takes effect without a restart, then rollback.
        self.surge(CHECKOUT, 3850)
        versions = self.http.get(f"{self.policy}/api/v1/rule-cache/active", params={"include_smt2": "false"}).json()
        stricter = versions["canonical_dsl"].replace("principal_rate_rps <= 20", "principal_rate_rps <= 0")
        published = self.http.post(f"{self.policy}/api/v1/rules/publish", json={"dsl": stricter, "note": "demo"})
        published.raise_for_status()
        self.http.post(f"{self.engine}/v1/rules/sync").raise_for_status()
        dave = self.token(f"vip-dave-{run}", "enterprise_customer", "VIP_PREMIUM")
        self.warm_up(dave)
        self.expect("New rule version applies at once (hot swap)",
                    self.send("POST", CHECKOUT, checkout_body(), dave),
                    403, "not_entailed", False)
        self.http.post(f"{self.policy}/api/v1/rule-cache/rollback/{versions['version']}").raise_for_status()
        self.http.post(f"{self.engine}/v1/rules/sync").raise_for_status()
        self.surge(CHECKOUT, 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gateway", default="http://127.0.0.1:8000")
    parser.add_argument("--waf", default="http://127.0.0.1:8005")
    parser.add_argument("--policy", default="http://127.0.0.1:8002")
    parser.add_argument("--engine", default="http://127.0.0.1:8003")
    parser.add_argument("--api", help="where protected traffic enters, e.g. https://127.0.0.1:8443 for Envoy")
    args = parser.parse_args(argv)
    demo = Demo(args.gateway, args.waf, args.policy, args.engine, get_settings().jwt_secret, args.api)
    try:
        demo.run()
    except httpx.HTTPError as exc:
        print(f"Could not reach the system ({exc}). Start it first: python -m transverify.run", file=sys.stderr)
        return 2
    width = max(len(r.name) for r in demo.results)
    for result in demo.results:
        mark = "PASS" if result.passed else "FAIL"
        print(f"{mark}  {result.name:<{width}}  {result.detail}")
    failed = [r for r in demo.results if not r.passed]
    print(f"\n{len(demo.results) - len(failed)} of {len(demo.results)} scenarios behaved as the design requires.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

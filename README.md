# TransVerify (LogiShield Middleware)

A neuro-symbolic runtime verification middleware that corrects false-positive blocks of black-box AI-driven API gateways. It re-examines the requests an AI-WAF intends to block, and overrides a block only when Z3 proves that a verified policy permits the request. On any timeout, missing input or internal error, the AI decision stands.

Project J26-IT-376, SLIIT. The design is in the research documentation v2.0; measured results are in [docs/results/EVALUATION.md](docs/results/EVALUATION.md).

## How a request flows

```text
              TLS + JWT                        typed record          typed facts            proof
 Client ---> Envoy / gateway ---> C1 Ingestion -----------> C3 Grounding -------> C4 Z3 + breaker ---> ALLOW / BLOCK
                  |                    ^                                               ^
                  |    AI score y      |                                               | verified rule bundle
                  +---> AI-WAF --------+                                         C2 Policy compiler and rule cache
```

| Component | Folder, port | What it does |
|---|---|---|
| Edge gateway | `api_gateway/` :8000 (`ext_proc` :9000) | Verifies JWTs, runs the inline path and keeps the audit log |
| C1 Ingestion | `ingestion/` :8001 | Masks PII in a wiped buffer, joins the AI score within window T, rate counters, TWDE buffer, typed `UnifiedContext` |
| C2 Policy | `api/`, `src/policy_verifier/` :8002 | Lark grammar to FOL and LTLf, static conflict checks in CI, override-eligibility lint, versioned rule cache |
| C3 Tokenizer | `tokenization_ai/` :8010 | Deterministic grounding to typed facts, bounded vocabulary and advisory eta with explanations |
| C4 Engine | `engine/` :8003 | Pre-warmed incremental entailment check, decision table, circuit breaker |
| Stand-in AI-WAF | `ai_waf/` :8005 | Two small models that stand in for a commercial AI-WAF |
| Composition | `transverify/` | Runs all of it together: launcher, demo, in-process stack |

**Decision table** (Section 7.4):

| AI score | Z3 result | Action |
|---|---|---|
| y < θ | explicit deny entailed | BLOCK |
| y < θ | anything else | ALLOW |
| y ≥ θ | Allow entailed by override-eligible rules | ALLOW (override, trace logged) |
| y ≥ θ | not entailed | BLOCK (the AI decision stands) |
| any | unknown, error, too slow, score not present, parse error, evicted | the AI decision stands |

## Run it

Setup, once:

```powershell
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For complete startup instructions, including Docker and running C1–C4 individually, see
[docs/RUNNING_THE_SYSTEM.md](docs/RUNNING_THE_SYSTEM.md).

**Option 1: on this machine, no Docker.** In one terminal:

```powershell
python -m transverify.run
```

In a second terminal, drive the research doc's scenarios (each is checked, and a wrong outcome makes it exit non-zero):

```powershell
python -m transverify.demo
```

The services expose API endpoints only; interactive API documentation remains available at:

- `http://127.0.0.1:8000/`: research console for whole-system and C1–C4 sample tests
- `http://127.0.0.1:8000/docs`: gateway API
- `http://127.0.0.1:8002/docs`: the policy API
- `http://127.0.0.1:8010/docs`: the tokenizer API

The local launcher uses a 25 ms solver budget, because a laptop's first proof after an idle gap takes about 10 ms (cold caches, power states). The research budget of 5 ms is the default everywhere else, and the experiments use it.

**Option 2: the full deployment, with Envoy.** Envoy terminates TLS, verifies JWTs and calls the inline path through `ext_proc`:

```powershell
docker compose up --build -d
python -m transverify.demo --api https://127.0.0.1:8443
docker compose down
```

Send your own request:

```powershell
$token = python -m transverify.token vip-1 enterprise_customer VIP_PREMIUM
$body = '{"subtotal_amount":100,"item_count":1,"user_email":"a@example.test","note":"gift"}'
Invoke-RestMethod http://127.0.0.1:8000/api/v2/financial/orders/checkout -Method Post -Headers @{Authorization="Bearer $token"} -ContentType application/json -Body $body
```

## Write and verify policies

Rules live in [src/policy_verifier/policies/](src/policy_verifier/policies/); the language is in [GRAMMAR.md](src/policy_verifier/GRAMMAR.md).

```text
rule checkout_vip [override_eligible]:
    allow if principal_role == "enterprise_customer"
        and account_tier == "VIP_PREMIUM"
        and method == "POST"
        and route_template == "/api/v2/financial/orders/checkout"
        and auth_valid
        and subtotal_amount <= 5000
        and principal_rate_rps <= 20
        and body_bytes <= 65536
        and injection_signals == 0
        and suspicious_chars <= 3;
```

```powershell
python -m src.policy_verifier.ci_check --baseline-ref origin/main   # the CI gate
```

Publish with `POST /api/v1/rules/publish`. The engine and the tokenizer pick up a new version within a second, and it swaps in atomically.

## Test and measure

```powershell
pytest                                     # everything; tests/tokenization_ai takes much the longest
pytest tests --ignore=tests/tokenization_ai
python -m benchmarks.fetch_datasets        # CSIC 2010 and NSL-KDD, into data/ (not committed)
python -m benchmarks.experiments           # E1 to E9 and the C3 evaluation, about an hour
python -m benchmarks.report                # docs/results/EVALUATION.md
```

## Safety principles

1. **Override only on proof.** TransVerify may only relax an AI block when Z3 proves that the policy entails `Allow(req)`. It adds no blocks beyond explicit policy denials.
2. **Fail to the AI decision.** Any timeout, missing score, parse error, buffer eviction or solver `unknown` means no override.
3. **Rules must cover what the AI is reacting to.** An override-eligible rule must bound per-principal rate, payload size and injection signals, and pin route and method. CI enforces this.
4. **Every decision is auditable.** Each trace holds the facts, rule ids and per-stage timings, without PII.

A proof shows conformance to the policy, not the absence of attacks. See the attack bypass rate in the evaluation.

## What to know before relying on it

- **Development defaults:** `JWT_SECRET` (and the key in `deploy/envoy.yaml`), the API keys and the self-signed edge certificate must be replaced in any real deployment. C1's and C4's internal endpoints trust their callers, so they must stay on a private network.
- **Stand-in AI-WAF:** results depend on it. A commercial AI-WAF may behave differently.
- **Pure Python:** the hot path has no native implementation, so latency is that of Python. TWDE is labelled as a functional reference.
- **HTTP between services:** the design calls for gRPC over Unix domain sockets. Services use keep-alive HTTP, which adds time per hop; the in-process deployment (`transverify/inprocess.py`) has no hops.
- **Older paths:** `POST /v1/ingest`, `/v1/intercept`, `/v1/szcfm/events` and `/v1/analyze` remain for API clients and earlier evaluations. They are not on the decision path. SZ-CFM's own ALLOW/CHALLENGE/BLOCK result does not decide anything in the inline path.

## Repository rules

- `main` is protected: PR, one review, green CI. Work happens on feature branches into `dev`.
- Components import only `shared_contracts`; `transverify/` is the one place that imports them all.
- Changes to `shared_contracts/` should be additive and need all members' approval (see CODEOWNERS).

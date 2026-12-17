# Running TransVerify

This guide covers the complete local stack, the Docker deployment, and running each
service separately. The easiest way to try the research console is the local launcher.

## Requirements

- Python 3 and the project dependencies in `requirements.txt`
- PowerShell on Windows (the examples below use PowerShell)
- Docker Desktop only if using the Docker Compose option

From the repository root, create and prepare the virtual environment once:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell prevents virtual-environment activation, run the project interpreter
directly instead: `.\.venv\Scripts\python.exe`.

## Start the complete local system

From the repository root, run:

```powershell
python -m transverify.run
```

The launcher starts the gateway, C1 ingestion, C2 policy, C3 tokenization, C4 engine,
and stand-in AI-WAF on their local ports. It also publishes the repository's policy
rules and waits for C3 and C4 to load them. This option does not require Docker or
Redis. Keep this terminal open while using the system; press **Ctrl+C** to stop it.

Open the research console at <http://127.0.0.1:8000/>. It has a whole-system request
builder and individual C1–C4 test sections with sample requests. You can also use
the **C2 → Inspect cache → C4 sync** operation to compare the active policy version
with the version loaded by C4. The **Request history** section shows recent gateway
decisions and local trace-based explanations; its in-memory history is cleared when
the gateway restarts. You can also use the API documentation:

| Service | Address |
|---|---|
| Research console and gateway docs | <http://127.0.0.1:8000/> · <http://127.0.0.1:8000/docs> |
| C1 ingestion | <http://127.0.0.1:8001/docs> |
| C2 policy | <http://127.0.0.1:8002/docs> |
| C3 tokenization and grounding | <http://127.0.0.1:8010/docs> |
| C4 verification engine | <http://127.0.0.1:8003/docs> |
| Stand-in AI-WAF | <http://127.0.0.1:8005/docs> |

To run the end-to-end research scenarios in a second terminal:

```powershell
python -m transverify.demo
```

The demo checks the expected outcome of each scenario and exits with a non-zero status
if a result does not match.

## Run the full Docker deployment

From the repository root, start the services and Envoy edge proxy:

```powershell
docker compose up --build -d
```

The research console remains available at <http://127.0.0.1:8000/>. For the demo
through Envoy's TLS endpoint, run:

```powershell
python -m transverify.demo --api https://127.0.0.1:8443
```

The Envoy certificate in this research deployment is self-signed. Stop the Docker
services when finished:

```powershell
docker compose down
```

## Run individual services

Run each service in its **own PowerShell terminal**, with the repository as the current
directory. Activate `.venv` in each terminal (or use the full `.venv\Scripts\python.exe`
path). For a complete manually assembled system, start services in the order below and
start the gateway last.

### Set local service configuration

In each terminal used for manual local startup, set the service URLs. This avoids
accidentally using Docker Compose hostnames from a `.env` file:

```powershell
$env:INGESTION_URL = "http://127.0.0.1:8001"
$env:POLICY_URL = "http://127.0.0.1:8002"
$env:ENGINE_URL = "http://127.0.0.1:8003"
$env:GATEWAY_URL = "http://127.0.0.1:8000"
$env:AI_WAF_URL = "http://127.0.0.1:8005"
$env:TOKENIZATION_URL = "http://127.0.0.1:8010"
$env:TRANSVERIFY_FUSION_WINDOW_MS = "50"
$env:ENGINE_MAX_LATENCY_MS = "25"
$env:ENGINE_SOLVER_TIMEOUT_MS = "25"
$env:AIWAF_ALLOW_SIMULATION = "1"
$env:POLICY_REQUEST_CACHE = "0"
```

### Start C2 policy first

The policy service should load the repository policies at startup so C3 and C4 can
retrieve the active rule bundle:

```powershell
$env:POLICY_BOOTSTRAP_DIR = "src/policy_verifier/policies"
python -m api
```

### Start the other services

In separate terminals, use the same local service configuration above, then start:

| Component | Command | Port |
|---|---|---:|
| C1 Ingestion | `python -m ingestion` | 8001 |
| C3 Tokenization and grounding | `$env:TV_BIND_HOST = "127.0.0.1"; python -m tokenization_ai` | 8010 |
| C4 Verification engine | `python -m engine` | 8003 |
| Stand-in AI-WAF | `python -m ai_waf` | 8005 |
| Gateway and research console | `python -m api_gateway` | 8000 |

When all services are running, open <http://127.0.0.1:8000/>. The C2 policy service
must remain available for rule loading; C1, C3, C4, and AI-WAF must remain available
for whole-system requests. Individual component tests only need the service being
tested and any dependencies that service itself calls.

To run only one service for API development, start that service's command and open its
`/docs` page from the table in the previous section. Some endpoints are internal and
expect gateway-provided headers or typed component data; the research console provides
ready-to-run examples for those contracts.

## Health checks and troubleshooting

Check each service's `/health` endpoint where available. C2's root endpoint
`http://127.0.0.1:8002/` returns its API status. The research console also displays
the availability of C1–C4.

- If a service cannot start, check whether another process is already using its port.
- If the console shows a component offline, start that service and use **Check services**
  to refresh its status.
- If C3 or C4 has no active rules, confirm C2 started with
  `POLICY_BOOTSTRAP_DIR=src/policy_verifier/policies` and is reachable at `POLICY_URL`.
- The local launcher uses a 25 ms solver budget to suit a development machine; research
  measurements use the configured 5 ms budget.
- For Docker Compose, use `docker compose logs -f <service>` to inspect a service, for
  example `docker compose logs -f engine`.

For production, replace the development JWT secret, API keys, and self-signed TLS
certificate, and keep internal component endpoints on a private network.

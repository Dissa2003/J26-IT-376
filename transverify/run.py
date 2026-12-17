"""Start the whole system on this machine: ``python -m transverify.run``.

Starts the five services (plus the stand-in AI-WAF), publishes the policy repository,
waits until C3 and C4 have loaded it, and keeps running until Ctrl+C. Works on Windows,
Linux and macOS, and needs no Docker or Redis.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

from src.policy_verifier.ci_check import DEFAULT_POLICY_DIR, policy_files

ROOT = Path(__file__).resolve().parent.parent

SERVICES = {
    "gateway": ("api_gateway.app:app", 8000, "/health"),
    "ingestion (C1)": ("ingestion.app:app", 8001, "/health"),
    "policy (C2)": ("api.routes:app", 8002, "/"),
    "engine (C4)": ("engine.app:app", 8003, "/health"),
    "ai-waf (stand-in)": ("ai_waf.app:app", 8005, "/health"),
    "tokenizer (C3)": ("tokenization_ai.app:app", 8010, "/health"),
}
# Over HTTP the AI score cannot reach C1 within the doc's 2 ms (its default for the
# in-process path); experiment E3 reports fusion success against this window.
HTTP_FUSION_WINDOW_MS = "50"
# The research budget is 5 ms, on a reference machine with its CPU governor set to
# performance. On a laptop the same proof takes about 10 ms after an idle gap (cold caches,
# power states), so this local launcher uses a wider budget. The experiments keep 5 ms.
LOCAL_SOLVER_BUDGET_MS = "25"


def service_environment() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        INGESTION_URL="http://127.0.0.1:8001",
        POLICY_URL="http://127.0.0.1:8002",
        ENGINE_URL="http://127.0.0.1:8003",
        GATEWAY_URL="http://127.0.0.1:8000",
        AI_WAF_URL="http://127.0.0.1:8005",
        TOKENIZATION_URL="http://127.0.0.1:8010",
        APP_ENV="local",
        POLICY_REQUEST_CACHE=env.get("POLICY_REQUEST_CACHE", "0"),
        AIWAF_ALLOW_SIMULATION="1",
        AIWAF_MODEL=env.get("AIWAF_MODEL", "mlp"),
        TRANSVERIFY_FUSION_WINDOW_MS=env.get("TRANSVERIFY_FUSION_WINDOW_MS", HTTP_FUSION_WINDOW_MS),
        ENGINE_MAX_LATENCY_MS=env.get("ENGINE_MAX_LATENCY_MS", LOCAL_SOLVER_BUDGET_MS),
        ENGINE_SOLVER_TIMEOUT_MS=env.get("ENGINE_SOLVER_TIMEOUT_MS", LOCAL_SOLVER_BUDGET_MS),
    )
    return env


def wait_until(check, timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if check():
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for {what}")


def publish_rules(client: httpx.Client) -> int:
    text = "\n".join(f.read_text(encoding="utf-8") for f in policy_files([DEFAULT_POLICY_DIR]))
    response = client.post("http://127.0.0.1:8002/api/v1/rules/publish", json={"dsl": text, "note": "startup"})
    response.raise_for_status()
    return response.json()["published"]["version"]


def start(log_dir: Path | None = None) -> list[subprocess.Popen]:
    env = service_environment()
    processes = []
    for name, (target, port, _) in SERVICES.items():
        stream = subprocess.DEVNULL
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            stream = (log_dir / f"{target.split('.')[0]}.log").open("w", encoding="utf-8")
        processes.append(subprocess.Popen(
            [sys.executable, "-m", "uvicorn", target, "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
            cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
        ))
    return processes


def stop(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        process.terminate()
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def wait_ready() -> int:
    """Wait for every service and for rule version 1 to reach C3 and C4; returns the version."""
    with httpx.Client(timeout=5, trust_env=False) as client:
        for name, (_, port, path) in SERVICES.items():
            wait_until(lambda p=port, q=path: client.get(f"http://127.0.0.1:{p}{q}").status_code == 200, 90, name)
        version = publish_rules(client)
        wait_until(
            lambda: client.get("http://127.0.0.1:8003/v1/circuit-breaker/status").json()["rule_version"] == version,
            30, "the engine to load the rules",
        )
        wait_until(
            lambda: client.post(
                "http://127.0.0.1:8010/v1/eta",
                json={"context": {"event_id": "1", "recv_ts_ns": 0, "y_status": "MISSING", "method": "GET", "route_template": "/"}},
            ).json()["rule_version"] == version,
            30, "the tokenizer to load the rules",
        )
    return version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logs", type=Path, default=ROOT / ".transverify_logs", help="where service logs go")
    args = parser.parse_args(argv)
    processes = start(args.logs)
    try:
        version = wait_ready()
        print(f"\nTransVerify is running with rule version {version}.\n")
        print("  Research console  http://127.0.0.1:8000/")
        print("  Protected API     http://127.0.0.1:8000/api/...")
        print("  Gateway API docs  http://127.0.0.1:8000/docs")
        print("  Policy API (C2)   http://127.0.0.1:8002/docs")
        print("  Tokenizer API     http://127.0.0.1:8010/docs")
        print("  Engine (C4)       http://127.0.0.1:8003/v1/circuit-breaker/status")
        print("  Ingestion (C1)    http://127.0.0.1:8001/v1/metrics")
        print("\nIn another terminal: python -m transverify.demo\nPress Ctrl+C to stop.")
        while all(process.poll() is None for process in processes):
            time.sleep(0.5)
        print("A service exited unexpectedly; stopping the rest. See the logs in", args.logs)
        return 1
    except KeyboardInterrupt:
        return 0
    except TimeoutError as exc:
        print(f"{exc}; see the logs in {args.logs}", file=sys.stderr)
        return 1
    finally:
        stop(processes)


if __name__ == "__main__":
    sys.exit(main())

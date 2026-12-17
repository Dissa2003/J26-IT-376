from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from shared_contracts.config import get_settings, tune_for_low_latency
from shared_contracts.interfaces import Notifier
from shared_contracts.models import Alert, RawEvent
from shared_contracts.pipeline_clients import (
    HttpContextClient,
    HttpGroundingClient,
    HttpUpstream,
    HttpVerifierClient,
    HttpWafClient,
)

from .jwt_verify import InvalidToken, verify_hs256
from .middleware import install_middleware, require_api_key
from .notifiers import LogNotifier
from .pipeline import InlinePipeline

log = logging.getLogger("gateway")

MAX_BODY_BYTES = 262_144
UI_DIRECTORY = Path(__file__).with_name("static")


class UiCaptureRequest(BaseModel):
    method: str = Field(default="POST", pattern="^(GET|POST|PUT|PATCH|DELETE)$")
    path: str = Field(
        default="/api/v2/financial/orders/checkout", min_length=1, max_length=2048
    )
    body: dict[str, Any] = Field(default_factory=dict)
    threat_score: float = Field(default=0.94, ge=0.0, le=1.0)


def build_http_pipeline() -> InlinePipeline:
    """One service per component, as in the architecture figure."""
    s = get_settings()
    return InlinePipeline(
        HttpContextClient(s.ingestion_url),
        HttpWafClient(s.ai_waf_url),
        HttpGroundingClient(s.tokenization_url),
        HttpVerifierClient(s.engine_url),
        HttpUpstream(s.upstream_url) if s.upstream_url else None,
        theta=s.anomaly_threshold,
    )


def create_app(
    notifier: Notifier | None = None,
    ingestion_url: str | None = None,
    pipeline: InlinePipeline | None = None,
) -> FastAPI:
    tune_for_low_latency()
    s = get_settings()
    notifier = notifier or LogNotifier()
    ingestion_url = (ingestion_url or s.ingestion_url).rstrip("/")
    alerts: list[Alert] = []
    inline: list[InlinePipeline] = [pipeline] if pipeline is not None else []

    def get_pipeline() -> InlinePipeline:
        if not inline:
            inline.append(build_http_pipeline())
        return inline[0]

    def start_edge_integration() -> None:
        """Serve Envoy's ext_proc filter too, sharing this pipeline and its audit log."""
        port = os.environ.get("EXT_PROC_PORT")
        if port:
            from .ext_proc import start_server

            app.state.ext_proc = start_server(get_pipeline(), int(port))

    app = FastAPI(title="api_gateway", on_startup=[start_edge_integration])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    install_middleware(app)
    app.mount("/ui-assets", StaticFiles(directory=UI_DIRECTORY), name="ui-assets")

    async def send_upstream(method: str, url: str, **kwargs: Any) -> httpx.Response:
        try:
            async with httpx.AsyncClient(timeout=10.0, trust_env=False) as client:
                return await client.request(method, url, **kwargs)
        except httpx.RequestError as exc:
            raise HTTPException(502, f"Research console upstream unavailable: {exc}") from exc

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "api_gateway"}

    @app.get("/", include_in_schema=False)
    def research_console() -> FileResponse:
        return FileResponse(
            UI_DIRECTORY / "index.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/ui-api/status", include_in_schema=False)
    async def ui_service_status() -> dict[str, Any]:
        services = [
            ("C1 Ingestion", s.ingestion_url, "/health"),
            ("C2 Policy", s.policy_url, "/"),
            ("C3 Grounding", s.tokenization_url, "/health"),
            ("C4 Verification", s.engine_url, "/health"),
        ]

        async def check(client: httpx.AsyncClient, name: str, base_url: str, path: str):
            try:
                response = await client.get(f"{base_url.rstrip('/')}{path}")
                try:
                    detail = response.json()
                except ValueError:
                    detail = response.text
                return {
                    "name": name,
                    "status": "online" if response.is_success else "offline",
                    "status_code": response.status_code,
                    "detail": detail,
                }
            except httpx.RequestError as exc:
                return {"name": name, "status": "offline", "detail": str(exc)}

        async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
            components = await asyncio.gather(
                *(check(client, name, url, path) for name, url, path in services)
            )
        return {
            "status": "online" if all(item["status"] == "online" for item in components) else "degraded",
            "components": components,
        }

    @app.get("/ui-api/trace/{event_id}", include_in_schema=False)
    def ui_request_trace(event_id: str) -> dict[str, Any]:
        for trace in get_pipeline().audit.recent(1000):
            if trace.event_id == event_id:
                return trace.model_dump()
        raise HTTPException(404, "No recent pipeline trace exists for this event")

    @app.get("/ui-api/history", include_in_schema=False)
    def ui_request_history(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        audit = get_pipeline().audit
        return {
            "totals": audit.totals,
            "traces": [trace.model_dump() for trace in audit.recent(limit)],
        }

    @app.api_route("/ui-api/{component}/{operation}", methods=["GET", "POST"], include_in_schema=False)
    async def ui_component_request(component: str, operation: str, request: Request) -> Response:
        if component == "c2" and operation == "cache":
            if request.method != "GET":
                raise HTTPException(405, "C2 cache inspection requires GET")
            started = time.perf_counter()
            policy_response = await send_upstream(
                "GET",
                f"{s.policy_url.rstrip('/')}/api/v1/rule-cache/active",
                params={"include_smt2": "false"},
            )
            engine_response = await send_upstream(
                "GET",
                f"{s.engine_url.rstrip('/')}/v1/circuit-breaker/status",
            )
            if not engine_response.is_success:
                return JSONResponse(
                    content={"error": "engine_status_unavailable", "detail": engine_response.text},
                    status_code=engine_response.status_code,
                )
            if policy_response.status_code == 404:
                policy_cache: dict[str, Any] = {"status": "empty", "version": None, "rules": []}
            elif not policy_response.is_success:
                return JSONResponse(
                    content={"error": "policy_cache_unavailable", "detail": policy_response.text},
                    status_code=policy_response.status_code,
                )
            else:
                active = policy_response.json()
                policy_cache = {
                    "status": "active",
                    "version": active["version"],
                    "ruleset_hash": active["ruleset_hash"],
                    "published_at": active["published_at"],
                    "note": active["note"],
                    "rule_count": active["rule_count"],
                    "override_eligible_rule_ids": active["override_eligible_rule_ids"],
                    "rules": active["rules"],
                    "canonical_dsl": active["canonical_dsl"],
                }
            engine = engine_response.json()
            active_version = policy_cache["version"]
            loaded_version = engine.get("rule_version")
            sync_state = (
                "synced"
                if active_version is not None and active_version == loaded_version
                else "pending"
                if active_version is not None and loaded_version is not None
                else "not_loaded"
            )
            return JSONResponse(
                content={
                    "policy_cache": policy_cache,
                    "c4": {
                        "rule_version": loaded_version,
                        "state": engine.get("state"),
                        "rule_sync_error": engine.get("rule_sync_error"),
                    },
                    "sync_state": sync_state,
                },
                headers={"x-ui-upstream-ms": f"{(time.perf_counter() - started) * 1000:.2f}"},
            )
        if component == "c1" and operation == "capture":
            if request.method != "POST":
                raise HTTPException(405, "C1 capture requires POST")
            capture = UiCaptureRequest.model_validate(await request.json())
            if not capture.path.startswith("/") or capture.path.startswith("//"):
                raise HTTPException(422, "Request path must begin with a single slash")

            base_url = ingestion_url
            event_id = str(secrets.randbits(64))
            started = time.perf_counter()
            score_response = await send_upstream(
                "POST",
                f"{base_url}/v1/threat-score",
                json={"event_id": event_id, "threat_score": capture.threat_score},
            )
            if score_response.is_success:
                response = await send_upstream(
                    "POST",
                    f"{base_url}/v2/capture",
                    content=json.dumps(capture.body).encode("utf-8"),
                    headers={
                        "content-type": "application/json",
                        "x-tv-method": capture.method,
                        "x-tv-path": capture.path,
                        "x-tv-event-id": event_id,
                        "x-tv-auth-valid": "false",
                    },
                )
            else:
                response = score_response
            elapsed_ms = (time.perf_counter() - started) * 1000
        else:
            operations = {
                ("c2", "compile"): ("POST", s.policy_url, "/api/v1/rules/compile"),
                ("c2", "verify"): ("POST", s.policy_url, "/api/v1/rules/verify"),
                ("c2", "active"): ("GET", s.policy_url, "/api/v1/rule-cache/active"),
                ("c3", "ground"): ("POST", s.tokenization_url, "/v1/ground"),
                ("c3", "eta"): ("POST", s.tokenization_url, "/v1/eta"),
                ("c4", "verify"): ("POST", s.engine_url, "/v1/verify/runtime"),
            }
            target = operations.get((component, operation))
            if target is None:
                raise HTTPException(404, "Unknown research-console operation")
            method, base_url, path = target
            if request.method != method:
                raise HTTPException(405, f"This operation requires {method}")
            payload = await request.json() if method == "POST" else None
            started = time.perf_counter()
            response = await send_upstream(
                method,
                f"{base_url.rstrip('/')}{path}",
                json=payload,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000

        headers = {"x-ui-upstream-ms": f"{elapsed_ms:.2f}"}
        try:
            return JSONResponse(
                content=response.json(),
                status_code=response.status_code,
                headers=headers,
            )
        except ValueError:
            return Response(
                content=response.content,
                status_code=response.status_code,
                media_type=response.headers.get("content-type"),
                headers=headers,
            )

    @app.post("/v1/events", dependencies=[Depends(require_api_key)], status_code=202)
    def submit_event(event: RawEvent) -> dict[str, Any]:
        if not isinstance(event.payload, dict):
            raise HTTPException(400, "Event payload must be a JSON object")
        for key, value in event.payload.items():
            if isinstance(value, str) and key in {
                "amount",
                "price",
                "count",
                "rate_limit",
                "request_rate",
                "threat_score",
            }:
                try:
                    float(value)
                except ValueError as exc:
                    raise HTTPException(
                        400, f"Invalid numeric format for field '{key}': {value}"
                    ) from exc

        try:
            r = httpx.post(f"{ingestion_url}/v1/ingest", content=event.model_dump_json(),
                           headers={"content-type": "application/json"}, timeout=10)
            r.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(exc.response.status_code, exc.response.text) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"ingestion unavailable: {exc}") from exc
        # Ingestion answers "accepted" when processing is asynchronous, or with a prediction.
        return r.json()

    @app.get("/v1/alerts", dependencies=[Depends(require_api_key)])
    def list_alerts() -> list[Alert]:
        return alerts

    # Internal (network-private) endpoint called by the engine.
    @app.post("/internal/alerts", status_code=201)
    def receive_alert(alert: Alert) -> Alert:
        alerts.append(alert)
        notifier.notify(alert)
        return alert

    @app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def protected_api(
        path: str,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> Response:
        """The protected application's traffic: every request takes the inline path."""
        claims: dict[str, Any] = {}
        auth_valid = False
        if authorization is not None:
            token = authorization[7:].strip() if authorization.startswith("Bearer ") else ""
            try:
                claims = verify_hs256(token, get_settings().jwt_secret)
            except InvalidToken as exc:
                return JSONResponse({"error": "invalid_token", "detail": str(exc)}, status_code=401)
            auth_valid = True
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            return JSONResponse({"error": "payload_too_large", "limit": MAX_BODY_BYTES}, status_code=413)
        target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        event_id = str(secrets.randbits(64))
        result = await run_in_threadpool(
            get_pipeline().handle, request.method, target, body, claims, auth_valid, event_id
        )
        return Response(
            content=result.body,
            status_code=result.status,
            media_type=result.content_type,
            headers=result.headers,
        )

    @app.get("/v1/audit", dependencies=[Depends(require_api_key)])
    def audit(limit: int = 100) -> dict[str, Any]:
        log_ = get_pipeline().audit
        return {"totals": log_.totals, "traces": [t.model_dump() for t in log_.recent(min(limit, 1000))]}

    @app.get("/v1/audit/stream", dependencies=[Depends(require_api_key)])
    async def audit_stream() -> StreamingResponse:
        """Decisions as they happen (server-sent events), for the SOC view."""

        async def events():
            log_ = get_pipeline().audit
            seen = log_.sequence
            while True:
                current = log_.sequence
                if current > seen:
                    for trace in reversed(log_.recent(min(current - seen, 100))):
                        yield f"data: {json.dumps(trace.model_dump())}\n\n"
                    seen = current
                await asyncio.sleep(0.25)

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


app = create_app()

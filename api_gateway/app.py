from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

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

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "api_gateway"}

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

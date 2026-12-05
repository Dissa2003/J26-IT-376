"""HTTP clients for the inline path (one service per component).

The research doc specifies gRPC over Unix domain sockets on one host; on this project's
Windows and Docker targets these clients use keep-alive HTTP instead. Every hop is timed
by the gateway and counts toward the latency budget.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from .claims import encode_claims
from .unified_context import CaptureResponse, UnifiedContext

_LIMITS = httpx.Limits(max_connections=128, max_keepalive_connections=64)


def _client(base_url: str, timeout: float) -> httpx.Client:
    return httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, limits=_LIMITS, trust_env=False)


class HttpContextClient:
    def __init__(self, base_url: str, timeout: float = 2.0) -> None:
        self._http = _client(base_url, timeout)

    def capture(
        self, event_id: str, method: str, path: str, body: bytes,
        claims: Mapping[str, Any], auth_valid: bool, session_id: str | None,
    ) -> CaptureResponse:
        headers = {
            "x-tv-method": method,
            "x-tv-path": path,
            "x-tv-event-id": event_id,
            "x-tv-claims": encode_claims(claims),
            "x-tv-auth-valid": "true" if auth_valid else "false",
            "content-type": "application/octet-stream",
        }
        if session_id:
            headers["x-tv-session"] = session_id
        response = self._http.post("/v2/capture", content=body, headers=headers)
        response.raise_for_status()
        return CaptureResponse.model_validate(response.json())

    def deliver_score(self, event_id: str, score: float) -> None:
        self._http.post("/v1/threat-score", json={"event_id": event_id, "threat_score": score}).raise_for_status()

    def commit(self, session_id: str, route: str, method: str) -> None:
        self._http.post(
            "/v2/commit", json={"session_id": session_id, "route_template": route, "method": method}
        ).raise_for_status()


class HttpWafClient:
    def __init__(self, base_url: str, timeout: float = 1.0) -> None:
        self._http = _client(base_url, timeout)

    def score(self, event_id: str, method: str, path: str, body: bytes, claims: Mapping[str, Any]) -> float:
        headers = {"x-waf-method": method, "x-waf-path": path, "x-waf-event-id": event_id}
        if claims.get("sub"):
            headers["x-waf-principal"] = str(claims["sub"])
        response = self._http.post("/v1/score", content=body, headers=headers)
        response.raise_for_status()
        return float(response.json()["score"])


class HttpGroundingClient:
    def __init__(self, base_url: str, timeout: float = 1.0) -> None:
        self._http = _client(base_url, timeout)

    def ground(self, context: UnifiedContext) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        response = self._http.post("/v1/ground", json={"context": context.model_dump()})
        response.raise_for_status()
        body = response.json()
        return body["facts"], body["history"]

    def eta(self, context: UnifiedContext) -> tuple[float | None, list[str]]:
        response = self._http.post("/v1/eta", json={"context": context.model_dump()})
        response.raise_for_status()
        body = response.json()
        return body["eta"], [item["token"] for item in body["attributions"]]


class HttpVerifierClient:
    def __init__(self, base_url: str, timeout: float = 1.0) -> None:
        self._http = _client(base_url, timeout)

    def verify(
        self, event_id: str, score: float, y_status: str,
        facts: Mapping[str, Any], history: list[dict[str, Any]],
    ) -> dict[str, Any]:
        response = self._http.post(
            "/v1/verify/runtime",
            json={
                "event_id": event_id,
                "threat_score": score,
                "y_status": y_status,
                "facts": dict(facts),
                "history": history,
            },
        )
        response.raise_for_status()
        return response.json()


class HttpUpstream:
    def __init__(self, base_url: str, timeout: float = 5.0) -> None:
        self._http = _client(base_url, timeout)

    def forward(self, method: str, path: str, body: bytes, headers: Mapping[str, str]) -> tuple[int, bytes, str]:
        response = self._http.request(method, path, content=body, headers=dict(headers))
        return response.status_code, response.content, response.headers.get("content-type", "application/json")

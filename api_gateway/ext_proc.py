"""Envoy external-processing (``ext_proc``) service: the edge integration of Section 6.2.

Envoy terminates TLS and verifies the JWT, then streams each request's headers and body
here. The inline pipeline decides: ALLOW continues to the upstream, BLOCK becomes an
immediate 403. The token is verified again here, since its claims become identity facts
and this service must not depend on how a sidecar happens to be configured.

Any failure here is left to Envoy's ``failure_mode_allow: false``, so an unavailable
service blocks rather than passing traffic unchecked.
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import Iterator
from concurrent import futures
from typing import Any

import grpc
from envoy.config.core.v3 import base_pb2
from envoy.service.ext_proc.v3 import external_processor_pb2 as ep
from envoy.service.ext_proc.v3 import external_processor_pb2_grpc as ep_grpc
from envoy.type.v3 import http_status_pb2

from shared_contracts.config import get_settings

from .jwt_verify import InvalidToken, verify_hs256
from .pipeline import GatewayResponse, InlinePipeline

log = logging.getLogger("gateway.ext_proc")

DEFAULT_PORT = 9000


def _headers(message: ep.HttpHeaders) -> dict[str, str]:
    result: dict[str, str] = {}
    for header in message.headers.headers:
        value = header.raw_value.decode("utf-8", "replace") if header.raw_value else header.value
        result[header.key.lower()] = value
    return result


def _set_header(mutation, key: str, value: str) -> None:
    option = mutation.set_headers.add()
    option.header.key = key
    option.header.raw_value = value.encode()


class ExternalProcessor(ep_grpc.ExternalProcessorServicer):
    def __init__(self, pipeline: InlinePipeline, jwt_secret: str | None = None) -> None:
        self.pipeline = pipeline
        self.jwt_secret = jwt_secret or get_settings().jwt_secret

    def _identity(self, headers: dict[str, str]) -> tuple[dict[str, Any], bool]:
        authorization = headers.get("authorization", "")
        if not authorization.startswith("Bearer "):
            return {}, False
        try:
            return verify_hs256(authorization[7:].strip(), self.jwt_secret), True
        except InvalidToken:
            return {}, False

    def _decide(self, headers: dict[str, str], body: bytes) -> GatewayResponse:
        claims, auth_valid = self._identity(headers)
        return self.pipeline.handle(
            headers.get(":method", "GET"), headers.get(":path", "/"), body, claims, auth_valid,
            str(secrets.randbits(64)),
        )

    @staticmethod
    def _request_reply(result: GatewayResponse, phase: str) -> ep.ProcessingResponse:
        if result.trace.decision == "ALLOW":
            reply = ep.ProcessingResponse()
            getattr(reply, phase).response.status = ep.CommonResponse.CONTINUE
            return reply
        reply = ep.ProcessingResponse()
        immediate = reply.immediate_response
        immediate.status.code = http_status_pb2.Forbidden
        immediate.body = result.body
        immediate.details = "transverify_block"
        _set_header(immediate.headers, "content-type", result.content_type)
        for key, value in result.headers.items():
            _set_header(immediate.headers, key, value)
        return reply

    def Process(  # noqa: N802 - name fixed by the service definition
        self, request_iterator: Iterator[ep.ProcessingRequest], context
    ) -> Iterator[ep.ProcessingResponse]:
        headers: dict[str, str] = {}
        result: GatewayResponse | None = None
        for message in request_iterator:
            kind = message.WhichOneof("request")
            if kind == "request_headers":
                headers = _headers(message.request_headers)
                if message.request_headers.end_of_stream:
                    result = self._decide(headers, b"")
                    yield self._request_reply(result, "request_headers")
                    if result.trace.decision != "ALLOW":
                        return
                else:
                    reply = ep.ProcessingResponse()
                    reply.request_headers.response.status = ep.CommonResponse.CONTINUE
                    yield reply
            elif kind == "request_body":
                result = self._decide(headers, bytes(message.request_body.body))
                yield self._request_reply(result, "request_body")
                if result.trace.decision != "ALLOW":
                    return
            elif kind == "response_headers":
                reply = ep.ProcessingResponse()
                if result is not None:
                    for key, value in result.headers.items():
                        _set_header(reply.response_headers.response.header_mutation, key, value)
                yield reply
            else:
                # Modes this filter is not configured for: nothing to change.
                yield ep.ProcessingResponse()


def start_server(pipeline: InlinePipeline, port: int = DEFAULT_PORT, host: str = "0.0.0.0") -> grpc.Server:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=64, thread_name_prefix="ext-proc"))
    ep_grpc.add_ExternalProcessorServicer_to_server(ExternalProcessor(pipeline), server)
    bound = server.add_insecure_port(f"{host}:{port}")
    if not bound:
        raise OSError(f"Could not bind the ext_proc port {port}")
    server.start()
    server.bound_port = bound
    log.info("ext_proc listening on %s:%s", host, bound)
    return server


__all__ = ["DEFAULT_PORT", "ExternalProcessor", "base_pb2", "start_server"]

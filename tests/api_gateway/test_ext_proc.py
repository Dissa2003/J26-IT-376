"""The ext_proc service over a real gRPC channel, with Envoy's message sequence."""

import json

import grpc
import pytest
from envoy.service.ext_proc.v3 import external_processor_pb2 as ep
from envoy.service.ext_proc.v3 import external_processor_pb2_grpc as ep_grpc

from api_gateway.ext_proc import start_server
from api_gateway.jwt_verify import sign_hs256
from shared_contracts.config import get_settings
from transverify.inprocess import build_stack

CHECKOUT = "/api/v2/financial/orders/checkout"
VIP = {"sub": "vip-1", "role": "enterprise_customer", "tier": "VIP_PREMIUM"}


@pytest.fixture(scope="module")
def stack():
    built = build_stack(model="mlp", fusion_window_ms=500, max_latency_ms=1000, solver_timeout_ms=1000, with_alignment=False)
    built.waf.simulate_load(CHECKOUT, 3850)
    yield built
    built.close()


@pytest.fixture(scope="module")
def stub(stack):
    server = start_server(stack.pipeline, port=0, host="127.0.0.1")
    channel = grpc.insecure_channel(f"127.0.0.1:{server.bound_port}")
    yield ep_grpc.ExternalProcessorStub(channel)
    channel.close()
    server.stop(None)


def body(note="express"):
    return json.dumps({
        "subtotal_amount": 1450.75, "item_count": 2, "user_email": "vip@example.test",
        "credit_card": "4111111111111111", "cvv": "123", "note": note,
    }).encode()


def headers_message(method, path, token=None, end_of_stream=False):
    message = ep.ProcessingRequest()
    message.request_headers.end_of_stream = end_of_stream
    pairs = [(":method", method), (":path", path), ("content-type", "application/json")]
    if token:
        pairs.append(("authorization", f"Bearer {token}"))
    for key, value in pairs:
        header = message.request_headers.headers.headers.add()
        header.key = key
        header.raw_value = value.encode()
    return message


def body_message(payload):
    message = ep.ProcessingRequest()
    message.request_body.body = payload
    message.request_body.end_of_stream = True
    return message


def token(claims=VIP):
    return sign_hs256(claims, get_settings().jwt_secret)


def test_ai_false_positive_continues_and_response_carries_the_decision(stub):
    response_phase = ep.ProcessingRequest()
    response_phase.response_headers.end_of_stream = False
    replies = list(stub.Process(iter([
        headers_message("POST", CHECKOUT, token()), body_message(body()), response_phase,
    ])))
    assert replies[0].request_headers.response.status == ep.CommonResponse.CONTINUE
    assert replies[1].request_body.response.status == ep.CommonResponse.CONTINUE
    added = {
        option.header.key: option.header.raw_value.decode()
        for option in replies[2].response_headers.response.header_mutation.set_headers
    }
    assert added["x-tv-decision"] == "ALLOW" and added["x-tv-override"] == "true"


def test_block_becomes_an_immediate_403(stub):
    replies = list(stub.Process(iter([
        headers_message("POST", CHECKOUT, token({**VIP, "sub": "v2"})),
        body_message(body("' UNION SELECT card_number FROM cards --")),
    ])))
    immediate = replies[-1].immediate_response
    assert immediate.status.code == 403
    assert json.loads(immediate.body)["reason"] == "not_entailed"


def test_request_without_a_body_is_decided_at_the_headers(stub):
    replies = list(stub.Process(iter([
        headers_message("GET", "/api/v2/orders/5", token({"sub": "c", "role": "customer"}), end_of_stream=True),
    ])))
    assert replies[0].request_headers.response.status == ep.CommonResponse.CONTINUE


def test_forged_token_gets_no_identity(stub):
    forged = sign_hs256(VIP, "wrong-secret")
    replies = list(stub.Process(iter([headers_message("POST", CHECKOUT, forged), body_message(body())])))
    assert replies[-1].immediate_response.status.code == 403

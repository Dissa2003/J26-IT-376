"""Protobuf message classes for ``unified_context.proto`` (see ``szcfm_proto`` for the approach)."""

from __future__ import annotations

import json

from google.protobuf import descriptor_pb2, descriptor_pool
from google.protobuf.message_factory import GetMessageClass

from shared_contracts.unified_context import MaskedField, SessionEvent, Structure, UnifiedContext

PROTO_PACKAGE = "transverify.ingest.v2"
PROTO_FILE = "unified_context.proto"

_F = descriptor_pb2.FieldDescriptorProto
_OPTIONAL, _REPEATED = _F.LABEL_OPTIONAL, _F.LABEL_REPEATED

SCORE_STATUS_VALUES = ("SCORE_UNSPECIFIED", "PRESENT", "MISSING", "LATE")
METHOD_VALUES = ("METHOD_UNSPECIFIED", "GET", "POST", "PUT", "PATCH", "DELETE")


def _add(message, name: str, number: int, type_: int, label: int = _OPTIONAL, type_name: str = "") -> None:
    field = message.field.add(name=name, number=number, type=type_, label=label)
    if type_name:
        field.type_name = type_name


def _file_descriptor() -> descriptor_pb2.FileDescriptorProto:
    file = descriptor_pb2.FileDescriptorProto(name=PROTO_FILE, package=PROTO_PACKAGE, syntax="proto3")
    status = file.enum_type.add(name="ScoreStatus")
    for number, name in enumerate(SCORE_STATUS_VALUES):
        status.value.add(name=name, number=number)
    method = file.enum_type.add(name="Method")
    for number, name in enumerate(METHOD_VALUES):
        method.value.add(name=name, number=number)

    masked = file.message_type.add(name="MaskedField")
    _add(masked, "json_path", 1, _F.TYPE_STRING)
    _add(masked, "pii_class", 2, _F.TYPE_STRING)
    _add(masked, "length", 3, _F.TYPE_UINT32)

    structure = file.message_type.add(name="Structure")
    _add(structure, "node_count", 1, _F.TYPE_UINT32)
    _add(structure, "max_depth", 2, _F.TYPE_UINT32)
    _add(structure, "array_count", 3, _F.TYPE_UINT32)
    _add(structure, "body_bytes", 4, _F.TYPE_UINT32)
    _add(structure, "srr", 5, _F.TYPE_FLOAT)

    event = file.message_type.add(name="SessionEvent")
    _add(event, "route_template", 1, _F.TYPE_STRING)
    _add(event, "method", 2, _F.TYPE_ENUM, type_name=f".{PROTO_PACKAGE}.Method")

    context = file.message_type.add(name="UnifiedContext")
    _add(context, "event_id", 1, _F.TYPE_FIXED64)
    _add(context, "recv_ts_ns", 2, _F.TYPE_UINT64)
    _add(context, "y_status", 3, _F.TYPE_ENUM, type_name=f".{PROTO_PACKAGE}.ScoreStatus")
    _add(context, "ai_score", 4, _F.TYPE_FLOAT)
    _add(context, "method", 5, _F.TYPE_ENUM, type_name=f".{PROTO_PACKAGE}.Method")
    _add(context, "route_template", 6, _F.TYPE_STRING)
    _add(context, "principal_role", 7, _F.TYPE_STRING)
    _add(context, "account_tier", 8, _F.TYPE_STRING)
    _add(context, "auth_valid", 9, _F.TYPE_BOOL)
    _add(context, "principal_rate_rps", 10, _F.TYPE_UINT32)
    _add(context, "endpoint_rate_rps", 11, _F.TYPE_UINT32)
    entry = context.nested_type.add(name="NumericFieldsEntry")
    entry.options.map_entry = True
    _add(entry, "key", 1, _F.TYPE_STRING)
    _add(entry, "value", 2, _F.TYPE_DOUBLE)
    _add(context, "numeric_fields", 12, _F.TYPE_MESSAGE, _REPEATED,
         f".{PROTO_PACKAGE}.UnifiedContext.NumericFieldsEntry")
    _add(context, "masked", 13, _F.TYPE_MESSAGE, _REPEATED, f".{PROTO_PACKAGE}.MaskedField")
    _add(context, "structure", 14, _F.TYPE_MESSAGE, type_name=f".{PROTO_PACKAGE}.Structure")
    _add(context, "dense_features", 15, _F.TYPE_FLOAT, _REPEATED)
    _add(context, "schema_version", 16, _F.TYPE_UINT32)
    _add(context, "parse_ok", 17, _F.TYPE_BOOL)
    _add(context, "history", 18, _F.TYPE_MESSAGE, _REPEATED, f".{PROTO_PACKAGE}.SessionEvent")
    _add(context, "masked_body", 19, _F.TYPE_BYTES)
    _add(context, "injection_signals", 20, _F.TYPE_UINT32)
    _add(context, "suspicious_chars", 21, _F.TYPE_UINT32)
    return file


def _register():
    pool = descriptor_pool.Default()
    try:
        descriptor = pool.FindFileByName(PROTO_FILE)
    except KeyError:
        pool.Add(_file_descriptor())
        descriptor = pool.FindFileByName(PROTO_FILE)
    return GetMessageClass(descriptor.message_types_by_name["UnifiedContext"])


UnifiedContextMessage = _register()


def _method_number(method: str) -> int:
    return METHOD_VALUES.index(method) if method in METHOD_VALUES else 0


def to_protobuf(context: UnifiedContext) -> bytes:
    message = UnifiedContextMessage(
        event_id=int(context.event_id),
        recv_ts_ns=context.recv_ts_ns,
        y_status=SCORE_STATUS_VALUES.index(context.y_status),
        ai_score=context.ai_score or 0.0,
        method=_method_number(context.method),
        route_template=context.route_template,
        principal_role=context.principal_role,
        account_tier=context.account_tier,
        auth_valid=context.auth_valid,
        principal_rate_rps=context.principal_rate_rps,
        endpoint_rate_rps=context.endpoint_rate_rps,
        injection_signals=context.injection_signals,
        suspicious_chars=context.suspicious_chars,
        dense_features=context.dense_features,
        schema_version=context.schema_version,
        parse_ok=context.parse_ok,
    )
    message.numeric_fields.update(context.numeric_fields)
    for item in context.masked:
        message.masked.add(json_path=item.json_path, pii_class=item.pii_class, length=item.length)
    structure = context.structure
    message.structure.node_count = structure.node_count
    message.structure.max_depth = structure.max_depth
    message.structure.array_count = structure.array_count
    message.structure.body_bytes = structure.body_bytes
    message.structure.srr = structure.srr
    for event in context.history:
        message.history.add(route_template=event.route_template, method=_method_number(event.method))
    if context.masked_body is not None:
        message.masked_body = json.dumps(context.masked_body, separators=(",", ":")).encode()
    return message.SerializeToString()


def from_protobuf(data: bytes) -> UnifiedContext:
    message = UnifiedContextMessage.FromString(data)
    status = SCORE_STATUS_VALUES[message.y_status]
    return UnifiedContext(
        event_id=str(message.event_id),
        recv_ts_ns=message.recv_ts_ns,
        y_status="MISSING" if status == "SCORE_UNSPECIFIED" else status,
        ai_score=message.ai_score if status == "PRESENT" else None,
        method=METHOD_VALUES[message.method],
        route_template=message.route_template,
        principal_role=message.principal_role,
        account_tier=message.account_tier,
        auth_valid=message.auth_valid,
        principal_rate_rps=message.principal_rate_rps,
        endpoint_rate_rps=message.endpoint_rate_rps,
        injection_signals=message.injection_signals,
        suspicious_chars=message.suspicious_chars,
        numeric_fields=dict(message.numeric_fields),
        masked=[MaskedField(json_path=m.json_path, pii_class=m.pii_class, length=m.length) for m in message.masked],
        structure=Structure(
            node_count=message.structure.node_count,
            max_depth=message.structure.max_depth,
            array_count=message.structure.array_count,
            body_bytes=message.structure.body_bytes,
            srr=message.structure.srr,
        ),
        dense_features=list(message.dense_features),
        schema_version=message.schema_version,
        parse_ok=message.parse_ok,
        history=[SessionEvent(route_template=e.route_template, method=METHOD_VALUES[e.method]) for e in message.history],
        masked_body=json.loads(message.masked_body) if message.masked_body else None,
    )

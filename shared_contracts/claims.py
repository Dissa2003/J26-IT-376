"""Verified JWT claims as carried from the gateway to C1 in a header."""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from typing import Any


def encode_claims(claims: Mapping[str, Any]) -> str:
    return base64.urlsafe_b64encode(json.dumps(dict(claims), separators=(",", ":")).encode()).decode()


def decode_claims(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    try:
        decoded = json.loads(base64.urlsafe_b64decode(value.encode()))
    except ValueError:
        return {}
    return decoded if isinstance(decoded, dict) else {}

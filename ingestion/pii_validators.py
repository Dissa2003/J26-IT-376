"""Byte-level PII validators (research doc, Section 7.1.4).

Everything works on a span of a mutable buffer through regex ``pos``/``endpos`` and
integer indexing, so classifying a value does not create a ``str`` or ``bytes`` copy
of it. That is what lets the masker overwrite PII before any conversion happens.
"""

from __future__ import annotations

import re
from collections.abc import Buffer

_EMAIL = re.compile(rb"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)+")
_CARD_SHAPE = re.compile(rb"\d(?:[ -]?\d){12,18}")
_NIC_OLD = re.compile(rb"\d{9}[VvXx]")
_NIC_NEW = re.compile(rb"(?:19|20)\d{2}(?:[0-3]\d{2}|[5-8]\d{2})\d{5}")
_E164 = re.compile(rb"\+[1-9](?:[ -]?\d){7,14}")
_LK_LOCAL_PHONE = re.compile(rb"07\d(?:[ -]?\d){7}")
_JWT = re.compile(rb"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*")

_ZERO, _NINE = 0x30, 0x39

# Key tokens that make a string or number leaf PII whatever its value looks like.
_KEY_CLASSES: dict[str, str] = {
    "email": "EMAIL", "mail": "EMAIL",
    "card": "CARD", "pan": "CARD",
    "cvv": "CVV", "cvc": "CVV", "cvn": "CVV",
    "nic": "NIC", "ssn": "NATIONAL_ID", "passport": "NATIONAL_ID",
    "phone": "PHONE", "mobile": "PHONE", "telephone": "PHONE", "msisdn": "PHONE",
    "token": "TOKEN", "jwt": "TOKEN", "bearer": "TOKEN", "apikey": "TOKEN",
    "password": "SECRET", "passwd": "SECRET", "pwd": "SECRET", "secret": "SECRET",
    "authorization": "SECRET", "cookie": "SECRET", "session": "SECRET",
    "address": "ADDRESS", "dob": "DOB", "birthdate": "DOB",
    "iban": "ACCOUNT",
}
# A trailing token that describes a property of the value rather than the value.
_NON_VALUE_SUFFIXES = {"count", "type", "brand", "length", "limit", "expiry", "status", "verified", "enabled", "valid", "required", "ttl"}
_KEY_SPLIT = re.compile(r"[^a-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def luhn_valid(buffer: Buffer, start: int, end: int) -> bool:
    """Luhn check over the digits in ``buffer[start:end]``, ignoring separators."""
    view = buffer
    total = digits = 0
    double = False
    for index in range(end - 1, start - 1, -1):
        byte = view[index]
        if _ZERO <= byte <= _NINE:
            value = byte - _ZERO
            if double:
                value = value * 2 - 9 if value > 4 else value * 2
            total += value
            digits += 1
            double = not double
    return 13 <= digits <= 19 and total % 10 == 0


def classify_value(buffer: Buffer, start: int, end: int) -> str | None:
    """PII class of the value in ``buffer[start:end]``, or ``None``."""
    length = end - start
    if length < 5:
        return None
    if _EMAIL.fullmatch(buffer, start, end):
        return "EMAIL"
    if _JWT.fullmatch(buffer, start, end):
        return "JWT"
    if _CARD_SHAPE.fullmatch(buffer, start, end) and luhn_valid(buffer, start, end):
        return "CARD"
    if _NIC_OLD.fullmatch(buffer, start, end) or _NIC_NEW.fullmatch(buffer, start, end):
        return "NIC"
    if _E164.fullmatch(buffer, start, end) or _LK_LOCAL_PHONE.fullmatch(buffer, start, end):
        return "PHONE"
    return None


def classify_key(key: str) -> str | None:
    """PII class implied by a JSON key name, or ``None``.

    ``card_number`` and ``customerEmail`` hit; ``card_type`` and ``token_count``
    describe a property of the value and do not.
    """
    tokens = [t for t in _KEY_SPLIT.split(_CAMEL.sub("_", key).lower()) if t]
    if not tokens or tokens[-1] in _NON_VALUE_SUFFIXES:
        return None
    for token in tokens:
        hit = _KEY_CLASSES.get(token) or _KEY_CLASSES.get(token.removesuffix("s"))
        if hit:
            return hit
    return None

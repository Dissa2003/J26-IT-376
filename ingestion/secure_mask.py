"""Structure-preserving PII masking in a mutable buffer (research doc, Sections 7.1.4-7.1.5).

CPython ``str`` objects are immutable and may be copied, so zeroing them is not
reliable. This module therefore works on a pre-allocated ``bytearray``:

1. A byte-level JSON scanner locates every leaf, and PII spans are overwritten in
   place before any ``str`` conversion of those spans.
2. The outgoing document is built from the overwritten buffer only.
3. ``SecureBufferPool.release`` zero-fills the buffer afterwards.

A masked leaf keeps its key, its JSON type and a length class (``[PII:CARD:16]``). A
non-PII string is preserved verbatim, so injection syntax stays visible downstream.
If a value under a PII key contains attack syntax, only its alphanumeric literals
are masked and the syntax and SQL/script keywords stay, for the same reason.
"""

from __future__ import annotations

import ctypes
import json
import logging
import re
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

from .pii_validators import classify_key, classify_value

log = logging.getLogger("ingestion.secure_mask")

MAX_DEPTH = 64
MAX_NUMERIC_FIELDS = 64
_OVERWRITE = 0x2A  # "*"

_WS = frozenset(b" \t\r\n")
_STRING = re.compile(rb'"(?:[^"\\\x00-\x1f]|\\.)*"', re.DOTALL)
_NUMBER = re.compile(rb"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_ATTACK_SYNTAX = re.compile(rb"['\"<>;`]|--|/\*|\bor\b.*=|\bunion\b", re.IGNORECASE)
# Escape sequences come first: masking inside one would make the document invalid JSON.
_LITERAL_RUN = re.compile(rb"\\u[0-9a-fA-F]{4}|\\.|[A-Za-z0-9_@.+-]+", re.DOTALL)
_KEPT_KEYWORDS = frozenset({
    b"or", b"and", b"not", b"union", b"select", b"from", b"where", b"insert", b"update", b"delete",
    b"drop", b"table", b"script", b"alert", b"onerror", b"onload", b"null", b"exec", b"javascript",
})


class MalformedBodyError(ValueError):
    """The body is not one well-formed JSON document (or nests too deeply)."""


@dataclass
class MaskedLeaf:
    json_path: str
    pii_class: str
    length: int


@dataclass
class MaskResult:
    masked_json: bytes
    masked: list[MaskedLeaf] = field(default_factory=list)
    node_count: int = 0
    max_depth: int = 0
    array_count: int = 0
    retained_nodes: int = 0
    numeric_fields: dict[str, float] = field(default_factory=dict)

    @property
    def srr(self) -> float:
        return self.retained_nodes / self.node_count if self.node_count else 1.0


class _Scanner:
    """Recursive-descent scan of one JSON document held in ``buffer[:length]``."""

    def __init__(self, buffer: bytearray, length: int) -> None:
        self.buffer = buffer
        self.end = length
        self.pos = 0
        self.result = MaskResult(masked_json=b"")
        # (start, end, replacement) spans, in document order.
        self.replacements: list[tuple[int, int, bytes]] = []

    def run(self) -> MaskResult:
        self._skip_ws()
        self._value("$", None, 1)
        self._skip_ws()
        if self.pos != self.end:
            raise MalformedBodyError("trailing data after the JSON document")
        out = bytearray()
        cursor = 0
        for start, end, replacement in self.replacements:
            out += self.buffer[cursor:start]
            out += replacement
            cursor = end
        out += self.buffer[cursor:self.end]
        self.result.masked_json = bytes(out)
        return self.result

    def _skip_ws(self) -> None:
        buffer, end, pos = self.buffer, self.end, self.pos
        while pos < end and buffer[pos] in _WS:
            pos += 1
        self.pos = pos

    def _peek(self) -> int:
        if self.pos >= self.end:
            raise MalformedBodyError("unexpected end of body")
        return self.buffer[self.pos]

    def _value(self, path: str, key: str | None, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise MalformedBodyError(f"nesting deeper than {MAX_DEPTH}")
        result = self.result
        result.node_count += 1
        result.retained_nodes += 1
        result.max_depth = max(result.max_depth, depth)
        byte = self._peek()
        if byte == 0x7B:
            self._object(path, depth)
        elif byte == 0x5B:
            result.array_count += 1
            self._array(path, key, depth)
        elif byte == 0x22:
            self._string_leaf(path, key)
        elif byte == 0x2D or 0x30 <= byte <= 0x39:
            self._number_leaf(path, key)
        else:
            for literal in (b"true", b"false", b"null"):
                if self.buffer.startswith(literal, self.pos) and self.pos + len(literal) <= self.end:
                    self.pos += len(literal)
                    return
            raise MalformedBodyError("invalid JSON value")

    def _object(self, path: str, depth: int) -> None:
        self.pos += 1
        self._skip_ws()
        if self._peek() == 0x7D:
            self.pos += 1
            return
        seen: set[str] = set()
        while True:
            self._skip_ws()
            if self._peek() != 0x22:
                raise MalformedBodyError("object key must be a string")
            match = _STRING.match(self.buffer, self.pos, self.end)
            if match is None:
                raise MalformedBodyError("unterminated string")
            key = json.loads(self.buffer[match.start():match.end()].decode("utf-8", "replace"))
            # Two parsers can disagree on which duplicate wins, which would let a
            # request show one value to the rules and another to the application.
            if key in seen:
                raise MalformedBodyError("duplicate object key")
            seen.add(key)
            self.pos = match.end()
            self._skip_ws()
            if self._peek() != 0x3A:
                raise MalformedBodyError("expected ':' after object key")
            self.pos += 1
            self._skip_ws()
            self._value(f"{path}.{key}", key, depth + 1)
            self._skip_ws()
            byte = self._peek()
            self.pos += 1
            if byte == 0x7D:
                return
            if byte != 0x2C:
                raise MalformedBodyError("expected ',' or '}' in object")

    def _array(self, path: str, key: str | None, depth: int) -> None:
        self.pos += 1
        self._skip_ws()
        if self._peek() == 0x5D:
            self.pos += 1
            return
        index = 0
        while True:
            self._skip_ws()
            # An element inherits its array's key: "cards": ["4111..."] is still a card.
            self._value(f"{path}[{index}]", key, depth + 1)
            index += 1
            self._skip_ws()
            byte = self._peek()
            self.pos += 1
            if byte == 0x5D:
                return
            if byte != 0x2C:
                raise MalformedBodyError("expected ',' or ']' in array")

    def _string_leaf(self, path: str, key: str | None) -> None:
        match = _STRING.match(self.buffer, self.pos, self.end)
        if match is None:
            raise MalformedBodyError("unterminated string")
        start, end = match.start() + 1, match.end() - 1
        self.pos = match.end()
        if start == end:
            return
        key_class = classify_key(key) if key else None
        has_escape = self.buffer.find(b"\\", start, end) >= 0
        pii_class = classify_value(self.buffer, start, end) if not has_escape else self._classify_escaped(start, end)
        length = end - start
        if key_class and _ATTACK_SYNTAX.search(self.buffer, start, end):
            self._mask_literals_only(path, key_class, start, end)
            return
        pii_class = pii_class or key_class
        if pii_class is None:
            return
        self._overwrite(start, end)
        self.replacements.append((start, end, f"[PII:{pii_class}:{length}]".encode()))
        self.result.masked.append(MaskedLeaf(path, pii_class, length))

    def _classify_escaped(self, start: int, end: int) -> str | None:
        """Escapes such as \\u0040 must not hide PII from the validators."""
        temporary = bytearray(self.buffer[start - 1:end + 1])
        try:
            decoded = json.loads(temporary.decode("utf-8", "replace"))
            plain = bytearray(decoded.encode("utf-8", "replace"))
            found = classify_value(plain, 0, len(plain))
            plain[:] = bytes(len(plain))
            return found
        except ValueError:
            return None
        finally:
            temporary[:] = bytes(len(temporary))

    def _mask_literals_only(self, path: str, pii_class: str, start: int, end: int) -> None:
        masked_any = False
        pieces = bytearray()
        cursor = start
        for run in _LITERAL_RUN.finditer(self.buffer, start, end):
            literal = bytes(run.group())
            # A \\uXXXX escape is a literal character (it may be part of a name); \\" and
            # the like are syntax and stay.
            is_escape = literal.startswith(b"\\")
            if literal.lower() in _KEPT_KEYWORDS or (is_escape and not literal.startswith(b"\\u")):
                continue
            pieces += self.buffer[cursor:run.start()]
            pieces += b"X" * (1 if is_escape else run.end() - run.start())
            cursor = run.end()
            masked_any = True
        pieces += self.buffer[cursor:end]
        self._overwrite(start, end)
        self.replacements.append((start, end, bytes(pieces)))
        pieces[:] = bytes(len(pieces))
        if masked_any:
            self.result.masked.append(MaskedLeaf(path, pii_class, end - start))

    def _number_leaf(self, path: str, key: str | None) -> None:
        match = _NUMBER.match(self.buffer, self.pos, self.end)
        if match is None:
            raise MalformedBodyError("invalid number")
        start, end = match.span()
        self.pos = end
        key_class = classify_key(key) if key else None
        value_class = classify_value(self.buffer, start, end)
        pii_class = value_class or key_class
        if pii_class is not None:
            # 0 keeps the leaf's JSON type; the masked list carries class and length.
            self._overwrite(start, end)
            self.replacements.append((start, end, b"0"))
            self.result.masked.append(MaskedLeaf(path, pii_class, end - start))
            return
        fields = self.result.numeric_fields
        if len(fields) < MAX_NUMERIC_FIELDS:
            name = path[2:] if path.startswith("$.") else path
            fields[name] = float(self.buffer[start:end].decode("ascii"))

    def _overwrite(self, start: int, end: int) -> None:
        self.buffer[start:end] = bytes((_OVERWRITE,)) * (end - start)


def mask_json_in_place(buffer: bytearray, length: int) -> MaskResult:
    """Mask the JSON document in ``buffer[:length]``; raises :class:`MalformedBodyError`."""
    return _Scanner(buffer, length).run()


def naive_str_mask(body: bytes) -> dict[str, Any]:
    """The approach this module replaces: decode to ``str`` first, then mask a copy.

    Kept only as the comparison arm of experiment E6.
    """

    def visit(value: Any, key: str | None) -> Any:
        if isinstance(value, dict):
            return {k: visit(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [visit(v, key) for v in value]
        if isinstance(value, str):
            raw = bytearray(value.encode("utf-8", "replace"))
            pii_class = classify_value(raw, 0, len(raw)) or (classify_key(key) if key else None)
            return f"[PII:{pii_class}:{len(raw)}]" if pii_class else value
        return value

    return visit(json.loads(body.decode("utf-8")), None)


def _reserve_lockable_memory(total_bytes: int) -> None:
    """Windows limits locked pages to the working-set minimum, so raise it first."""
    if sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        minimum = total_bytes + 64 * 1024 * 1024
        kernel32.SetProcessWorkingSetSize(kernel32.GetCurrentProcess(), minimum, minimum * 2)
    except (OSError, AttributeError, ValueError) as exc:
        log.debug("Could not raise the working-set limit: %s", exc)


def _lock_memory(buffer: bytearray) -> bool:
    """Best effort: keep the buffer out of swap. A failure is logged, not fatal."""
    try:
        address = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
        if sys.platform == "win32":
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            return bool(kernel32.VirtualLock(ctypes.c_void_p(address), len(buffer)))
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        return libc.mlock(ctypes.c_void_p(address), len(buffer)) == 0
    except (OSError, AttributeError, ValueError, TypeError) as exc:
        log.debug("Memory locking unavailable: %s", exc)
        return False


class PayloadTooLarge(ValueError):
    """The body is larger than a pool slot (``s_max``); HTTP 413 by policy."""


class BufferPoolExhausted(RuntimeError):
    """No free slot; the caller treats this like eviction: no override."""


class SecureBufferPool:
    """Fixed pool of pre-allocated request buffers, zero-filled on release."""

    def __init__(self, slots: int = 128, slot_bytes: int = 262_144, lock_memory: bool = True) -> None:
        if slots < 1 or slot_bytes < 1:
            raise ValueError("slots and slot_bytes must be positive")
        self.slot_bytes = slot_bytes
        self._buffers = [bytearray(slot_bytes) for _ in range(slots)]
        self._free = list(range(slots))
        self._lock = threading.Lock()
        self.locked_slots = 0
        if lock_memory:
            _reserve_lockable_memory(slots * slot_bytes)
            self.locked_slots = sum(_lock_memory(b) for b in self._buffers)

    def acquire(self) -> tuple[int, bytearray]:
        with self._lock:
            if not self._free:
                raise BufferPoolExhausted("secure buffer pool exhausted")
            index = self._free.pop()
        return index, self._buffers[index]

    def load(self, body: bytes | bytearray | memoryview) -> tuple[int, bytearray, int]:
        length = len(body)
        if length > self.slot_bytes:
            raise PayloadTooLarge(f"body of {length} bytes exceeds {self.slot_bytes}")
        index, buffer = self.acquire()
        buffer[:length] = body
        return index, buffer, length

    def release(self, index: int, length: int | None = None) -> None:
        secure_wipe(self._buffers[index], length)
        with self._lock:
            self._free.append(index)


def secure_wipe(buffer: bytearray, length: int | None = None) -> None:
    """Overwrite a buffer with zeros, in place."""
    count = len(buffer) if length is None else length
    buffer[:count] = bytes(count)

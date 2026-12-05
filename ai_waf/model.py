"""Two stand-in models over request features (research doc, Section 11, internal validity).

Results are reported with two different models so they do not rest on the shape of one.
Both see the raw request, as an AI-WAF would, and aggregate traffic per endpoint, which is
what makes them react to a legitimate surge: the training data contains floods but no
legitimate surges, so high aggregate rate is learned as hostile. That is the false-positive
behaviour the research doc describes, not something added by hand.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote_plus

import numpy as np

WEIGHTS_FILE = Path(__file__).with_name("weights.json")

_SIGNATURES = (
    re.compile(r"\bunion\b\s+(all\s+)?\bselect\b", re.I),
    re.compile(r"['\"]\s*(or|and)\s+['\"]?\w+['\"]?\s*=", re.I),
    re.compile(r";\s*(drop|truncate|alter|delete|insert|update)\b", re.I),
    re.compile(r"<\s*script\b|\bon(error|load|click)\s*=|javascript\s*:", re.I),
    re.compile(r"\.\./|%2e%2e|/etc/passwd", re.I),
    re.compile(r"\bselect\b.+\bfrom\b|\bwaitfor\b|\bsleep\s*\(|\bexec\b", re.I),
)
_METACHARACTERS = re.compile(r"['\"<>;()=%`|&$\\]")

FEATURES = (
    "log_endpoint_rate",
    "log_principal_rate",
    "log_body_bytes",
    "signature_hits",
    "metachar_ratio",
    "path_depth",
    "max_digit_run",
    "is_write",
    "anonymous",
)


def extract_features(
    method: str, path: str, body: bytes, endpoint_rate: float, principal_rate: float, anonymous: bool
) -> np.ndarray:
    raw_query = path.split("?", 1)[1] if "?" in path else ""
    text = (unquote_plus(raw_query) + " " + body[:4096].decode("utf-8", "replace")).strip()
    hits = sum(1 for pattern in _SIGNATURES if pattern.search(text))
    metachar = len(_METACHARACTERS.findall(text)) / max(len(text), 1)
    longest_digits = max((len(run) for run in re.findall(r"\d+", text)), default=0)
    return np.array([
        math.log1p(endpoint_rate),
        math.log1p(principal_rate),
        math.log1p(len(body)),
        float(hits),
        metachar,
        float(path.split("?", 1)[0].count("/")),
        min(longest_digits, 32) / 32.0,
        1.0 if method in ("POST", "PUT", "PATCH", "DELETE") else 0.0,
        1.0 if anonymous else 0.0,
    ])


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def apply(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class LogisticModel:
    name = "logistic"

    def __init__(self, weights: np.ndarray, bias: float) -> None:
        self.weights, self.bias = weights, bias

    def predict(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(x @ self.weights + self.bias)

    def to_json(self) -> dict:
        return {"type": self.name, "weights": self.weights.tolist(), "bias": self.bias}

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, epochs: int = 400, lr: float = 0.5, seed: int = 376) -> "LogisticModel":
        weights = np.random.default_rng(seed).normal(0, 0.01, x.shape[1])
        bias = 0.0
        for _ in range(epochs):
            error = _sigmoid(x @ weights + bias) - y
            weights -= lr * (x.T @ error / len(y) + 1e-4 * weights)
            bias -= lr * float(error.mean())
        return cls(weights, bias)


class MLPModel:
    name = "mlp"

    def __init__(self, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: float) -> None:
        self.w1, self.b1, self.w2, self.b2 = w1, b1, w2, b2

    def predict(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(np.tanh(x @ self.w1 + self.b1) @ self.w2 + self.b2)

    def to_json(self) -> dict:
        return {"type": self.name, "w1": self.w1.tolist(), "b1": self.b1.tolist(), "w2": self.w2.tolist(), "b2": self.b2}

    @classmethod
    def fit(
        cls, x: np.ndarray, y: np.ndarray, hidden: int = 16, epochs: int = 800, lr: float = 0.3, seed: int = 376
    ) -> "MLPModel":
        rng = np.random.default_rng(seed)
        w1 = rng.normal(0, 0.3, (x.shape[1], hidden))
        b1 = np.zeros(hidden)
        w2 = rng.normal(0, 0.3, hidden)
        b2 = 0.0
        for _ in range(epochs):
            h = np.tanh(x @ w1 + b1)
            error = _sigmoid(h @ w2 + b2) - y
            dh = (error[:, None] * w2) * (1 - h**2)
            w1 -= lr * (x.T @ dh / len(y) + 1e-4 * w1)
            b1 -= lr * dh.mean(axis=0)
            w2 -= lr * (h.T @ error / len(y) + 1e-4 * w2)
            b2 -= lr * float(error.mean())
        return cls(w1, b1, w2, b2)


def model_from_json(data: dict):
    if data["type"] == "logistic":
        return LogisticModel(np.array(data["weights"]), data["bias"])
    return MLPModel(np.array(data["w1"]), np.array(data["b1"]), np.array(data["w2"]), data["b2"])


class _RateCounter:
    """Sliding one-second counters, LRU-bounded so invented keys cannot grow memory."""

    def __init__(self, max_keys: int = 65_536) -> None:
        self.max_keys = max_keys
        self._counts: OrderedDict[str, tuple[list[int], list[int]]] = OrderedDict()
        self._lock = threading.Lock()

    def hit(self, key: str) -> int:
        epoch = time.monotonic_ns() // 100_000_000
        slot = epoch % 10
        with self._lock:
            entry = self._counts.get(key)
            if entry is None:
                entry = ([0] * 10, [-1] * 10)
                self._counts[key] = entry
                if len(self._counts) > self.max_keys:
                    self._counts.popitem(last=False)
            else:
                self._counts.move_to_end(key)
            counts, epochs = entry
            if epochs[slot] != epoch:
                epochs[slot], counts[slot] = epoch, 0
            counts[slot] += 1
            return sum(c for c, e in zip(counts, epochs) if epoch - e < 10)


class StandInWaf:
    """Scores requests and keeps the aggregate counters the model reacts to."""

    def __init__(self, model, standardizer: Standardizer) -> None:
        self.model = model
        self.standardizer = standardizer
        self.rates = _RateCounter()
        self._simulated_load: dict[str, float] = {}

    @classmethod
    def load(cls, name: str = "logistic", path: Path = WEIGHTS_FILE) -> "StandInWaf":
        data = json.loads(path.read_text(encoding="utf-8"))
        standardizer = Standardizer(np.array(data["mean"]), np.array(data["std"]))
        return cls(model_from_json(data["models"][name]), standardizer)

    def simulate_load(self, path: str, rps: float) -> None:
        """Demonstration only: pretend this endpoint receives ``rps`` in aggregate."""
        self._simulated_load[path] = rps

    def score(self, method: str, path: str, body: bytes, principal: str | None) -> float:
        route = path.split("?", 1)[0]
        endpoint_rate = self.rates.hit(f"e:{route}") + self._simulated_load.get(route, 0.0)
        principal_rate = self.rates.hit(f"p:{principal or 'anonymous'}")
        return self.score_features(method, path, body, endpoint_rate, principal_rate, principal is None)

    def score_features(
        self, method: str, path: str, body: bytes, endpoint_rate: float, principal_rate: float, anonymous: bool
    ) -> float:
        features = extract_features(method, path, body, endpoint_rate, principal_rate, anonymous)
        return float(self.model.predict(self.standardizer.apply(features)[None, :])[0])

"""Experiments E1-E9 and the C3 evaluation (research doc, Section 9.4).

``python -m benchmarks.experiments [e1 e2 ...] [--runs 5] [--out docs/results]``

Each experiment writes ``docs/results/<id>.json``; ``benchmarks/report.py`` turns those
into a report. Numbers come only from running this code, on this machine.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import parse_qsl

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_waf.model import StandInWaf  # noqa: E402
from benchmarks import workloads as w  # noqa: E402
from benchmarks.stats import bootstrap_ci, environment, mann_whitney_u, open_loop, percentiles, summarize_runs  # noqa: E402
from engine.circuit_breaker import HybridCircuitBreaker  # noqa: E402
from engine.verifier import RuntimeLTLVerifier  # noqa: E402
from ingestion.context_v2 import CaptureRequest, ContextPipelineV2  # noqa: E402
from ingestion.pii_validators import classify_key, classify_value  # noqa: E402
from ingestion.secure_mask import MalformedBodyError, SecureBufferPool, mask_json_in_place  # noqa: E402
from ingestion.twde import Entry, FIFOBuffer, LRUBuffer, RandomBuffer, TWDEBuffer  # noqa: E402
from ingestion.unified_context_proto import from_protobuf, to_protobuf  # noqa: E402
from shared_contracts.alignment import request_tokens  # noqa: E402
from shared_contracts.rule_bundle import BundleChecker  # noqa: E402
from shared_contracts.unified_context import Structure, UnifiedContext  # noqa: E402
from src.policy_verifier.lark_parser import parse_rules  # noqa: E402
from src.policy_verifier.rule_store import VersionedRuleCache  # noqa: E402
from src.policy_verifier.run_dsl_evaluation import round_trip, scaling, seeded_conflicts  # noqa: E402
from tokenization_ai.alignment import AlignmentService  # noqa: E402
from tokenization_ai.grounding import ground_context  # noqa: E402
from transverify.inprocess import Stack, build_stack, repository_rules  # noqa: E402

try:
    import orjson
except ImportError:
    orjson = None

CHECKOUT = w.CHECKOUT
DOC_THETA = 0.8


# --- E1 --------------------------------------------------------------------------


def _payload(target_bytes: int, rng: random.Random) -> dict:
    rows = []
    size = 0
    while size < target_bytes:
        row = {
            "sku": f"SKU-{rng.randint(1, 99999)}", "qty": rng.randint(1, 9),
            "price": round(rng.uniform(1, 500), 2), "active": rng.random() < 0.5, "note": "synthetic item",
        }
        rows.append(row)
        size += 70
    return {"order_id": rng.randint(1, 10**9), "items": rows, "currency": "LKR"}


def e1(runs: int) -> dict:
    """Decode time of the context payload: json, orjson (if available) and Protobuf."""
    from google.protobuf import json_format
    from google.protobuf.struct_pb2 import Struct

    rng = random.Random(376)
    results = {}
    for target in (1_024, 16_384, 262_144, 1_048_576):
        document = _payload(target, rng)
        as_json = json.dumps(document).encode()
        message = Struct()
        json_format.ParseDict(document, message)
        as_proto = message.SerializeToString()
        repetitions = max(5, min(2000, 4_000_000 // len(as_json)))
        arms = {
            "json": lambda: json.loads(as_json),
            "protobuf_struct": lambda: Struct.FromString(as_proto),
        }
        if orjson is not None:
            arms["orjson"] = lambda: orjson.loads(as_json)
        entry = {"json_bytes": len(as_json), "protobuf_bytes": len(as_proto), "arms": {}}
        for name, call in arms.items():
            samples = []
            for _ in range(runs):
                run = []
                for _ in range(repetitions):
                    t = time.perf_counter_ns()
                    call()
                    run.append((time.perf_counter_ns() - t) / 1000)
                samples.append(run)
            entry["arms"][name] = summarize_runs(samples)
        results[str(target)] = entry

    # The typed record the pipeline really ships (no Struct: fixed typed fields).
    pipeline = ContextPipelineV2(fusion_window_ms=0.1, pool=SecureBufferPool(8, lock_memory=False), drain=False)
    context = pipeline.capture(CaptureRequest("POST", CHECKOUT, w.legit_surge(rng).body, claims={"sub": "a", "role": "b"}, auth_valid=True)).context
    wire = to_protobuf(context)
    as_json = context.model_dump_json().encode()
    typed = {"protobuf_bytes": len(wire), "json_bytes": len(as_json), "decode_us": {}}
    for name, call in (
        ("protobuf_typed", lambda: from_protobuf(wire)),
        ("pydantic_json", lambda: UnifiedContext.model_validate_json(as_json)),
    ):
        samples = []
        for _ in range(runs):
            run = []
            for _ in range(2000):
                t = time.perf_counter_ns()
                call()
                run.append((time.perf_counter_ns() - t) / 1000)
            samples.append(run)
        typed["decode_us"][name] = summarize_runs(samples)
    return {
        "unit": "microseconds to decode",
        "orjson_available": orjson is not None,
        "perf_stat": "CPU cycles (perf stat) not measured: Linux tool, this machine runs Windows",
        "generic_document": results,
        "typed_context_record": typed,
    }


# --- E2 --------------------------------------------------------------------------


def e2(runs: int, duration: float = 10.0) -> dict:
    """Per-stage C1 latency under constant-arrival load, in process (no HTTP)."""
    rng = random.Random(376)
    bodies = [w.legit_surge(rng).body for _ in range(64)]
    results = {}
    for rate in (500, 1000, 2000, 5000):
        stage_runs: dict[str, list[list[float]]] = {}
        achieved, errors = [], 0
        for run in range(runs):
            pipeline = ContextPipelineV2(fusion_window_ms=2.0, pool=SecureBufferPool(128, lock_memory=False))
            stage_samples: dict[str, list[float]] = {}
            lock = threading.Lock()

            def call(index: int) -> None:
                event_id = pipeline.new_event_id()
                pipeline.deliver_score(event_id, 0.5)  # score already joined: measures the stages only
                result = pipeline.capture(CaptureRequest(
                    "POST", CHECKOUT, bodies[index % len(bodies)],
                    claims={"sub": f"p{index % 200}", "role": "r"}, auth_valid=True, event_id=event_id,
                ))
                with lock:
                    for stage, value in result.timings_ns.items():
                        stage_samples.setdefault(stage, []).append(value / 1e6)

            outcome = open_loop(call, rate, duration, warmup=2.0, jitter_seed=run)
            achieved.append(outcome["achieved_rps"])
            errors += outcome["errors"]
            for stage, values in stage_samples.items():
                stage_runs.setdefault(stage, []).append(values)
            stage_runs.setdefault("open_loop_total", []).append(outcome["latencies_ms"])
        results[str(rate)] = {
            "achieved_rps_mean": float(np.mean(achieved)),
            "errors": errors,
            "stages_ms": {stage: summarize_runs(values) for stage, values in stage_runs.items()},
        }
    return {
        "unit": "milliseconds",
        "implementation": "pure Python reference; no native hot path available on this machine",
        "budgets_ms_p99": {"capture": 0.10, "parse_mask": 0.40, "rate_features": 0.10, "serialize_publish": 0.30, "total_excl_wait": 1.0},
        "rates": results,
    }


# --- E3 --------------------------------------------------------------------------


def _measure_http_score_latency(samples: int = 400) -> list[float]:
    """Round trip to a real stand-in AI-WAF service over local HTTP (the AI channel)."""
    import httpx

    port = 8905
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "ai_waf.app:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                if client.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.2)
        body = w.legit_surge(random.Random(1)).body
        headers = {"x-waf-method": "POST", "x-waf-path": CHECKOUT}
        times = []
        for index in range(samples + 50):
            t = time.perf_counter()
            client.post("/v1/score", content=body, headers=headers).raise_for_status()
            if index >= 50:
                times.append((time.perf_counter() - t) * 1000)
            time.sleep(0.002)
        return times
    finally:
        process.terminate()
        process.wait(timeout=10)


def e3(runs: int, per_run: int = 1500) -> dict:
    """Fusion success as a function of the window T, for measured score arrival distributions."""
    waf = StandInWaf.load("logistic")
    rng = random.Random(376)
    body = w.legit_surge(rng).body

    in_process = []
    for _ in range(600):
        t = time.perf_counter()
        waf.score("POST", CHECKOUT, body, "p")
        in_process.append((time.perf_counter() - t) * 1000)
    over_http = _measure_http_score_latency()

    results: dict[str, dict] = {}
    for label, distribution in (("in_process", in_process), ("over_http", over_http)):
        windows: dict[str, dict] = {}
        for window in (0.5, 1, 2, 5, 25, 50):
            rates, late_counts = [], []
            for run in range(runs):
                sample = np.random.default_rng(run).choice(distribution, per_run)
                pipeline = ContextPipelineV2(fusion_window_ms=window, pool=SecureBufferPool(8, lock_memory=False))
                pending = []
                for delay in sample:
                    event_id = pipeline.new_event_id()
                    slot = pipeline.correlator.open(event_id)
                    started = time.monotonic_ns()
                    # The window closes at T; the score arrives after the measured delay.
                    if delay * 1e6 <= pipeline.correlator.window_ns:
                        pipeline.deliver_score(event_id, 0.5)
                    pipeline.correlator.await_score_nowait = None
                    status, _ = _close_without_waiting(pipeline.correlator, slot, started)
                    if delay * 1e6 > pipeline.correlator.window_ns:
                        pending.append(pipeline.deliver_score(event_id, 0.5))
                rates.append(pipeline.correlator.fusion_success_rate())
                late_counts.append(pipeline.correlator.late)
            low, high = bootstrap_ci(rates)
            windows[str(window)] = {
                "fusion_success_rate": float(np.mean(rates)),
                "ci95_low": low, "ci95_high": high,
                "late_scores_mean": float(np.mean(late_counts)),
            }
        results[label] = {"score_arrival_ms": percentiles(distribution), "windows_ms": windows}
    return {"distributions": results, "per_run": per_run, "doc_default_window_ms": 2}


def _close_without_waiting(correlator, slot, started_ns):
    saved, correlator.window_ns = correlator.window_ns, 0
    try:
        return correlator.await_score(slot, started_ns)
    finally:
        correlator.window_ns = saved


# --- E4 --------------------------------------------------------------------------


def _overload_trace(count: int, seed: int) -> list[tuple[float, int, str]]:
    """Scores and sizes with a realistic mix: most traffic is benign and few entries are threats."""
    rng = random.Random(seed)
    trace = []
    for _ in range(count):
        roll = rng.random()
        if roll < 0.08:
            score = rng.uniform(0.8, 1.0)
        elif roll < 0.18:
            score = rng.uniform(0.4, 0.8)
        else:
            score = rng.uniform(0.0, 0.4)
        trace.append((score, int(rng.lognormvariate(7.5, 1.2)) % 65_536, f"k{rng.randint(1, 500)}"))
    return trace


def _simulate(buffer, trace, overload: float, service_rps: float = 1000.0) -> dict[str, float]:
    arrival_rps = service_rps * overload
    served = 0.0
    now = 0.0
    high_total = sum(1 for score, _, _ in trace if score >= DOC_THETA)
    for index, (score, size, key) in enumerate(trace):
        now = index / arrival_rps
        due = now * service_rps
        while served < due:
            if buffer.pop() is None:
                served = due
                break
            served += 1
        buffer.insert(Entry(key=key, score=score, arrival=now, size=size), now)
    metrics = buffer.metrics
    high_lost = metrics.evicted_high_threat + metrics.rejected_high_threat
    return {
        "high_threat_loss_rate": high_lost / high_total if high_total else 0.0,
        "overall_loss_rate": (metrics.evicted + metrics.rejected) / len(trace),
    }


def calibrate_twde(capacity: int = 256, count: int = 15_000) -> dict:
    """Grid search on the training split only, minimising high-threat loss at 3x overload."""
    best = None
    trace = _overload_trace(count, seed=1000)
    for alpha in (0.5, 0.6, 0.7, 0.8, 0.9):
        for beta in (0.05, 0.1, 0.2, 0.3):
            gamma = round(1 - alpha - beta, 3)
            if gamma < 0:
                continue
            for tau in (0.05, 0.1, 0.5):
                buffer = TWDEBuffer(capacity, alpha=alpha, beta=beta, gamma=gamma, tau=tau, seed=7)
                loss = _simulate(buffer, trace, 3.0)
                key = (loss["high_threat_loss_rate"], loss["overall_loss_rate"])
                if best is None or key < best[0]:
                    best = (key, {"alpha": alpha, "beta": beta, "gamma": gamma, "tau": tau})
    return best[1]


def e4(runs: int, capacity: int = 256, count: int = 30_000) -> dict:
    weights = calibrate_twde(capacity)
    factories = {
        "twde": lambda seed: TWDEBuffer(capacity, seed=seed, **weights),
        "fifo": lambda seed: FIFOBuffer(capacity, seed=seed),
        "lru": lambda seed: LRUBuffer(capacity, seed=seed),
        "random": lambda seed: RandomBuffer(capacity, seed=seed),
    }
    overloads: dict[str, dict] = {}
    for overload in (1.5, 3.0, 5.0):
        arms: dict[str, dict] = {}
        raw: dict[str, list[float]] = {}
        for name, factory in factories.items():
            high, overall = [], []
            for run in range(runs):
                outcome = _simulate(factory(run), _overload_trace(count, seed=run), overload)
                high.append(outcome["high_threat_loss_rate"])
                overall.append(outcome["overall_loss_rate"])
            raw[name] = high
            low_ci, high_ci = bootstrap_ci(high)
            arms[name] = {
                "high_threat_loss_rate": float(np.mean(high)),
                "ci95_low": low_ci, "ci95_high": high_ci,
                "overall_loss_rate": float(np.mean(overall)),
            }
        overloads[str(overload)] = {
            "arms": arms,
            "twde_vs_fifo": mann_whitney_u(raw["twde"], raw["fifo"]),
            "twde_vs_lru": mann_whitney_u(raw["twde"], raw["lru"]),
            "twde_vs_random": mann_whitney_u(raw["twde"], raw["random"]),
        }
    # Eviction cost of the reference implementation.
    buffer = TWDEBuffer(capacity, seed=1, **weights)
    trace = _overload_trace(5000, seed=99)
    for score, size, key in trace[:capacity]:
        buffer.insert(Entry(key=key, score=score, arrival=0.0, size=size), 0.0)
    costs = []
    for score, size, key in trace[capacity:]:
        t = time.perf_counter_ns()
        buffer.insert(Entry(key=key, score=score, arrival=0.0, size=size), 0.0)
        costs.append((time.perf_counter_ns() - t) / 1000)
    return {
        "calibrated_on_training_split": weights,
        "capacity": capacity,
        "arrivals_per_run": count,
        "note": "With runs=5 the smallest possible two-sided Mann-Whitney p is about 0.012 (normal approximation).",
        "overloads": overloads,
        "insert_when_full_us_python_reference": percentiles(costs),
    }


# --- E5 --------------------------------------------------------------------------


_KEYS = ("note", "city", "product", "comment", "reference", "status", "name_of_item", "sku")
_WORDS = ("blue", "large", "express", "standard", "ORD-20261022-901", "A-55", "gift wrap", "O'Brien", "Colombo", "ref 12", "99 items")


def _luhn_complete(prefix: str) -> str:
    total = 0
    for index, char in enumerate(reversed(prefix)):
        digit = int(char)
        if index % 2 == 0:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return prefix + str((10 - total % 10) % 10)


def _pii_value(rng: random.Random) -> tuple[str, str]:
    kind = rng.choice(("EMAIL", "CARD", "NIC_OLD", "NIC_NEW", "PHONE", "JWT"))
    if kind == "EMAIL":
        return f"{rng.choice(('kamal', 'nimal', 'a.b', 'user+tag'))}{rng.randint(1, 999)}@{rng.choice(('example.lk', 'mail.example.com'))}", kind
    if kind == "CARD":
        number = _luhn_complete(rng.choice(("4", "51", "37")) + "".join(rng.choice("0123456789") for _ in range(13)))
        return (" ".join(number[i:i + 4] for i in range(0, len(number), 4)) if rng.random() < 0.3 else number), kind
    if kind == "NIC_OLD":
        return f"{rng.randint(10, 99)}{rng.randint(1, 365):03d}{rng.randint(1000, 9999)}{rng.choice('VX')}", kind
    if kind == "NIC_NEW":
        return f"{rng.randint(1950, 2006)}{rng.randint(1, 365):03d}{rng.randint(10000, 99999)}", kind
    if kind == "PHONE":
        return rng.choice(("+9477", "+9471", "077", "+1415")) + "".join(rng.choice("0123456789") for _ in range(7)), kind
    head = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').rstrip(b"=").decode()
    body = base64.urlsafe_b64encode(json.dumps({"sub": rng.randint(1, 999)}).encode()).rstrip(b"=").decode()
    return f"{head}.{body}.{rng.randbytes(16).hex()}", kind


def _pii_document(rng: random.Random, depth: int = 0) -> tuple[dict, list[tuple[str, str]]]:
    """A nested document plus the labels: (json path, value) of each PII leaf."""
    document: dict = {}
    labels: list[tuple[str, str]] = []

    def leaf(path: str):
        if rng.random() < 0.35:
            value, _ = _pii_value(rng)
            labels.append((path, value))
            return value
        return rng.choice((rng.choice(_WORDS), rng.randint(0, 9999), round(rng.uniform(0, 999), 2), True))

    for index in range(rng.randint(3, 7)):
        # Unrevealing key names, so detection rests on the value validators.
        key = f"{rng.choice(_KEYS)}_{index}"
        roll = rng.random()
        if roll < 0.2 and depth < 3:
            document[key], nested = _pii_document(rng, depth + 1)
            labels.extend((f"{key}.{path}", value) for path, value in nested)
        elif roll < 0.3:
            count = rng.randint(1, 3)
            items = []
            for position in range(count):
                items.append(leaf(f"{key}[{position}]"))
            document[key] = items
        else:
            document[key] = leaf(key)
    return document, labels


def _walk(value, path="$"):
    yield path, value
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _walk(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk(item, f"{path}[{index}]")


def _json_type(value) -> str:
    return type(value).__name__


class HashedInjectionDetector:
    """A fixed char-trigram logistic detector: its parameters are frozen on original text."""

    def __init__(self, buckets: int = 4096) -> None:
        self.buckets = buckets
        self.weights = np.zeros(buckets)
        self.bias = 0.0

    def features(self, text: str) -> np.ndarray:
        x = np.zeros(self.buckets)
        lowered = text.lower()[:2048]
        for index in range(len(lowered) - 2):
            x[hash(lowered[index:index + 3]) % self.buckets] += 1
        norm = np.linalg.norm(x)
        return x / norm if norm else x

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 120, lr: float = 2.0) -> "HashedInjectionDetector":
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-(x @ self.weights + self.bias)))
            self.weights -= lr * (x.T @ (p - y) / len(y))
            self.bias -= lr * float((p - y).mean())
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weights + self.bias >= 0


def _f1(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    tp = int((predicted & truth).sum())
    fp = int((predicted & ~truth).sum())
    fn = int((~predicted & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def _csic_as_json(method: str, target: str, body: bytes) -> dict:
    query = target.split("?", 1)[1] if "?" in target else ""
    params = dict(parse_qsl(query, keep_blank_values=True, encoding="latin-1"))
    params.update(dict(parse_qsl(body.decode("latin-1"), keep_blank_values=True, encoding="latin-1")))
    return {"route": target.split("?", 1)[0], "method": method, "params": params}


def _text_of(document: dict) -> str:
    return " ".join(str(value) for value in (document.get("route"), *document.get("params", {}).keys(), *document.get("params", {}).values()))


def e5(runs: int) -> dict:
    # PII detection on the labelled synthetic corpus.
    runs_out = []
    for run in range(runs):
        rng = random.Random(run + 500)
        tp = fp = fn = 0
        srr_values = []
        preserved = preserved_total = 0
        for _ in range(2000):
            document, labels = _pii_document(rng)
            raw = json.dumps(document).encode()
            buffer = bytearray(raw)
            result = mask_json_in_place(buffer, len(raw))
            masked = json.loads(result.masked_json)
            original_nodes = dict(_walk(document))
            masked_nodes = dict(_walk(masked))
            label_paths = {f"$.{path}" for path, _ in labels}
            for path, value in original_nodes.items():
                if isinstance(value, (dict, list)):
                    continue
                changed = masked_nodes.get(path) != value
                if path in label_paths:
                    tp += changed
                    fn += not changed
                else:
                    fp += changed
                    preserved_total += 1
                    preserved += not changed
            same = sum(1 for path, value in original_nodes.items()
                       if path in masked_nodes and _json_type(masked_nodes[path]) == _json_type(value))
            srr_values.append(same / len(original_nodes))
        runs_out.append({
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "srr_mean": float(np.mean(srr_values)),
            "non_pii_preservation": preserved / preserved_total if preserved_total else 1.0,
            "tp": tp, "fp": fp, "fn": fn,
        })
    summary = {
        key: float(np.mean([r[key] for r in runs_out]))
        for key in ("precision", "recall", "srr_mean", "non_pii_preservation")
    }

    # Detection utility on real CSIC 2010 traffic.
    if not w.csic_available():
        return {"pii_corpus": summary, "csic": {"status": "dataset not fetched"}}
    normal = w.parse_csic(w.DATA_DIR / "csic2010" / "normalTrafficTraining.txt", limit=6000)
    attacks = w.parse_csic(w.DATA_DIR / "csic2010" / "anomalousTrafficTest.txt", limit=6000)
    rng = random.Random(376)
    rng.shuffle(normal)
    rng.shuffle(attacks)
    os.environ.setdefault("PYTHONHASHSEED", "0")

    def split(items):
        cut = len(items) // 2
        return items[:cut], items[cut:]

    train_n, test_n = split(normal)
    train_a, test_a = split(attacks)
    detector = HashedInjectionDetector()
    train_docs = [(_csic_as_json(*r), 0) for r in train_n] + [(_csic_as_json(*r), 1) for r in train_a]
    x_train = np.vstack([detector.features(_text_of(d)) for d, _ in train_docs])
    y_train = np.array([label for _, label in train_docs], dtype=float)
    detector.fit(x_train, y_train)

    test_docs = [(_csic_as_json(*r), False) for r in test_n] + [(_csic_as_json(*r), True) for r in test_a]
    original_text, masked_text, truth = [], [], []
    masked_leaves = failures = 0
    for document, label in test_docs:
        raw = json.dumps(document).encode()
        buffer = bytearray(raw)
        try:
            result = mask_json_in_place(buffer, len(raw))
        except MalformedBodyError:
            failures += 1
            continue
        masked_leaves += len(result.masked)
        original_text.append(_text_of(document))
        masked_text.append(_text_of(json.loads(result.masked_json)))
        truth.append(label)
    truth_array = np.array(truth)
    original = _f1(detector.predict(np.vstack([detector.features(t) for t in original_text])), truth_array)
    masked = _f1(detector.predict(np.vstack([detector.features(t) for t in masked_text])), truth_array)
    return {
        "pii_corpus": {**summary, "documents_per_run": 2000, "runs": runs_out},
        "csic": {
            "status": "real CSIC 2010 requests (query and form parameters as JSON)",
            "test_requests": len(truth),
            "detector": "fixed char-trigram logistic model, trained on the original text only",
            "f1_original": original,
            "f1_masked": masked,
            "delta_f1": original["f1"] - masked["f1"],
            "leaves_masked": masked_leaves,
            "mask_failures": failures,
        },
    }


# --- E6 --------------------------------------------------------------------------

E6_CHILD = r"""
import gc, json, sys, time
sys.path.insert(0, sys.argv[2])
arm = sys.argv[1]
from ingestion.secure_mask import SecureBufferPool, mask_json_in_place, naive_str_mask

raw = sys.stdin.buffer.raw
pool = SecureBufferPool(4, lock_memory=False)
count = int.from_bytes(raw.read(4), "big")
client = None
if arm == "http_layer":
    from fastapi.testclient import TestClient
    from ingestion.app import create_app
    from ingestion.broker import InMemoryBroker
    client = TestClient(create_app(broker=InMemoryBroker()))
for _ in range(count):
    size = int.from_bytes(raw.read(4), "big")
    index, buffer = pool.acquire()
    view = memoryview(buffer)[:size]
    got = 0
    while got < size:
        got += raw.readinto(view[got:])
    view.release()
    if arm == "naive_str":
        kept = naive_str_mask(bytes(buffer[:size]))
        pool.release(index, size)
        del kept
    elif arm == "http_layer":
        response = client.post(
            "/v2/capture", content=bytes(buffer[:size]),
            headers={"x-tv-method": "POST", "x-tv-path": "/orders", "x-tv-auth-valid": "false"},
        )
        assert response.status_code == 200
        pool.release(index, size)
    else:
        result = mask_json_in_place(buffer, size)
        document = json.loads(result.masked_json)
        pool.release(index, size)
        del document, result
gc.collect()
print("READY", flush=True)
time.sleep(120)
"""


def _windows_memory_scan(pid: int, needles: list[bytes]) -> dict[bytes, int]:
    from ctypes import wintypes

    class MBI(ctypes.Structure):
        _fields_ = [
            ("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p),
            ("AllocationProtect", wintypes.DWORD), ("PartitionId", wintypes.WORD),
            ("RegionSize", ctypes.c_size_t), ("State", wintypes.DWORD),
            ("Protect", wintypes.DWORD), ("Type", wintypes.DWORD),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.VirtualQueryEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.POINTER(MBI), ctypes.c_size_t]
    kernel32.VirtualQueryEx.restype = ctypes.c_size_t
    kernel32.ReadProcessMemory.argtypes = [
        wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
    ]
    handle = kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
    if not handle:
        raise OSError("cannot open the child process")
    found = dict.fromkeys(needles, 0)
    address = 0
    info = MBI()
    MEM_COMMIT, PAGE_NOACCESS, PAGE_GUARD = 0x1000, 0x01, 0x100
    scanned = 0
    try:
        while kernel32.VirtualQueryEx(handle, ctypes.c_void_p(address), ctypes.byref(info), ctypes.sizeof(info)):
            size = info.RegionSize
            base = info.BaseAddress or 0
            if info.State == MEM_COMMIT and not (info.Protect & (PAGE_NOACCESS | PAGE_GUARD)) and info.Protect:
                data = ctypes.create_string_buffer(size)
                read = ctypes.c_size_t(0)
                if kernel32.ReadProcessMemory(handle, ctypes.c_void_p(base), data, size, ctypes.byref(read)):
                    region = data.raw[: read.value]
                    scanned += len(region)
                    for needle in needles:
                        found[needle] += region.count(needle)
            address = base + size
            if address >= 0x7FFFFFFFFFFF:
                break
    finally:
        kernel32.CloseHandle(handle)
    found[b"__scanned_bytes__"] = scanned
    return found


def _linux_memory_scan(pid: int, needles: list[bytes]) -> dict[bytes, int]:
    found = dict.fromkeys(needles, 0)
    scanned = 0
    with open(f"/proc/{pid}/maps", encoding="ascii") as maps, open(f"/proc/{pid}/mem", "rb", 0) as memory:
        for line in maps:
            fields = line.split()
            if "r" not in fields[1]:
                continue
            start, end = (int(x, 16) for x in fields[0].split("-"))
            try:
                memory.seek(start)
                region = memory.read(end - start)
            except (OSError, ValueError):
                continue
            scanned += len(region)
            for needle in needles:
                found[needle] += region.count(needle)
    found[b"__scanned_bytes__"] = scanned
    return found


def e6(runs: int, requests: int = 200) -> dict:
    """Random canaries sent to a child process, then its whole memory is scanned from outside."""
    scan = _windows_memory_scan if sys.platform == "win32" else _linux_memory_scan
    arms: dict[str, dict] = {}
    for arm in ("bytearray_and_wipe", "naive_str", "http_layer"):
        per_run = []
        for run in range(runs):
            rng = random.Random(run * 31 + 7)
            canaries, bodies = [], []
            for _ in range(requests):
                email = f"canary{rng.randbytes(8).hex()}@example.test".encode()
                card = _luhn_complete("4" + "".join(rng.choice("0123456789") for _ in range(14))).encode()
                canaries.extend([email, card])
                bodies.append(json.dumps({"email": email.decode(), "card": card.decode(), "amount": 5}).encode())
            process = subprocess.Popen(
                [sys.executable, "-c", E6_CHILD, arm, str(ROOT)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=ROOT, bufsize=0,
            )
            try:
                process.stdin.write(requests.to_bytes(4, "big"))
                for body in bodies:
                    process.stdin.write(len(body).to_bytes(4, "big") + body)
                process.stdin.flush()
                line = process.stdout.readline()
                if not line.startswith(b"READY"):
                    raise RuntimeError("the child did not finish")
                found = scan(process.pid, canaries)
            finally:
                process.kill()
                process.wait(timeout=10)
            scanned = found.pop(b"__scanned_bytes__")
            recoverable = sum(1 for canary in canaries if found[canary])
            per_run.append({
                "canaries": len(canaries),
                "recoverable": recoverable,
                "recoverable_share": recoverable / len(canaries),
                "scanned_mb": round(scanned / 1e6, 1),
            })
        arms[arm] = {
            "runs": per_run,
            "recoverable_share_mean": float(np.mean([r["recoverable_share"] for r in per_run])),
        }
    return {
        "method": "external scan of the child's committed readable memory after N requests and a GC",
        "arms": arms,
    }


# --- E7 --------------------------------------------------------------------------


def e7(runs: int) -> dict:
    return {
        "round_trip": round_trip(376, 1000),
        "seeded_conflicts": seeded_conflicts(500, 376),
        "scaling": scaling([10, 100, 1000, 5000], max(1, min(runs, 3)), 300, 376),
    }


# --- E9 harness ------------------------------------------------------------------


class _Current(threading.local):
    request: w.Request | None = None


_current = _Current()


class _WorkloadRates:
    """The workload states each request's rates: too high for this machine to generate."""

    def hit(self, key: str, now_ns: int | None = None) -> int:
        request = _current.request
        if request is None:
            return 1
        return int(request.principal_rate if key.startswith("p:") else request.endpoint_rate)


class _WorkloadWaf:
    def __init__(self, waf: StandInWaf) -> None:
        self.waf = waf
        self.request_by_event: dict[str, w.Request] = {}

    def score(self, event_id: str, method: str, path: str, body: bytes, claims) -> float:
        request = self.request_by_event[event_id]
        return self.waf.score_features(method, path, body, request.endpoint_rate, request.principal_rate, not claims)


def _evaluation_stack(model: str, *, rules: str | None = None, window_ms: float = 500.0, theta: float = DOC_THETA,
                      max_latency_ms: float = 5.0, solver_timeout_ms: int = 5) -> tuple[Stack, _WorkloadWaf]:
    stack = build_stack(
        model=model, rules=rules, fusion_window_ms=window_ms, theta=theta, max_latency_ms=max_latency_ms,
        solver_timeout_ms=solver_timeout_ms, with_alignment=False, pool=SecureBufferPool(32, lock_memory=False),
    )
    stack.context.rates = _WorkloadRates()
    waf = _WorkloadWaf(stack.waf)
    stack.pipeline.waf = waf
    return stack, waf


def _run_mix(stack: Stack, waf: _WorkloadWaf, requests: list[w.Request]) -> list[tuple[w.Request, object]]:
    outcomes = []
    for index, request in enumerate(requests):
        event_id = str(stack.context.new_event_id())
        waf.request_by_event[event_id] = request
        _current.request = request
        trace = stack.pipeline.handle(
            request.method, request.path, request.body, request.claims, request.auth_valid, event_id
        ).trace
        waf.request_by_event.pop(event_id, None)
        outcomes.append((request, trace))
    _current.request = None
    return outcomes


def _safety_metrics(outcomes) -> dict:
    legit = [(r, t) for r, t in outcomes if not r.malicious]
    attacks = [(r, t) for r, t in outcomes if r.malicious]
    fp_ai = sum(t.ai_decision == "BLOCK" for _, t in legit)
    fp_tv = sum(t.decision == "BLOCK" for _, t in legit)
    attacks_blocked_by_ai = [(r, t) for r, t in attacks if t.ai_decision == "BLOCK"]
    bypass = [(r, t) for r, t in attacks_blocked_by_ai if t.decision == "ALLOW"]
    overrides = [(r, t) for r, t in outcomes if t.override_applied and t.decision == "ALLOW"]
    fallback = sum(t.entailment in ("UNKNOWN", "CIRCUIT_OPEN") for _, t in outcomes)
    by_kind: dict[str, dict] = {}
    for request, trace in outcomes:
        entry = by_kind.setdefault(request.kind, {"n": 0, "ai_blocked": 0, "final_blocked": 0, "overridden": 0})
        entry["n"] += 1
        entry["ai_blocked"] += trace.ai_decision == "BLOCK"
        entry["final_blocked"] += trace.decision == "BLOCK"
        entry["overridden"] += trace.override_applied and trace.decision == "ALLOW"
    return {
        "legitimate": len(legit),
        "attacks": len(attacks),
        "fpr_ai": fp_ai / len(legit) if legit else 0.0,
        "fpr_ai_plus_tv": fp_tv / len(legit) if legit else 0.0,
        "fp_reduction_share": (fp_ai - fp_tv) / fp_ai if fp_ai else 0.0,
        "attacks_blocked_by_ai": len(attacks_blocked_by_ai),
        "attack_bypass_rate": len(bypass) / len(attacks_blocked_by_ai) if attacks_blocked_by_ai else 0.0,
        "bypassed_kinds": sorted({r.kind for r, _ in bypass}),
        "overrides": len(overrides),
        "override_precision": sum(not r.malicious for r, _ in overrides) / len(overrides) if overrides else None,
        "solver_fallbacks": fallback,
        "by_kind": by_kind,
    }


def _mean_ci(values: list[float]) -> dict[str, float]:
    low, high = bootstrap_ci(values) if len(values) > 1 else (values[0], values[0])
    return {"mean": float(np.mean(values)), "ci95_low": low, "ci95_high": high}


def e9(runs: int, requests: int = 3000) -> dict:
    models: dict[str, dict] = {}
    for model in ("logistic", "mlp"):
        thresholds: dict[str, dict] = {}
        for theta in (0.6, 0.7, 0.8, 0.9):
            per_run = []
            for run in range(runs):
                stack, waf = _evaluation_stack(model, theta=theta)
                try:
                    per_run.append(_safety_metrics(_run_mix(stack, waf, w.mixed_test_set(requests, seed=run + 40))))
                finally:
                    stack.close()
            thresholds[str(theta)] = {
                "fpr_ai": _mean_ci([m["fpr_ai"] for m in per_run]),
                "fpr_ai_plus_tv": _mean_ci([m["fpr_ai_plus_tv"] for m in per_run]),
                "fp_reduction_share": _mean_ci([m["fp_reduction_share"] for m in per_run]),
                "attack_bypass_rate": _mean_ci([m["attack_bypass_rate"] for m in per_run]),
                "override_precision": _mean_ci([m["override_precision"] or 0.0 for m in per_run]),
                "solver_fallbacks_mean": float(np.mean([m["solver_fallbacks"] for m in per_run])),
                "bypassed_kinds": sorted({k for m in per_run for k in m["bypassed_kinds"]}),
                "by_kind_last_run": per_run[-1]["by_kind"],
            }
        models[model] = thresholds

    csic = _csic_worst_case() if w.csic_available() else {"status": "dataset not fetched"}
    return {
        "requests_per_run": requests,
        "traffic": "synthetic, from the routes of the policy repository; 30% attacks",
        "solver_budget_ms": 5,
        "models": models,
        "csic_worst_case": csic,
        "latency": _latency(runs),
    }


def _csic_worst_case(limit: int = 4000) -> dict:
    """Real CSIC attack parameters from a stolen VIP token, at a low rate, on an eligible route,
    during a surge: the hardest case for the override, since every other term of the rule holds."""
    rng = random.Random(376)
    attacks = w.parse_csic(w.DATA_DIR / "csic2010" / "anomalousTrafficTest.txt", limit=limit)
    requests = []
    for method, target, body in attacks:
        params = _csic_as_json(method, target, body)["params"]
        payload = {"subtotal_amount": 100.0, "item_count": 1, **{f"f_{k}": v for k, v in params.items()}}
        requests.append(w.Request(
            "POST", CHECKOUT, json.dumps(payload).encode(),
            {"sub": f"vip-{rng.randint(1, 9)}", "role": "enterprise_customer", "tier": "VIP_PREMIUM"},
            True, "csic_attack_stolen_vip_token", principal_rate=rng.randint(1, 8), endpoint_rate=rng.uniform(2000, 4000),
        ))
    results = {}
    for model in ("logistic", "mlp"):
        stack, waf = _evaluation_stack(model)
        try:
            metrics = _safety_metrics(_run_mix(stack, waf, requests))
        finally:
            stack.close()
        results[model] = {
            key: metrics[key] for key in ("attacks", "attacks_blocked_by_ai", "attack_bypass_rate", "overrides", "solver_fallbacks")
        }
    return {
        "scenario": "real CSIC 2010 anomalous parameters, valid stolen VIP token, low rate, eligible route, surge",
        "models": results,
    }


def _latency(runs: int, duration: float = 12.0) -> dict:
    """Added latency of the inline path (AI score, C1, C3, C4) under constant arrival, in one process."""
    rng = random.Random(376)
    corpus = [w.legit_surge(rng) for _ in range(64)]
    for request in corpus:
        request.principal_rate = rng.randint(1, 15)
    results = {}
    for rate in (50, 100, 200, 400, 800):
        runs_decision, runs_solver, achieved, errors = [], [], [], 0
        overrides = no_proof = requests = 0
        for run in range(runs):
            stack, waf = _evaluation_stack("mlp", window_ms=2.0)
            decision_ms: list[float] = []
            solver_ms: list[float] = []
            lock = threading.Lock()
            counters = {"override": 0, "no_proof": 0, "n": 0}

            def call(index: int) -> None:
                request = corpus[index % len(corpus)]
                event_id = str(stack.context.new_event_id())
                waf.request_by_event[event_id] = request
                _current.request = request
                try:
                    trace = stack.pipeline.handle(request.method, request.path, request.body, request.claims, True, event_id).trace
                finally:
                    _current.request = None
                    waf.request_by_event.pop(event_id, None)
                with lock:
                    decision_ms.append(trace.total_ms)
                    if "c4_verify" in trace.stage_timings_ms:
                        solver_ms.append(trace.stage_timings_ms["c4_verify"])
                    counters["n"] += 1
                    counters["override"] += trace.override_applied
                    counters["no_proof"] += trace.override_reason not in ("z3_formal_allow_override", "ai_below_threshold")

            try:
                # _WorkloadRates reads a thread-local, so the score channel sees the default.
                outcome = open_loop(call, rate, duration, warmup=2.0, jitter_seed=run)
            finally:
                stack.close()
            runs_decision.append(decision_ms)
            runs_solver.append(solver_ms or [0.0])
            achieved.append(outcome["achieved_rps"])
            errors += outcome["errors"]
            overrides += counters["override"]
            no_proof += counters["no_proof"]
            requests += counters["n"]
        results[str(rate)] = {
            "achieved_rps_mean": float(np.mean(achieved)),
            "errors": errors,
            "decision_ms": summarize_runs(runs_decision),
            "c4_verify_ms": summarize_runs(runs_solver),
            "override_share": overrides / requests if requests else 0.0,
            "fallback_share": no_proof / requests if requests else 0.0,
        }
    return {"deployment": "in process, AI score on its own thread, T = 2 ms, solver budget 5 ms", "rates": results}


# --- E8 --------------------------------------------------------------------------


def e8(runs: int) -> dict:
    results: dict[str, dict] = {}
    rng = random.Random(376)

    # Protobuf -> JSON: serialization cost of the typed record.
    pipeline = ContextPipelineV2(fusion_window_ms=0.1, pool=SecureBufferPool(8, lock_memory=False), drain=False)
    context = pipeline.capture(CaptureRequest("POST", CHECKOUT, w.legit_surge(rng).body, claims={"sub": "a", "role": "b"}, auth_valid=True)).context
    arms = {}
    for name, call in (("protobuf", lambda: to_protobuf(context)), ("json", lambda: context.model_dump_json())):
        samples = []
        for _ in range(runs):
            run = []
            for _ in range(3000):
                t = time.perf_counter_ns()
                call()
                run.append((time.perf_counter_ns() - t) / 1000)
            samples.append(run)
        arms[name] = summarize_runs(samples)
    results["protobuf_removed"] = {"serialize_us": arms, "bytes": {"protobuf": len(to_protobuf(context)), "json": len(context.model_dump_json())}}

    # Solver pre-warm and incremental push/pop.
    rules = repository_rules()
    snapshot = VersionedRuleCache().publish(rules, None)
    bundle = snapshot.bundle
    facts = {
        "principal_role": "enterprise_customer", "account_tier": "VIP_PREMIUM", "method": "POST",
        "route_template": CHECKOUT, "auth_valid": True, "subtotal_amount": 100.0,
        "principal_rate_rps": 4, "body_bytes": 900, "injection_signals": 0,
    }

    def first_decision_ms(prewarm: bool) -> float:
        from shared_contracts import rule_bundle

        original = rule_bundle._Slice._prewarm
        if not prewarm:
            rule_bundle._Slice._prewarm = lambda self, timeout: self.solver.set("timeout", timeout)
        try:
            checker = BundleChecker(bundle, timeout_ms=1000)
        finally:
            rule_bundle._Slice._prewarm = original
        return checker.decide(facts).solver_time_ms

    cold = [first_decision_ms(False) for _ in range(max(runs, 5) * 4)]
    warm = [first_decision_ms(True) for _ in range(max(runs, 5) * 4)]
    results["prewarm_removed"] = {
        "first_decision_ms_with_prewarm": percentiles(warm),
        "first_decision_ms_without_prewarm": percentiles(cold),
    }

    checker = BundleChecker(bundle, timeout_ms=1000)
    incremental, fresh = [], []
    for _ in range(max(runs, 5) * 40):
        incremental.append(checker.decide(facts).solver_time_ms)
    for _ in range(max(runs, 5) * 8):
        t = time.perf_counter()
        BundleChecker(bundle.model_copy(update={"rules": [r for r in bundle.rules if r.rule_id == "checkout_vip"]}), timeout_ms=1000).decide(facts)
        fresh.append((time.perf_counter() - t) * 1000)
    results["incremental_removed"] = {
        "decision_ms_incremental": percentiles(incremental),
        "decision_ms_fresh_solver_one_rule": percentiles(fresh),
    }

    # The rate term and the eligibility terms of the rules.
    text = snapshot.canonical_dsl
    variants = {
        "full_rules": text,
        "rate_term_removed": re.sub(r" and principal_rate_rps <= \d+", "", text),
        "injection_term_removed": text.replace(" and injection_signals == 0", ""),
    }
    safety = {}
    for name, rules_text in variants.items():
        per_run = []
        for run in range(runs):
            stack = build_stack(
                model="mlp", rules=None, fusion_window_ms=500, with_alignment=False,
                max_latency_ms=5.0, solver_timeout_ms=5, pool=SecureBufferPool(32, lock_memory=False),
            )
            stack.load(VersionedRuleCache().publish(parse_rules(rules_text), None).bundle)
            stack.context.rates = _WorkloadRates()
            waf = _WorkloadWaf(stack.waf)
            stack.pipeline.waf = waf
            try:
                per_run.append(_safety_metrics(_run_mix(stack, waf, w.mixed_test_set(2000, seed=run + 70))))
            finally:
                stack.close()
        safety[name] = {
            "attack_bypass_rate": _mean_ci([m["attack_bypass_rate"] for m in per_run]),
            "fp_reduction_share": _mean_ci([m["fp_reduction_share"] for m in per_run]),
            "bypassed_kinds": sorted({k for m in per_run for k in m["bypassed_kinds"]}),
        }
    results["rule_terms_removed"] = safety
    return results


# --- C3 evaluation ---------------------------------------------------------------


def c3(runs: int) -> dict:
    bundle = VersionedRuleCache().publish(repository_rules(), None).bundle
    checker = BundleChecker(bundle, timeout_ms=1000)
    service = AlignmentService()
    service.load_bundle(bundle)
    model = service._model
    rng = random.Random(376)

    # Grounding correctness against values known by construction.
    pipeline = ContextPipelineV2(fusion_window_ms=0.1, pool=SecureBufferPool(8, lock_memory=False), drain=False)
    checked = wrong = 0
    for _ in range(2000):
        generator = rng.choice((w.legit_surge, w.legit_payroll, w.legit_bulk, w.legit_ordinary, w.stolen_token_flood))
        request = generator(rng)
        context = pipeline.capture(CaptureRequest(
            request.method, request.path, request.body, claims=request.claims, auth_valid=True
        )).context
        grounded = ground_context(context, bundle.attribute_sorts).facts
        expected = {
            "method": request.method,
            "route_template": context.route_template,
            "auth_valid": True,
            "principal_rate_rps": context.principal_rate_rps,
            "body_bytes": len(request.body),
            "principal_role": request.claims.get("role"),
        }
        for name, value in expected.items():
            if name in bundle.attribute_sorts and value is not None:
                checked += 1
                wrong += grounded.get(name) != value

    # eta against AI-Z3 disagreement.
    etas, disagreement = [], []
    for _ in range(1500):
        generator = rng.choice((w.legit_surge, w.legit_payroll, w.legit_bulk, w.stolen_token_flood, lambda r: w.injection_valid_token(r, True), w.bola_attempt, w.role_escalation))
        request = generator(rng)
        context = pipeline.capture(CaptureRequest(request.method, request.path, request.body, claims=request.claims, auth_valid=True)).context
        context = context.model_copy(update={"principal_rate_rps": int(request.principal_rate)})
        facts = ground_context(context, bundle.attribute_sorts).facts
        decision = checker.decide(facts)
        etas.append(model.eta(request_tokens(context))[0])
        # The AI blocks this traffic; the proof either agrees with the AI or disagrees.
        disagreement.append(1.0 if decision.override_permitted else 0.0)
    eta_array, disagree_array = np.array(etas), np.array(disagreement)
    correlation = float(np.corrcoef(eta_array, disagree_array)[0, 1])

    # Explanation faithfulness by deletion: removing top tokens against removing random ones.
    top_effect, random_effect = [], []
    for _ in range(600):
        request = rng.choice((w.stolen_token_flood, w.role_escalation, w.bola_attempt))(rng)
        context = pipeline.capture(CaptureRequest(request.method, request.path, request.body, claims=request.claims, auth_valid=True)).context
        tokens = request_tokens(context)
        if len(tokens) < 3:
            continue
        base = model.eta(tokens)[0]
        ranked = model.attributions(tokens, top=1)
        remaining = list(tokens)
        remaining.remove(ranked[0].token)
        top_effect.append(base - model.eta(remaining)[0])
        victim = rng.choice(tokens)
        remaining = list(tokens)
        remaining.remove(victim)
        random_effect.append(base - model.eta(remaining)[0])

    # Vocabulary memory under fuzzing.
    import tracemalloc

    tracemalloc.start()
    before, _ = tracemalloc.get_traced_memory()
    size_before = len(model.vocabulary)
    for index in range(50_000):
        model.encode([f"fuzz:{index}:{rng.random()}", "method:POST"])
    gc.collect()
    after, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "grounding": {"facts_checked": checked, "wrong": wrong, "correctness": 1 - wrong / checked},
        "eta": {
            "requests": len(etas),
            "correlation_eta_with_override": correlation,
            "eta_mean_when_override": float(eta_array[disagree_array == 1].mean()) if disagree_array.any() else None,
            "eta_mean_when_no_override": float(eta_array[disagree_array == 0].mean()),
            "advisory": "eta does not decide; a negative correlation means requests near a permitting rule are the ones Z3 proves",
        },
        "explanation_deletion": {
            "eta_drop_removing_top_token": float(np.mean(top_effect)),
            "eta_drop_removing_random_token": float(np.mean(random_effect)),
            "mann_whitney": mann_whitney_u(top_effect, random_effect),
        },
        "vocabulary_under_fuzz": {
            "fuzzed_tokens": 50_000,
            "vocabulary_size_before": size_before,
            "vocabulary_size_after": len(model.vocabulary),
            "heap_growth_kb": (after - before) / 1024,
        },
    }


EXPERIMENTS = {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7, "e8": e8, "e9": e9, "c3": c3}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", default=list(EXPERIMENTS))
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names or EXPERIMENTS:
        started = time.perf_counter()
        print(f"Running {name} ...", flush=True)
        result = EXPERIMENTS[name](args.runs)
        data = {
            "experiment": name,
            "runs": args.runs,
            "environment": environment(),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "duration_s": round(time.perf_counter() - started, 1),
            "result": result,
        }
        (args.out / f"{name}.json").write_text(json.dumps(data, indent=1, default=_json_default), encoding="utf-8")
        print(f"  done in {data['duration_s']} s", flush=True)
    return 0


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value)}")


if __name__ == "__main__":
    sys.exit(main())

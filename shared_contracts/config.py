"""Environment-based config loader (reads .env if present, real env vars win)."""
from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path


def parse_cpu_list(text: str) -> list[int]:
    """``"0-3,6"`` to ``[0, 1, 2, 3, 6]``."""
    cpus: list[int] = []
    for part in text.split(","):
        low, _, high = part.strip().partition("-")
        cpus.extend(range(int(low), int(high or low) + 1))
    return cpus


def pin_to_cpus(cpus: list[int]) -> bool:
    """Keep this process on the given logical CPUs; returns whether that worked.

    On a hybrid CPU an efficiency core can take several times longer for the same proof,
    and the research protocol pins cores for its measurements anyway.
    """
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        mask = sum(1 << cpu for cpu in cpus)
        return bool(kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), mask))
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)
        return True
    return False


def tune_for_low_latency() -> None:
    """Shorten the GIL switch interval, as one hand-off at the 5 ms default can cost a whole
    inline latency budget, and apply ``TV_CPU_AFFINITY`` (for example ``0-3``) if it is set."""
    sys.setswitchinterval(0.001)
    affinity = os.environ.get("TV_CPU_AFFINITY")
    if affinity:
        pin_to_cpus(parse_cpu_list(affinity))


def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


@dataclass(frozen=True)
class Settings:
    app_env: str = "local"
    log_level: str = "INFO"
    ingestion_url: str = "http://localhost:8001"
    policy_url: str = "http://localhost:8002"
    engine_url: str = "http://localhost:8003"
    gateway_url: str = "http://localhost:8000"
    ai_waf_url: str = "http://localhost:8005"
    tokenization_url: str = "http://localhost:8010"
    upstream_url: str = ""
    # Development default: set JWT_SECRET to your own value in any real deployment.
    jwt_secret: str = "transverify-dev-secret"
    redis_url: str = "redis://localhost:6379/0"
    anomaly_threshold: float = 0.8
    model_version: str = "stub-0.1"
    api_keys: tuple[str, ...] = field(default_factory=lambda: ("dev-key-1",))
    webhook_url: str = ""


def get_settings() -> Settings:
    _load_dotenv()
    e = os.environ.get
    d = Settings()
    return Settings(
        app_env=e("APP_ENV", d.app_env),
        log_level=e("LOG_LEVEL", d.log_level),
        ingestion_url=e("INGESTION_URL", d.ingestion_url),
        policy_url=e("POLICY_URL", d.policy_url),
        engine_url=e("ENGINE_URL", d.engine_url),
        gateway_url=e("GATEWAY_URL", d.gateway_url),
        ai_waf_url=e("AI_WAF_URL", d.ai_waf_url),
        tokenization_url=e("TOKENIZATION_URL", d.tokenization_url),
        upstream_url=e("UPSTREAM_URL", d.upstream_url),
        jwt_secret=e("JWT_SECRET", d.jwt_secret),
        redis_url=e("REDIS_URL", d.redis_url),
        anomaly_threshold=float(e("ANOMALY_THRESHOLD", d.anomaly_threshold)),
        model_version=e("MODEL_VERSION", d.model_version),
        api_keys=tuple(k.strip() for k in e("API_KEYS", ",".join(d.api_keys)).split(",") if k.strip()),
        webhook_url=e("WEBHOOK_URL", d.webhook_url),
    )
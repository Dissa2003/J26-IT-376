"""Keep a consumer on the newest rule version published by C2's rule cache."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Protocol

import httpx
from pydantic import ValidationError

from .rule_bundle import RuleBundle

log = logging.getLogger("shared_contracts.rule_sync")

DEFAULT_POLL_SECONDS = 1.0


class BundleConsumer(Protocol):
    @property
    def rule_version(self) -> int | None: ...

    def load_bundle(self, bundle: RuleBundle) -> None: ...


class RuleBundleSubscriber:
    """Poll the rule cache and hot-swap new versions.

    If C2 is unreachable the last loaded version stays active. With no version ever
    loaded the consumer knows no rules, so nothing can be proven.
    """

    def __init__(
        self,
        consumer: BundleConsumer,
        policy_url: str,
        poll_seconds: float = DEFAULT_POLL_SECONDS,
        fetch: Callable[[str, dict], httpx.Response] | None = None,
    ) -> None:
        self.consumer = consumer
        self.url = f"{policy_url.rstrip('/')}/api/v1/rule-cache/bundle"
        self.poll_seconds = poll_seconds
        self.last_error: str | None = None
        self._fetch = fetch or (lambda url, params: httpx.get(url, params=params, timeout=5.0))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sync_once(self) -> bool:
        """Fetch and load a newer version; returns whether one was loaded."""
        current = self.consumer.rule_version
        params = {} if current is None else {"since_version": current}
        try:
            response = self._fetch(self.url, params)
            if response.status_code == 404:
                self.last_error = None
                return False
            response.raise_for_status()
            body = response.json()
            if not body.get("changed"):
                self.last_error = None
                return False
            bundle = RuleBundle.model_validate(body["bundle"])
            self.consumer.load_bundle(bundle)
        except (httpx.HTTPError, ValidationError, KeyError, ValueError) as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            log.warning("Rule sync failed; keeping version %s: %s", current, self.last_error)
            return False
        self.last_error = None
        log.info("Loaded rule version %s", bundle.version)
        return True

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="rule-sync", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sync_once()
            self._stop.wait(self.poll_seconds)

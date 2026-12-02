"""One chat call through the Vector proxy, metered, with a disk cache.

Re-running the same prompt costs nothing: replies are cached in
~/.cache/convfinqa-twin/llm.sqlite, keyed by model + messages + params.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .retrieval import CACHE
from .tracing import enabled as tracing_enabled


class LLM:
    def __init__(self, choice: Any, max_tokens: int = 600):
        """``choice`` = one role from ``choose_models(...)``, e.g. ``MODELS.generation``."""
        self.traced = tracing_enabled()
        if self.traced:
            # Langfuse's drop-in client: every completion becomes a traced generation
            # (prompt, reply, tokens, cost), nested under the current turn's trace.
            from langfuse.openai import OpenAI
        else:
            from openai import OpenAI

        from aieng.advanced_rag.metering import meter_client
        from aieng.advanced_rag.proxy import KEY_NAMES, resolve_api_key, resolve_base_url

        self.client = meter_client(OpenAI(api_key=resolve_api_key(names=("LLM_API_KEY", *KEY_NAMES)), base_url=resolve_base_url()))
        self.model = choice.model
        self.params = choice.request_params(max_tokens=max_tokens, temperature=0.0)
        CACHE.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(CACHE / "llm.sqlite", check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS r (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()
        # Our own counters, so every run can report what it cost.
        self.live_calls = 0
        self.cached_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def __call__(self, system: str, user: str, name: str = "llm") -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        key = hashlib.sha256(
            json.dumps([self.model, messages, self.params], sort_keys=True).encode()
        ).hexdigest()
        with self._lock:
            row = self._db.execute("SELECT v FROM r WHERE k=?", (key,)).fetchone()
        if row:
            with self._lock:
                self.cached_calls += 1
            if self.traced:
                from langfuse import get_client

                with get_client().start_as_current_observation(
                    name=f"{name} (cached)", as_type="span", output=row[0],
                    metadata={"cached": True, "model": self.model},
                ):
                    pass
            return row[0]
        extra = {"name": name} if self.traced else {}
        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(model=self.model, messages=messages, **self.params, **extra)
                text = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                with self._lock:
                    self.live_calls += 1
                    self.input_tokens += getattr(usage, "prompt_tokens", 0) or 0
                    self.output_tokens += getattr(usage, "completion_tokens", 0) or 0
                break
            except Exception as exc:  # noqa: BLE001 - retry rate limits / blips, then raise
                if attempt == 3 or getattr(exc, "status_code", None) in {400, 401, 402, 403, 404}:
                    raise
                time.sleep(2 ** attempt)
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO r VALUES (?, ?)", (key, text))
            self._db.commit()
        return text


class FakeLLM:
    """Stands in for the model in --dry-run: checks the plumbing, costs nothing."""

    model = "fake"
    live_calls = cached_calls = input_tokens = output_tokens = 0

    def __call__(self, system: str, user: str, name: str = "llm") -> str:
        if "Rewrite" in system:
            return user.rsplit("Latest question:", 1)[-1].strip()
        return '{"expression": "0", "abstain": false}'

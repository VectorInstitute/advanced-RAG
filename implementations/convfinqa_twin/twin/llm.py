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


class LLM:
    def __init__(self, choice: Any, max_tokens: int = 600):
        """``choice`` = one role from ``choose_models(...)``, e.g. ``MODELS.generation``."""
        from openai import OpenAI

        from aieng.advanced_rag.metering import meter_client
        from aieng.advanced_rag.proxy import resolve_api_key, resolve_base_url

        self.client = meter_client(OpenAI(api_key=resolve_api_key(), base_url=resolve_base_url()))
        self.model = choice.model
        self.params = choice.request_params(max_tokens=max_tokens, temperature=0.0)
        CACHE.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(CACHE / "llm.sqlite", check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS r (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()

    def __call__(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        key = hashlib.sha256(
            json.dumps([self.model, messages, self.params], sort_keys=True).encode()
        ).hexdigest()
        with self._lock:
            row = self._db.execute("SELECT v FROM r WHERE k=?", (key,)).fetchone()
        if row:
            return row[0]
        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(model=self.model, messages=messages, **self.params)
                text = resp.choices[0].message.content or ""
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

    def __call__(self, system: str, user: str) -> str:
        if "Rewrite" in system:
            return user.rsplit("Latest question:", 1)[-1].strip()
        return '{"expression": "0", "abstain": false}'

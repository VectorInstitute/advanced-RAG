"""Read the repository's .env for the TWIN_*, MLFLOW_* and ANTHROPIC_API_KEY settings.

A value already in the shell wins.

Direct Anthropic calls: the twin talks to an OpenAI-compatible endpoint. When ANTHROPIC_API_KEY is set
and no proxy key is (OPENAI_API_KEY / VECTOR_PROXY_API_KEY), the key is used (as LLM_API_KEY, which the
proxy helper accepts as a caller override) with Anthropic's OpenAI-compatible endpoint, for this process only (nothing is written to disk). Then the cost shown is a
rough list-price estimate, because there is no proxy to meter the spend.
"""

from __future__ import annotations

import os
from pathlib import Path

ANTHROPIC_OPENAI_URL = "https://api.anthropic.com/v1/"


def load_env() -> None:
    path = Path(__file__).resolve().parents[3] / ".env"
    if path.exists():
        from dotenv import dotenv_values

        for key, value in dotenv_values(path).items():
            if key.startswith(("TWIN_", "MLFLOW_")) and value is not None:
                os.environ.setdefault(key, value)
            elif key == "ANTHROPIC_API_KEY" and value:
                os.environ.setdefault(key, value)
    if os.environ.get("ANTHROPIC_API_KEY") and not (
        os.environ.get("OPENAI_API_KEY") or os.environ.get("VECTOR_PROXY_API_KEY")
    ):
        os.environ.setdefault("LLM_API_KEY", os.environ["ANTHROPIC_API_KEY"])
        os.environ.setdefault("OPENAI_BASE_URL", ANTHROPIC_OPENAI_URL)

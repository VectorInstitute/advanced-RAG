"""Read the repository's .env for the TWIN_* settings. A value already in the shell wins."""

from __future__ import annotations

import os
from pathlib import Path


def load_env() -> None:
    path = Path(__file__).resolve().parents[3] / ".env"
    if not path.exists():
        return
    from dotenv import dotenv_values

    for key, value in dotenv_values(path).items():
        if key.startswith("TWIN_") and value is not None:
            os.environ.setdefault(key, value)

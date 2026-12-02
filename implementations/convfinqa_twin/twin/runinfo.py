"""Who/what/which-data identifiers stamped on every run, so runs can be told apart later.

* split_conversations: a fixed tuning sample (100) and the held-out rest, the same every time.
  Tune on "tune"; report final numbers on "heldout" only (spec section 2a).
* config_id: hash of the settings that define the pipeline (not the tag or n).
* prompt_hash: hash of the prompt templates, so a prompt edit changes it.
* git_sha: the code version ("-dirty" if there are uncommitted changes).
* sample_id: hash of the exact conversation ids replayed.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from pathlib import Path

TUNE_SIZE = 100
SPLIT_SEED = 2024  # fixed forever: changing it would move questions between tune and heldout


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]


def split_conversations(conversations: list, split: str) -> list:
    """split: tune | heldout | all. Tune and heldout never overlap and together cover everything."""
    if split == "all":
        return list(conversations)
    ordered = sorted(conversations, key=lambda c: c.conv_id)
    tune_ids = {c.conv_id for c in random.Random(SPLIT_SEED).sample(ordered, min(TUNE_SIZE, len(ordered)))}
    if split == "tune":
        return [c for c in ordered if c.conv_id in tune_ids]
    if split == "heldout":
        return [c for c in ordered if c.conv_id not in tune_ids]
    raise ValueError(f"unknown split {split!r}")


def config_id(settings: dict) -> str:
    keys = ("model", "query", "answer", "method", "rerank", "chunks", "scope", "pages")
    return _hash({k: settings.get(k) for k in keys})


def prompt_hash(*templates: str) -> str:
    return _hash(list(templates))


def sample_id(conversations: list) -> str:
    return _hash(sorted(c.conv_id for c in conversations))


def git_sha(repo: Path | None = None) -> str:
    cwd = repo or Path(__file__).parent
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd,
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def git_full(repo: Path | None = None) -> str:
    """Full commit hash of HEAD, or "unknown"."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo or Path(__file__).parent, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def uncommitted(repo: Path | None = None) -> list[str]:
    """Changed or new (untracked, not ignored) files in the twin and the library it calls.

    A paid run must start from a clean tree, so its commit is the code that ran. Docs and other folders don't count.
    """
    root = Path(__file__).resolve().parents[3]
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", "implementations/convfinqa_twin", "aieng-advanced-rag"],
                             cwd=repo or root, capture_output=True,
                             text=True, check=True).stdout
        return [line for line in out.splitlines() if line.strip()]
    except Exception:  # noqa: BLE001
        return []


def turns_frame(conversations):
    """One row per question (conversation, turn, question, gold answer, gold page): the evaluation dataset."""
    import pandas as pd

    return pd.DataFrame([
        {"conv_id": c.conv_id, "company": c.company, "gold_page": c.page_id, "turn": t,
         "question": turn.question, "gold": str(turn.gold)}
        for c in conversations for t, turn in enumerate(c.turns)
    ])


# Flags that define a pipeline; a run's "changes" are the ones that differ from the best known setup.
BEST = dict(query="history", memory="pages", answer="program", method="hybrid", rerank=False, chunks="table_aware",
            scope="company", pages=3, abstain_retry=6, carry="operands", verify=False, page_rule="", escalate=None)


def commit_subject(repo: Path | None = None) -> str:
    try:
        return subprocess.run(["git", "log", "-1", "--format=%s"], cwd=repo or Path(__file__).parent, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def change_details(settings: dict, note: str, results_csv: Path) -> dict:
    """What is different about this run, in words: stored on the MLflow run and on every trace.

    changes_vs_best : flags that differ from BEST, e.g. "page_rule=first"  ("none" = the best setup itself)
    changes_vs_prev : flags that differ from the previous saved run in results.csv
    commit_subject  : the code change this run was started from
    note            : the human's one-line reason (--note)
    """
    def diff(base: dict) -> str:
        out = [f"{k}={settings.get(k)}" for k in base if str(settings.get(k)) != str(base[k]) and k in settings]
        return ", ".join(out) or "none"

    prev = "none"
    try:
        import csv

        rows = list(csv.DictReader(results_csv.open())) if results_csv.exists() else []
        if rows:
            last = rows[-1]
            prev = diff({k: last[k] for k in BEST if k in last and last[k] != ""}) + f"  (vs {last.get('tag', '?')})"
    except Exception:  # noqa: BLE001
        pass
    return {"changes_vs_best": diff(BEST), "changes_vs_prev": prev, "commit_subject": commit_subject(), "note": note}

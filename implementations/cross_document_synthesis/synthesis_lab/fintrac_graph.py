"""Plan the FINTRAC graph arms (LightRAG, HippoRAG 2) alongside the core method grid.

RI #4 released graph indexes for MuSiQue only. FINTRAC builds its own locally
with ``run_fintrac_graph.py``. Like :mod:`synthesis_lab.cross_corpus`, everything
here reads files or builds command lines; only ``cross_corpus.run_command``
executes anything, and nothing here calls a model. :func:`remove_index` is the
one function that deletes files, and only a FINTRAC index or its build cache.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .cross_corpus import CORE_METHODS, LAB, benchmark_command


#: RI #4's graph methods.
GRAPH_METHODS = ("hipporag2", "lightrag")

#: Participant corpora whose graph arms this lab can build and run.
GRAPH_CORPORA = ("fintrac-test",)

#: The record ``run_fintrac_graph.py`` writes beside a finished index.
HANDOFF = "fintrac_graph.json"

#: Names the index folder when a caller passes no build model;
#: see :func:`fintrac_graph_dir`.
GRAPH_INDEX_TAG_ENV = "ADVANCED_RAG_GRAPH_INDEX_TAG"

#: The build model of the first FINTRAC indexes. Its arms keep the plain backend
#: names (``lightrag``, ``hipporag2``), so reports saved before per-model arms
#: still pair; every other build model's arms are named ``<backend>@<model>``.
ORIGINAL_BUILD_MODEL = "Qwen3_6-35B-A3B"

#: Joins a backend and its build model in an arm name.
ARM_SEPARATOR = "@"


def graph_index_tag(model: str | None) -> str | None:
    """Return the folder name for an index built with ``model``; None for no model."""
    if not model:
        return None
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._") or None


def graph_arm(backend: str, model: str) -> str:
    """Return the arm name for ``backend`` built with ``model``.

    The original build model's arm is the plain backend name.
    """
    if backend not in GRAPH_METHODS:
        raise ValueError(f"unknown graph backend: {backend}")
    tag = graph_index_tag(model)
    if model == ORIGINAL_BUILD_MODEL or tag is None:
        return backend
    return f"{backend}{ARM_SEPARATOR}{tag}"


def graph_arms(graph: Sequence[str], build_models: Sequence[str]) -> dict[str, tuple[str, str]]:
    """Map each arm name to its (backend, build model), one per backend and model."""
    arms: dict[str, tuple[str, str]] = {}
    for backend in graph:
        for model in build_models:
            arm = graph_arm(backend, model)
            if arm in arms:
                raise ValueError(f"two build models give the same arm name {arm!r}")
            arms[arm] = (backend, model)
    return arms


def split_arm(arm: str) -> tuple[str, str]:
    """Return a graph arm's backend and the build model (or folder name) it queries."""
    backend, separator, tag = arm.partition(ARM_SEPARATOR)
    if backend not in GRAPH_METHODS:
        raise ValueError(f"not a graph arm: {arm!r}")
    return backend, tag if separator else ORIGINAL_BUILD_MODEL


def is_graph_arm(method: str) -> bool:
    """Return whether ``method`` names a graph arm, with or without a build model."""
    return method.partition(ARM_SEPARATOR)[0] in GRAPH_METHODS


def methods_for(
    corpus: str,
    *,
    core: Sequence[str] = CORE_METHODS,
    graph: Sequence[str] = GRAPH_METHODS,
    build_models: Sequence[str] = (ORIGINAL_BUILD_MODEL,),
) -> tuple[str, ...]:
    """Return the arms a participant corpus runs.

    That is ``core``, plus one graph arm per backend and build model where graph
    arms can be built.
    """
    unknown = set(graph) - set(GRAPH_METHODS)
    if unknown:
        raise ValueError(f"unknown graph methods: {sorted(unknown)}")
    if corpus not in GRAPH_CORPORA:
        return tuple(core)
    return tuple(core) + tuple(graph_arms(graph, build_models))


def fintrac_corpus_sha() -> str:
    """Return the pinned FINTRAC snapshot's digest, which names its graph indexes (local, no model calls)."""
    from .corpora import load_corpus  # noqa: PLC0415 - reads the local snapshot

    return str(load_corpus("fintrac", None).provenance["corpus_sha256"])


def fintrac_graph_dir(corpus_sha256: str, backend: str, model: str | None = None) -> Path:
    """Where a locally built FINTRAC graph index lives: beside the snapshot, never committed.

    The directory is named by the snapshot digest, so a re-pinned snapshot needs a
    new build, and then by the build model, so indexes built with different models
    sit side by side, each with its own response caches. ``model`` names the folder;
    without it, ``ADVANCED_RAG_GRAPH_INDEX_TAG`` does; with neither, the index sits
    directly under the digest.
    """
    from aieng.advanced_rag.corpora import fintrac  # noqa: PLC0415

    root = fintrac.snapshot_path().parent / "graph" / corpus_sha256[:16]
    tag = graph_index_tag(model or os.environ.get(GRAPH_INDEX_TAG_ENV, "").strip())
    return (root / tag if tag else root) / backend


def index_record(corpus_sha256: str, backend: str, model: str | None = None) -> dict[str, Any] | None:
    """Return a finished index's record (settings, build cost), or None if not built."""
    path = fintrac_graph_dir(corpus_sha256, backend, model) / HANDOFF
    if not path.is_file():
        return None
    record: dict[str, Any] = json.loads(path.read_text())
    return record


def remove_index(
    corpus_sha256: str, backend: str, *, responses: bool = False, model: str | None = None
) -> list[Path]:
    """Delete one backend's FINTRAC index so the next build starts from nothing; return what was removed.

    The whole index directory goes, record included, so neither a resumed LightRAG
    build nor atlas-rag's precomputed embeddings carry anything over. With
    ``responses`` the backend's build response cache goes too, and every extraction
    call reaches the model again; without it, a rebuild with the same model and
    settings replays cached responses and costs almost no calls.

    Raises
    ------
    ValueError
        For an unknown backend.
    RuntimeError
        If a build holds the index's lock, so a running build is never deleted under it.
    """
    if backend not in GRAPH_METHODS:
        raise ValueError(f"unknown graph backend: {backend}")
    directory = fintrac_graph_dir(corpus_sha256, backend, model)
    lock = directory.with_name(f"{directory.name}.lock")
    removed: list[Path] = []
    with contextlib.ExitStack() as stack:
        if lock.exists():
            handle = stack.enter_context(lock.open("r+"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"a build is writing {directory}; stop it before overwriting") from error
        if directory.exists():
            shutil.rmtree(directory)
            removed.append(directory)
        if responses:
            cache = directory.parent / f"responses-{backend}.sqlite"
            for path in (cache, *(cache.with_name(cache.name + suffix) for suffix in ("-wal", "-shm", "-journal"))):
                if path.exists():
                    path.unlink()
                    removed.append(path)
    return removed


def build_command(
    backend: str,
    *,
    model: str | None = None,
    rpm: int | None = None,
    workers: int | None = None,
    batch: int | None = None,
    parallel_insert: int | None = None,
) -> list[str]:
    """Return the ``run_fintrac_graph.py build`` command; ``None`` keeps RI #4's default for a setting."""
    if backend not in GRAPH_METHODS:
        raise ValueError(f"unknown graph backend: {backend}")
    command = [sys.executable, str(LAB / "run_fintrac_graph.py"), "build", "--backend", backend]
    for flag, value in (
        ("--model", model),
        ("--rpm", rpm),
        ("--workers", workers),
        ("--batch", batch),
        ("--parallel-insert", parallel_insert),
    ):
        if value is not None:
            command += [flag, str(value)]
    return command


def graph_command(corpus: str, arm: str, output: Path, *, workers: int = 4, build_missing: bool = True) -> list[str]:
    """Return the ``run_fintrac_graph.py query --live`` command for one graph arm.

    ``arm`` is a backend (the original build model's index) or ``<backend>@<model>``;
    the command names the index it queries, so it does not depend on the environment.
    With ``build_missing`` the command first builds that index with that model, at
    RI #4's default settings, when none exists. That costs far more calls than the
    queries.
    """
    backend, model = split_arm(arm)
    if corpus not in GRAPH_CORPORA:
        raise ValueError(f"no graph arm {arm!r} for {corpus!r}")
    command = [
        sys.executable,
        str(LAB / "run_fintrac_graph.py"),
        "query",
        "--live",
        "--backend",
        backend,
        "--index-model",
        model,
        "--corpus",
        corpus,
        "--workers",
        str(workers),
        "--output",
        str(output),
    ]
    if build_missing:
        command.append("--build-missing")
    return command


def arm_command(
    corpus: str,
    method: str,
    output: Path,
    *,
    per_category: int | None = None,
    workers: int = 4,
    article_ruling: Path | None = None,
    build_missing: bool = True,
) -> list[str]:
    """Return the live command for any arm: a graph arm, or ``run_benchmark.py``."""
    if is_graph_arm(method):
        return graph_command(corpus, method, output, workers=workers, build_missing=build_missing)
    return benchmark_command(
        corpus, method, output, per_category=per_category, workers=workers, article_ruling=article_ruling
    )

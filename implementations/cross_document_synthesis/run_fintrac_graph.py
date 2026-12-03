#!/usr/bin/env python3
"""Build LightRAG and HippoRAG 2 indexes over the FINTRAC snapshot, then score them.

RI #4 released graph indexes for MuSiQue only, and ``run_graph_comparison.py``
never builds one. FINTRAC is small (564 section passages), so this script builds
both indexes locally with RI #4's own build code and settings
(``graphrag_technical_support/build_indexes.py``), then queries them through the
same adapters and the same cited answer step as the MuSiQue graph arms
(``run_graph_comparison.ranker`` and ``score_queries``). Reports therefore pair
with the dense FINTRAC arm in ``run_evaluation.py``: same questions, answer
model, prompt, encoder and five-passage budget.

The indexes hold article text (entity descriptions and chunks), so they stay in
the local corpus cache beside the snapshot, under a directory named by the
snapshot's digest. A re-pinned snapshot gets a fresh directory and needs a new
build. Nothing here is committed.

Settings are RI #4's: LightRAG at its defaults (300-token chunks, 50 overlap,
one gleaning pass) queried in ``mix`` mode with top_k 40; HippoRAG 2 through
atlas-rag, entity-relation stage only, no concepts or events. Atlas-rag names
its files by a dataset keyword; the build and the query both use RI #4's
``"musique"`` keyword, which is only a file-name prefix here (atlas-rag treats
every keyword the same at query time).

Cost: building calls the extraction model for every chunk. Expect on the order
of 1,500-2,500 calls for LightRAG and about 600 for HippoRAG 2, at RI #4's
default 80 requests a minute. Querying adds one or two model calls per question
for retrieval (LightRAG keyword extraction, HippoRAG 2 triple filtering) on top
of the one answer call.

Examples
--------
From the repository root::

    $ export PYTHONPATH=aieng-advanced-rag
    $ LAB=implementations/cross_document_synthesis
    $ python $LAB/run_fintrac_graph.py build --backend lightrag
    $ python $LAB/run_fintrac_graph.py build --backend hipporag2
    $ python $LAB/run_fintrac_graph.py query --live --backend lightrag --corpus fintrac-test \\
          --output 'Arm Store/ri2-cross-corpus/fintrac-test/lightrag.json'

``query --build-missing`` builds the index first when it is absent. Without
``--live``, ``query`` prints the scores of a saved report.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType
from typing import Any

from aieng.advanced_rag import spend
from aieng.advanced_rag.models import ModelSet, choose_models
from run_benchmark import experiment_spec, open_report
from run_graph_comparison import ranker, score_queries
from synthesis_lab.corpora import FINTRAC_SPLITS, Corpus, load_corpus
from synthesis_lab.fintrac_graph import (
    GRAPH_METHODS,
    HANDOFF,
    ORIGINAL_BUILD_MODEL,
    fintrac_graph_dir,
    graph_arm,
)
from synthesis_lab.graph_release import hippo_mapping, light_mapping
from synthesis_lab.runtime import MODEL, MODEL_REVISION, write_json


LAB = Path(__file__).resolve().parent
RI4 = LAB.parent / "graphrag_technical_support"


def builder() -> ModuleType:
    """Import RI #4's build script, which lives outside the package."""
    if str(RI4) not in sys.path:
        sys.path.append(str(RI4))
    import build_indexes  # noqa: PLC0415 - RI #4 script, optional graph extras

    return build_indexes


def index_dir(corpus: Corpus, backend: str, model: str | None = None) -> Path:
    """Return the directory of one backend's index over this snapshot, by build model."""
    return fintrac_graph_dir(corpus.provenance["corpus_sha256"], backend, model)


def describe(directory: Path, backend: str, corpus: Corpus, build_model: str, cost: dict[str, Any]) -> dict[str, Any]:
    """Verify the built index covers every passage and record what produced it."""
    bi = builder()
    settings: dict[str, Any] = {
        "method": backend,
        "model": build_model,
        "encoder": MODEL,
        "embedding_model": MODEL,
        # The build encoder is loaded by name; only the query encoder is revision-pinned.
        "embedding_revision": None,
        "query_embedding_revision": MODEL_REVISION,
    }
    if backend == "hipporag2":
        mapping = hippo_mapping(directory, corpus)
        settings.update(
            implementation="atlas-rag",
            keyword=bi.HIPPORAG_KEYWORD,
            stages="entity_relation",
            include_concept=False,
            include_events=False,
        )
        engine = "atlas-rag"
    else:
        mapping = light_mapping(directory, corpus)
        settings.update(
            implementation="LightRAG",
            mode="mix",
            top_k=40,
            chunk_tokens=bi.LIGHTRAG_CHUNK_TOKENS,
            overlap=bi.LIGHTRAG_CHUNK_OVERLAP,
            gleaning="default",
        )
        engine = "lightrag"
    passage_ids = [p.passage_id for p in corpus.passages]
    return {
        "backend": engine,
        "producer_backend": backend,
        "producer": "cross_document_synthesis/run_fintrac_graph.py",
        "producer_revision": hashlib.sha256(Path(bi.__file__).read_bytes() + Path(__file__).read_bytes()).hexdigest(),
        "corpus_revision": corpus.provenance["revision"],
        "corpus_sha256": corpus.provenance["corpus_sha256"],
        "passage_ids": passage_ids,
        "retriever_id_map": mapping,
        "settings": settings,
        "index_coverage": {
            "complete": set(mapping.values()) == set(passage_ids),
            "represented_passages": len(set(mapping.values())),
            "missing_passage_ids": sorted(set(passage_ids) - set(mapping.values())),
            "allow_incomplete": False,
        },
        "index_build_cost": cost,
    }


def cached_cost(cache_path: Path, model: str, label: str) -> dict[str, Any]:
    """Total the calls and tokens a build's response cache holds for one model.

    Each row is one distinct extraction request with the usage it was billed, so
    this is the cost of a cold build. Retried or repeated requests share a row, so
    it can undercount the provider bill slightly. Fields the cache does not keep
    (empty responses, failed attempts, call time) are ``None``.
    """
    with contextlib.closing(sqlite3.connect(f"file:{cache_path}?mode=ro", uri=True)) as db:
        calls, prompt, completion = db.execute(
            "SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0) "
            "FROM responses WHERE model = ?",
            (model,),
        ).fetchone()
    return {
        "label": label,
        "calls": calls,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "cache_hits": 0,
        "empty_responses": None,
        "failed_attempts": None,
        "call_seconds": None,
    }


def resumed_cost(cost: dict[str, Any], cache_path: Path, *, already_processed: int) -> dict[str, Any]:
    """Report a resumed LightRAG build's whole cost from its response cache.

    LightRAG skips documents an earlier run already processed, without asking the
    model or the cache, so the run's own ledger counts only the documents left.
    When an earlier run did any of the work (or all of it, then failed before
    writing its record), the cache totals stand in as ``cost``, and this run's
    ledger moves to ``cost_this_run``.
    """
    if already_processed == 0 or not cache_path.is_file():
        return cost | {"cost_source": "this_run"}
    total = cached_cost(cache_path, cost["model"], cost["cost"]["label"])
    passages = cost["passages"]
    return cost | {
        "cost": total,
        "cost_this_run": cost["cost"],
        "cost_source": "response_cache",
        "processed_before_this_run": already_processed,
        "calls_per_passage": round(total["calls"] / passages, 2),
        "tokens_per_passage": round(total["total_tokens"] / passages, 1) if total["calls"] else None,
    }


def build(
    backend: str,
    *,
    model: str | None = None,
    workers: int | None = None,
    rpm: int | None = None,
    batch: int | None = None,
    parallel_insert: int | None = None,
) -> Path:
    """Build one backend's index over every FINTRAC passage and write its handoff record.

    A partial build is safe to repeat: RI #4's response cache turns repeated
    extraction calls into hits, and the LightRAG build re-indexes documents a
    killed run left incomplete.
    """
    if backend not in GRAPH_METHODS:
        raise ValueError(f"unknown graph backend: {backend}")
    bi = builder()
    # Every split shares the snapshot's passages; build once over all of them.
    corpus = load_corpus("fintrac", None)
    settings = argparse.Namespace(
        model=bi.build_model(model),
        workers=workers or bi.DEFAULT_WORKERS,
        rpm=rpm or bi.DEFAULT_RPM,
        batch=batch or bi.DEFAULT_BATCH,
        parallel_insert=parallel_insert,
    )
    # Each build model gets its own folder, response caches included.
    directory = index_dir(corpus, backend, settings.model)
    # Keep the build's response caches beside the FINTRAC indexes, not in MuSiQue's.
    bi.work_root = lambda: directory.parent
    passages = list(corpus.passages)
    existing = directory / HANDOFF
    if existing.is_file():
        built_with = json.loads(existing.read_text()).get("settings", {}).get("model")
        if built_with != settings.model:
            raise SystemExit(
                f"{directory} holds an index built with {built_with}; refusing to rebuild it with "
                f"{settings.model}. Delete it first (fintrac_graph.remove_index) if that is intended."
            )
    # Builds count against ADVANCED_RAG_SPEND_LIMIT_USD like every other live run.
    spend.session()
    began = time.perf_counter()
    statuses: dict[str, int] | None = None
    with bi.exclusive(directory):
        (directory / HANDOFF).unlink(missing_ok=True)
        # Documents an earlier run finished cost this run nothing; see resumed_cost.
        already_processed = bi.document_statuses(directory).get("processed", 0) if backend == "lightrag" else 0
        if backend == "lightrag":
            ledger, statuses = asyncio.run(bi.build_lightrag(passages, directory, settings))
            processed = statuses.get("processed", 0)
            if processed != len(passages):
                raise SystemExit(
                    f"LightRAG processed {processed} of {len(passages)} passages: {statuses}. "
                    "Run it again: the response cache makes the retry cheap."
                )
            problems = bi.index_problems(directory, {p.passage_id for p in passages})
            if problems:
                raise SystemExit("LightRAG's stores disagree:\n  " + "\n  ".join(problems[:20]) + "\nRun it again.")
        else:
            ledger = bi.build_hipporag2(passages, directory, settings)
        cost = bi.report(
            backend,
            ledger,
            model=settings.model,
            passages=len(passages),
            seconds=time.perf_counter() - began,
            total=len(passages),
            rpm=settings.rpm,
        )
        if statuses is not None:
            cost["document_statuses"] = statuses
            cost = resumed_cost(
                cost, directory.parent / "responses-lightrag.sqlite", already_processed=already_processed
            )
        write_json(directory / HANDOFF, describe(directory, backend, corpus, settings.model, cost))
    print(json.dumps(cost, indent=2))
    print(f"Built {backend} over {len(passages)} FINTRAC passages at {directory}")
    return directory


def load_index(corpus: Corpus, backend: str, model: str | None = None) -> tuple[Path, dict[str, Any]]:
    """Return a finished index and its record, refusing one built from another snapshot."""
    directory = index_dir(corpus, backend, model)
    handoff = directory / HANDOFF
    if not handoff.is_file():
        raise SystemExit(
            f"No finished {backend} index for this FINTRAC snapshot at {directory}. "
            f"Run `run_fintrac_graph.py build --backend {backend} --model <model>`, or pass --build-missing."
        )
    metadata: dict[str, Any] = json.loads(handoff.read_text())
    if metadata.get("corpus_sha256") != corpus.provenance["corpus_sha256"] or metadata.get("passage_ids") != [
        p.passage_id for p in corpus.passages
    ]:
        raise ValueError("graph index was built from a different FINTRAC snapshot; rebuild it")
    if not metadata.get("index_coverage", {}).get("complete"):
        raise ValueError("graph index does not cover every FINTRAC passage; rebuild it")
    return directory, metadata


async def query(
    backend: str,
    corpus_name: str,
    output: Path,
    *,
    workers: int = 4,
    models: ModelSet | None = None,
    index_model: str | None = None,
) -> dict[str, Any]:
    """Answer every selected question from the graph ranking and save a report.

    The report has ``run_benchmark``'s shape. ``index_model`` picks the index by its
    build model. The report's method is the arm name: ``<backend>`` for the original
    build model and ``<backend>@<model>`` for any other, so indexes built with
    different models report, pair and plot as separate arms.
    """
    models = models or choose_models()
    corpus = load_corpus(corpus_name, None)
    directory, metadata = load_index(corpus, backend, index_model)
    graph_sources = sorted((LAB.parents[1] / "aieng-advanced-rag/aieng/advanced_rag/graphrag").rglob("*.py"))
    record = {k: v for k, v in metadata.items() if k not in {"passage_ids", "retriever_id_map"}}
    spec = experiment_spec(corpus, backend, models=models) | {
        "retrieval_source_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in graph_sources)).hexdigest(),
        "workers": workers,
        "implementation": metadata["settings"]["implementation"],
        "index_sha256": hashlib.sha256((directory / HANDOFF).read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "producer": record,
        "graph_settings": metadata["settings"],
        "index_coverage": metadata["index_coverage"],
        "method": graph_arm(backend, metadata["settings"]["model"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    report = open_report(output, spec)
    if report["completed"]:
        return report
    spend.session()
    report["produced_by"] = {"model": models.generation.model, "model_roles": models.as_dict()}
    report["index_build_cost"] = metadata.get("index_build_cost")
    report["index_cost_status"] = "reported" if report["index_build_cost"] is not None else "unavailable"
    # Query-time storage writes must never change the built index.
    with tempfile.TemporaryDirectory(prefix="ri2-fintrac-graph-", dir=directory.parent) as temporary:
        query_directory = Path(temporary) / "index"
        shutil.copytree(directory, query_directory)
        session = await ranker(query_directory, metadata, models=models)
        try:
            return await score_queries(corpus, session.rank, report, output, workers=workers, models=models)
        finally:
            await session.close()


def main() -> None:
    """Build an index, or run and score one graph arm."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    make = commands.add_parser("build", help="Build one index over the FINTRAC snapshot (model calls)")
    make.add_argument("--backend", choices=GRAPH_METHODS, required=True)
    make.add_argument("--model", help="Build model (default: ADVANCED_RAG_EXTRACTION_MODEL, then RI #4's)")
    make.add_argument("--workers", type=int)
    make.add_argument("--rpm", type=int, help="Requests a minute (default: RI #4's 80)")
    make.add_argument("--batch", type=int, help="HippoRAG 2 extraction batch size")
    make.add_argument("--parallel-insert", type=int, help="LightRAG documents processed at once")

    run = commands.add_parser("query", help="Answer a FINTRAC split from a built index")
    run.add_argument("--live", action="store_true", help="Call models; without it, print a saved report")
    run.add_argument("--backend", choices=GRAPH_METHODS, required=True)
    run.add_argument(
        "--index-model",
        default=ORIGINAL_BUILD_MODEL,
        help=f"Build model of the index to query, its folder name (default: {ORIGINAL_BUILD_MODEL})",
    )
    run.add_argument("--corpus", choices=tuple(FINTRAC_SPLITS), default="fintrac-test")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--build-missing", action="store_true", help="Build the index first when it is absent")
    args = parser.parse_args()

    if args.command == "build":
        try:
            build(
                args.backend,
                model=args.model,
                workers=args.workers,
                rpm=args.rpm,
                batch=args.batch,
                parallel_insert=args.parallel_insert,
            )
        finally:
            print(spend.report())
        return
    if args.workers < 1:
        parser.error("workers must be positive")
    if not args.live:
        report = json.loads(args.output.read_text())
    else:
        if args.build_missing:
            corpus = load_corpus(args.corpus, None)
            if not (index_dir(corpus, args.backend, args.index_model) / HANDOFF).is_file():
                build(args.backend, model=args.index_model)
        models = choose_models(show=True)
        try:
            report = asyncio.run(
                query(
                    args.backend,
                    args.corpus,
                    args.output,
                    workers=args.workers,
                    models=models,
                    index_model=args.index_model,
                )
            )
        finally:
            print(spend.report())
    print(json.dumps({k: report.get(k) for k in ("completed", "coverage_complete", "scores")}, indent=2))


if __name__ == "__main__":
    main()

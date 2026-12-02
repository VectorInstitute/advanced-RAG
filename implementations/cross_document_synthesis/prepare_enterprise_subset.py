"""Prepare the EnterpriseRAG-Bench subset for RI #2 notebooks and benchmark runs.

Run once, ahead of the session, inside a compute allocation:

    python implementations/cross_document_synthesis/prepare_enterprise_subset.py

It chunks the subset, writes the passage support labels, embeds every passage
with the pinned bge-small encoder into the same vector cache that
``run_benchmark.py --corpus enterprise-rag-subset`` reads, and records a
dense-only retrieval baseline so live runs have a no-model reference.
No model calls are made.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


LAB = Path(__file__).resolve().parent
sys.path[:0] = [str(LAB.parents[1] / "aieng-advanced-rag"), str(LAB)]

import numpy as np  # noqa: E402
from synthesis_lab.enterprise import NAME, doc_recall, load_enterprise_subset  # noqa: E402
from synthesis_lab.evaluation import question_scores  # noqa: E402
from synthesis_lab.runtime import DEFAULT_CACHE, write_json  # noqa: E402
from synthesis_lab.vectors import corpus_vectors  # noqa: E402


KS = (1, 3, 5, 10, 20)


def main() -> None:
    """Build labels, vectors and the dense baseline record."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE.parent / "ri2-complete")
    parser.add_argument("--output", type=Path, default=LAB / "outputs" / NAME)
    args = parser.parse_args()

    subset = load_enterprise_subset()
    corpus = subset.corpus
    print(
        f"{len(corpus.passages)} passages, {len(corpus.questions)} scorable + {len(subset.unanswerable)} unanswerable"
    )
    docs, encode, manifest = corpus_vectors(corpus, args.cache_dir)
    print("Vectors:", args.cache_dir / "vectors" / NAME, "| sha256", manifest["sha256"][:12])

    ids = [p.passage_id for p in corpus.passages]
    rows = []
    for q in (*corpus.questions, *subset.unanswerable):
        scores = docs @ np.asarray(encode([q.question])[0], dtype=np.float32)
        ranked = [ids[i] for i in np.argsort(-scores)[: max(KS)]]
        row: dict[str, Any] = {"question_id": q.question_id, "category": q.category, "ranked_ids": ranked}
        if q.supporting_ids:
            gold = subset.gold_docs[q.question_id]
            row |= {f"doc_recall_at_{k}": doc_recall(gold, ranked, k) for k in KS}
            m = question_scores(q, {"retrieved_ids": ranked, "abstained": True})
            row |= {key: m[key] for key in m if key.startswith(("recall_at", "all_supports_at"))}
        rows.append(row)

    scored = [r for r in rows if "doc_recall_at_5" in r]
    summary = {key: round(float(np.mean([r[key] for r in scored])), 3) for key in scored[0] if "_at_" in key}
    write_json(
        args.output / "dense_baseline.json",
        {"provenance": corpus.provenance, "vectors": manifest, "summary": summary, "records": rows},
    )
    write_json(
        args.output / "support_labels.json",
        {
            "provenance": corpus.provenance,
            "method": "per answer fact, the gold-document chunk with most content-word overlap; "
            "every gold document keeps at least its best chunk",
            "questions": subset.labels,
            "unanswerable": [q.question_id for q in subset.unanswerable],
        },
    )
    print("Dense baseline over", len(scored), "answerable questions:")
    for k in KS:
        print(
            f"  @{k:<2}  doc recall {summary[f'doc_recall_at_{k}']:.3f}"
            + (f" | chunk recall {summary[f'recall_at_{k}']:.3f}" if f"recall_at_{k}" in summary else "")
        )
    print("Wrote", args.output)


if __name__ == "__main__":
    main()

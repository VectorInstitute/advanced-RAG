"""Build a 100-document, hard-negative subset of EnterpriseRAG-Bench.

Source: https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench (MIT).

Design (so the small corpus behaves like the real 512k-doc one):

1. Gold docs. Questions are sampled per category and *every* gold document of a
   kept question is included, so each question stays answerable.
2. Hard negatives. For each question, BM25 over the FULL corpus pulls the top
   candidates; those are reranked with a dense embedder (bge-small) and the two
   rankings are fused (RRF). The highest-ranked non-gold docs are added
   round-robin across questions. These are the documents a real retriever would
   confuse with the answer, including for `info_not_found` questions, where they
   test abstention.
3. Random background. The remaining slots are filled with random docs, drawn in
   proportion to each source's share of the corpus.

Near-exact copies of a gold doc (embedding cosine >= NEAR_DUP_COS) are not
used as negatives: they likely contain the answer too and would be label noise.

Usage:
    python scripts/build_enterprise_rag_subset.py \
        --documents path/to/documents.parquet \
        --questions path/to/questions.parquet
(Without the flags the parquet files are fetched via huggingface_hub; the
documents file is ~1.4 GB. The BM25 pass takes a few minutes on 8 CPU cores.)
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp
import yaml
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import HashingVectorizer


Row = dict[str, Any]

REPO = "onyx-dot-app/EnterpriseRAG-Bench"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "enterprise_rag_bench_subset"
EMBEDDER = "BAAI/bge-small-en-v1.5"

# Questions per category. high_level is skipped: it has no gold docs and needs
# the whole corpus for a broad answer.
QUOTAS = {
    "basic": 6,
    "semantic": 5,
    "intra_document_reasoning": 2,
    "constrained": 2,
    "conflicting_info": 2,
    "miscellaneous": 1,
    "project_related": 1,
    "completeness": 1,
    "info_not_found": 4,
}
TOTAL_DOCS = 100
GOLD_BUDGET = 32
N_RANDOM = 13  # background docs; the rest of the budget goes to hard negatives
BM25_POOL = 200  # BM25 candidates per question passed to the dense reranker
NEAR_DUP_COS = 0.97
K1, B = 1.2, 0.75

VEC = HashingVectorizer(n_features=2**22, alternate_sign=False, norm=None, stop_words="english", dtype=np.float32)


def fetch(name: str) -> str:
    """Download one parquet split of the dataset and return its local path."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    return hf_hub_download(REPO, f"data/{name}/test.parquet", repo_type="dataset")


def _hash(texts: list[str]) -> sp.csr_matrix:
    return VEC.transform(texts)


def bm25_top(docs_path: str, queries: list[str], k: int) -> tuple[list[str], np.ndarray]:
    """Return doc_ids and, per query, the row indices of the top-k BM25 docs."""
    pf = pq.ParquetFile(docs_path)
    ids: list[str] = []
    texts: list[str] = []
    for batch in pf.iter_batches(batch_size=20_000, columns=["doc_id", "title", "content"]):
        d = batch.to_pydict()
        ids += d["doc_id"]
        texts += [f"{t or ''}\n{c or ''}" for t, c in zip(d["title"], d["content"])]
    chunks = [texts[i : i + 10_000] for i in range(0, len(texts), 10_000)]
    tf = sp.vstack(Parallel(n_jobs=-1)(delayed(_hash)(c) for c in chunks)).tocsc()
    del texts, chunks

    n = tf.shape[0]
    dl = np.asarray(tf.sum(axis=1)).ravel()
    norm = K1 * (1 - B + B * dl / dl.mean())
    q = VEC.transform(queries)
    cols = np.unique(q.indices)
    sub = tf[:, cols].tocoo()
    df = np.bincount(sub.col, minlength=len(cols))
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
    w = sub.data * (K1 + 1) / (sub.data + norm[sub.row]) * idf[sub.col]
    weights = sp.csr_matrix((w, (sub.row, sub.col)), shape=(n, len(cols)))
    qb = (q[:, cols] > 0).astype(np.float32)  # binary query-term matrix
    scores = (qb @ weights.T).toarray()  # (n_queries, n_docs)
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.take_along_axis(scores, top, 1).argsort(axis=1)[:, ::-1]
    return ids, np.take_along_axis(top, order, 1)


def main() -> None:  # noqa: PLR0912, PLR0915 - linear build pipeline
    """Select questions, mine negatives, and write the subset."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--documents")
    ap.add_argument("--questions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    questions = pq.read_table(args.questions or fetch("questions")).to_pylist()
    docs_path = args.documents or fetch("documents")

    # --- 1. questions + complete gold sets ----------------------------------------
    by_type: dict[str, list[Row]] = {}
    for q in sorted(questions, key=lambda q: q["question_id"]):
        by_type.setdefault(q["question_type"], []).append(q)
    gold: set[str] = set()
    picked: list[Row] = []
    order = sorted(QUOTAS, key=lambda t: -max(len(q["expected_doc_ids"]) for q in by_type[t]))
    for qtype in order:
        pool = by_type[qtype][:]
        rng.shuffle(pool)
        n = 0
        for q in pool:
            if n == QUOTAS[qtype]:
                break
            new = set(q["expected_doc_ids"]) - gold
            if len(gold) + len(new) > GOLD_BUDGET:
                continue
            gold |= new
            picked.append(q)
            n += 1
    picked.sort(key=lambda q: q["question_id"])
    print(f"{len(picked)} questions, {len(gold)} gold docs")

    # --- 2. hard negatives: BM25 pool over the full corpus -> dense rerank -> RRF --
    all_ids, top = bm25_top(docs_path, [q["question"] for q in picked], BM25_POOL)
    cand_ids = {all_ids[i] for row in top for i in row} | gold
    # Fetch candidate texts (dedupe: the source repeats 4 doc_ids; keep the first).
    cand: dict[str, Row] = {}
    for d in pq.read_table(docs_path, filters=pc.field("doc_id").isin(sorted(cand_ids))).to_pylist():
        cand.setdefault(d["doc_id"], d)

    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    model = SentenceTransformer(EMBEDDER, device="cpu")
    cid = sorted(cand)
    pos = {d: i for i, d in enumerate(cid)}
    demb = model.encode(
        [f"{cand[d]['title']}\n{cand[d]['content']}" for d in cid],
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=True,
    )
    qemb = model.encode(
        ["Represent this sentence for searching relevant passages: " + q["question"] for q in picked],
        normalize_embeddings=True,
    )

    ranked: list[list[str]] = []
    for qi, q in enumerate(picked):
        cand_pool = list(dict.fromkeys(all_ids[i] for i in top[qi]))
        bm25_rank = {d: r for r, d in enumerate(cand_pool)}
        sims = demb[[pos[d] for d in cand_pool]] @ qemb[qi]
        dense_rank = {cand_pool[j]: r for r, j in enumerate(np.argsort(-sims))}
        rrf = {d: 1 / (60 + bm25_rank[d]) + 1 / (60 + dense_rank[d]) for d in cand_pool}
        g = [pos[x] for x in q["expected_doc_ids"]]
        keep = []
        for d in sorted(cand_pool, key=lambda d: -rrf[d]):
            if d in gold:
                continue
            if g and float((demb[g] @ demb[pos[d]]).max()) >= NEAR_DUP_COS:
                continue  # near-copy of a gold doc: likely also contains the answer
            keep.append(d)
        ranked.append(keep)

    n_hard = TOTAL_DOCS - len(gold) - N_RANDOM
    hard: list[str] = []
    hard_by_q: dict[str, list[str]] = {q["question_id"]: [] for q in picked}
    depth = 0
    while len(hard) < n_hard:
        for q, lst in zip(picked, ranked):
            if depth < len(lst) and lst[depth] not in hard and lst[depth] not in gold and len(hard) < n_hard:
                hard.append(lst[depth])
                hard_by_q[q["question_id"]].append(lst[depth])
        depth += 1

    # --- 3. random background, stratified by source ------------------------------
    meta = pq.read_table(docs_path, columns=["doc_id", "source_type"])
    srcs = meta.column("source_type").to_pylist()
    taken = gold | set(hard)
    by_src: dict[str, list[str]] = {}
    for i, s in zip(all_ids, srcs):
        if i not in taken:
            by_src.setdefault(s, []).append(i)
    counts = Counter(srcs)
    raw = {s: N_RANDOM * c / len(srcs) for s, c in counts.items()}
    alloc = {s: int(v) for s, v in raw.items()}
    for s in sorted(raw, key=lambda s: raw[s] - alloc[s], reverse=True)[: N_RANDOM - sum(alloc.values())]:
        alloc[s] += 1
    rand: set[str] = set()
    for s, k in alloc.items():
        rand |= set(rng.sample(sorted(set(by_src[s])), k))

    # --- write ----------------------------------------------------------------------
    role = {**dict.fromkeys(rand, "random"), **dict.fromkeys(hard, "hard_negative"), **dict.fromkeys(gold, "gold")}
    assert len(role) == TOTAL_DOCS, len(role)
    rest = set(role) - set(cand)
    for d in pq.read_table(docs_path, filters=pc.field("doc_id").isin(sorted(rest))).to_pylist():
        cand.setdefault(d["doc_id"], d)
    docs = [{**cand[d], "role": role[d]} for d in sorted(role)]
    assert len(docs) == TOTAL_DOCS

    questions_out = [{**q, "hard_negative_doc_ids": hard_by_q[q["question_id"]]} for q in picked]
    manifest = {
        "source": f"https://huggingface.co/datasets/{REPO}",
        "license": "MIT",
        "seed": args.seed,
        "embedder": EMBEDDER,
        "n_documents": len(docs),
        "documents_by_role": dict(Counter(role.values())),
        "documents_by_source": dict(Counter(d["source_type"] for d in docs)),
        "n_questions": len(picked),
        "questions_by_type": dict(Counter(q["question_type"] for q in picked)),
    }
    write_markdown(args.out, docs, questions_out, manifest)
    print(json.dumps(manifest, indent=2))


def _md(meta: Row, body: str) -> str:
    """Render a Markdown file with YAML frontmatter."""
    front = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=10_000)
    return f"---\n{front}---\n\n{body.rstrip()}\n"


def write_markdown(out: Path, docs: list[Row], questions: list[Row], manifest: Row) -> None:
    """Write one .md per document and per question, plus manifest.md.

    Metadata lives in YAML frontmatter; the body is plain Markdown. Question
    bodies use fixed headings: `## Question`, `## Gold answer`, `## Answer facts`.
    """
    for sub in ("documents", "questions"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for old in (out / sub).glob("*.md"):
            old.unlink()
    for d in docs:
        meta = {k: d[k] for k in ("doc_id", "source_type", "role", "title")}
        (out / "documents" / f"{d['doc_id']}.md").write_text(_md(meta, f"# {d['title']}\n\n{d['content']}"))
    for q in questions:
        meta = {
            k: list(q[k]) if k.endswith(("_ids", "_types")) else q[k]
            for k in ("question_id", "question_type", "source_types", "expected_doc_ids", "hard_negative_doc_ids")
        }
        facts = "\n".join(f"- {f}" for f in q["answer_facts"]) or "_None._"
        body = f"## Question\n\n{q['question']}\n\n## Gold answer\n\n{q['gold_answer']}\n\n## Answer facts\n\n{facts}"
        (out / "questions" / f"{q['question_id']}.md").write_text(_md(meta, body))

    def table(title: str, counts: dict[str, int]) -> str:
        rows = "\n".join(f"| {k} | {v} |" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
        return f"## {title}\n\n| | count |\n|---|---|\n{rows}"

    body = "\n\n".join(
        [
            "# Subset manifest",
            table("Documents by role", manifest["documents_by_role"]),
            table("Documents by source", manifest["documents_by_source"]),
            table("Questions by type", manifest["questions_by_type"]),
        ]
    )
    (out / "manifest.md").write_text(_md(manifest, body))


if __name__ == "__main__":
    main()

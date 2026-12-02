# RI #2 on the EnterpriseRAG-Bench subset

The 100-document subset in `data/enterprise_rag_bench_subset/` is wired into RI #2 as the corpus
`enterprise-rag-subset`. It uses the same `Corpus` / `Passage` / `Question` contract, encoder, vector
cache and scorer as MuSiQue, so every method and `run_benchmark.py` work on it unchanged.

## One-time preparation (already run; repeat after editing the subset or chunking)

```bash
python implementations/cross_document_synthesis/prepare_enterprise_subset.py
```

This makes no model calls and takes about a minute on CPU. It writes:

| Output | Contents |
| --- | --- |
| `Arm Store/ri2-complete/vectors/enterprise-rag-subset/` | 695 × 384 bge-small vectors, digest-checked by `corpus_vectors` |
| `outputs/enterprise-rag-subset/support_labels.json` | The gold chunks chosen for each question, with their fact-overlap scores |
| `outputs/enterprise-rag-subset/dense_baseline.json` | Dense-only rankings and recall, the reference for any method gain |

## How the data was shaped

- **Passages.** Each document is cut into 1,200-character windows with 200 characters of overlap,
  which fits bge-small's 512-token limit. That gives 695 passages with IDs `erb::<doc_id>::<chunk>`.
  The doc title is prepended at embed and answer time, as for MuSiQue.
- **Supports.** For each answer fact, the gold-doc chunk with the most content-word overlap counts
  as the support, and every gold doc keeps at least one chunk. `recall_at_k` is passage-level;
  `doc_recall` in `synthesis_lab/enterprise.py` gives the document-level view.
- **Questions.** 20 questions are scored. The 4 `info_not_found` questions have no gold docs, which
  RI #2's scorer cannot divide by, so they are exposed as `subset.unanswerable` for an abstention check.
- **Answers.** The gold answers are long-form sentences, so EM is close to 0 by design. Read token F1
  and recall instead.

## Dense baseline (no model)

| k | 1 | 3 | 5 | 10 | 20 |
| --- | --- | --- | --- | --- | --- |
| doc recall | 0.44 | 0.52 | 0.65 | 0.75 | 0.86 |
| chunk recall | – | – | 0.44 | 0.55 | 0.70 |

Doc recall@5 is lower than the subset README's 0.77 because that number came from whole, truncated
docs; here, chunks of the same hard-negative doc compete for the five slots. With 20 questions,
one question is worth 5 points.

## Using it in the notebooks

In any notebook cell that builds the toy or synthetic corpus, replace it with:

```python
from synthesis_lab.enterprise import enterprise_inputs, doc_id
subset, vectors, encode = enterprise_inputs()
corpus = subset.corpus            # .passages, .questions, as in synthetic_corpus()
```

| Notebook | What to swap |
| --- | --- |
| `01_query_decomposition` | The worked example replays MuSiQue. Use the full run below with `--method decomposition` |
| `02_agentic_retrieval` | `toy_passages, toy_vectors, toy_encode` → `corpus.passages, vectors, encode` in `MusiqueTools(...)`, and use `corpus.questions[i].question` |
| `03_ircot` / `99_starter_agent` | `corpus, vectors, encode = synthetic_corpus()` → the three lines above; score with `question_scores(corpus.questions[i], ...)` |
| `04_graphrag_head_to_head` | **Not ready.** The graph release is MuSiQue-only (`graph_release.py`); building an enterprise graph is a separate job |
| `05_decision_grid` | Reads saved summaries; add the enterprise reports once the full runs exist |

## Full runs (live, through the Vector proxy; 20 questions each)

```bash
cd implementations/cross_document_synthesis
for m in dense decomposition ircot; do
  python run_benchmark.py --live --corpus enterprise-rag-subset --method "$m" --per-category 0 \
    --output "../../Arm Store/ri2-experiments/erb_${m}.json"
done
```

Runs resume per question and refuse a mismatched configuration, so use a new `--output` when you
change a method.

## Caveats

- Most questions are single-document. Only 5 need two or more docs (`project_related`, `constrained`,
  `conflicting_info` ×2, `completeness` with 8 docs). Read multi-hop gains on that group, not overall.
- The support labels come from a lexical heuristic. Check `support_labels.json` before you
  trust passage-level recall on a particular question.
- Benchmark text must not end up in training data (see the dataset card).

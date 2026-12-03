# RI #2 run commands

Every command runs from the repository root, inside a compute allocation on a
Slurm cluster. Commands marked **live** call models through the Vector proxy and
cost money; everything else replays saved reports and makes no model calls.

The output paths under `Arm Store/ri2-cross-corpus/` are the ones
[06_cross_corpus_comparison.ipynb](06_cross_corpus_comparison.ipynb) reads, so
the notebook picks up any arm you run with these commands.

## 0. Environment

```bash
cd ~/advanced-RAG_Scotia-One
export PYTHONPATH=aieng-advanced-rag

# Credentials: onboarding exports OPENAI_API_KEY and
# OPENAI_BASE_URL=https://proxy.vectorinstitute.ai/v1; VECTOR_PROXY_API_KEY in
# the environment or the repository .env also works.

# Optional model and spend controls
export ADVANCED_RAG_MODEL_FAMILY=onprem        # Qwen, as in the recorded runs
export ADVANCED_RAG_SPEND_LIMIT_USD=20         # stop live runs past this amount
# export ADVANCED_RAG_CORPUS_CACHE=/path/to/corpora   # where downloads and snapshots go

# Reference artifacts used by notebooks 01-05 and 99 in replay mode
python scripts/fetch_reference_artifacts.py implementations/cross_document_synthesis/reference-artifacts.json
```

Shorthand used below:

```bash
LAB=implementations/cross_document_synthesis
STORE='Arm Store/ri2-cross-corpus'
```

## 1. Replay the committed results (no model calls)

```bash
# Rebuild outputs/evaluation/{summary,graphrag/summary,corrective/summary}.json
# and outputs/validation/graph_release.json from the committed reports
python $LAB/build_summaries.py

# Score the committed predictions on the shared 300 MuSiQue questions
python $LAB/run_shared_300.py

# Print a saved report's coverage and scores
python $LAB/run_benchmark.py --corpus musique --output $LAB/outputs/evaluation/musique_ircot.json
```

## 2. MuSiQue and NaturalQuestions (live)

`--per-category 10` is a 30-question MuSiQue smoke run (10 per hop count) or 10
NQ questions; `--per-category 0` runs all 1,000. `--shared-300` selects the
bootcamp's shared MuSiQue questions and ignores `--per-category`.

```bash
for corpus in musique nq; do
  for method in dense decomposition ircot; do
    python $LAB/run_benchmark.py --live --corpus $corpus --method $method \
      --per-category 10 --workers 4 \
      --output "$STORE/$corpus/$method.json"
  done
done
```

Correction arms (per-passage grading, then a rewrite and retry), with their own
dense control in an isolated response cache:

```bash
for method in dense graded-single-pass corrective; do
  python $LAB/run_benchmark.py --live --corpus musique --method $method \
    --shared-300 --workers 6 \
    --response-cache-dir 'Arm Store/ri2-corrective/responses' \
    --output "Arm Store/ri2-corrective/$method.json"
done
```

Graph arms (HippoRAG 2, LightRAG) use RI #4's prebuilt MuSiQue indexes. Install
them once:

```bash
RI4_INDEX_DIR="$HOME/ri4-indexes"
mkdir -p "$RI4_INDEX_DIR"
gh release download reference-ri4-bd05f7bb16c6 \
  --repo VectorInstitute/advanced-RAG --dir "$RI4_INDEX_DIR"
sed "s#https://github.com/VectorInstitute/advanced-RAG/releases/download/reference-ri4-bd05f7bb16c6/#file://$RI4_INDEX_DIR/#g" \
  implementations/graphrag_technical_support/reference-artifacts.json \
  > "$RI4_INDEX_DIR/local-manifest.json"
python -m aieng.advanced_rag.cache "$RI4_INDEX_DIR/local-manifest.json"
```

Then query them (`--per-hop 0` for all 1,000):

```bash
for backend in hipporag2 lightrag; do
  python $LAB/run_graph_comparison.py --live --backend $backend --per-hop 1 \
    --output "Arm Store/ri2-graph/$backend.json"
done
```

RI #4 released graph indexes for MuSiQue only. FINTRAC builds its own (section
4); MultiHop-RAG has no graph arms.

## 3. MultiHop-RAG news articles (live)

The query file is ODC-BY and downloads automatically. The article text is not
covered by that licence, so the loader requires a rights record naming who
approved its use. Download the pinned article file once to compute its digest:

```bash
mkdir -p ~/mhrag
curl -L -o ~/mhrag/corpus.json \
  https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82/corpus.json
SHA=$(sha256sum ~/mhrag/corpus.json | cut -d' ' -f1)

cat > ~/mhrag/ruling.json <<EOF
{"status": "approved",
 "scope": "multihop-rag-articles",
 "reference": "<approval ticket or owner>",
 "url": "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82/corpus.json",
 "sha256": "$SHA",
 "redistribution": "internal evaluation only; no article text committed"}
EOF
```

The loader checks that the fields are present, not that the approval is real.
Fill `reference` with an actual approval.

Run the arms. `--per-category 10` takes 10 each of inference, comparison and
temporal questions (30); `--per-category 0` takes all 2,255 answerable ones.

```bash
for method in dense decomposition ircot; do
  python $LAB/run_benchmark.py --live --corpus multihop-rag --method $method \
    --per-category 10 --workers 4 \
    --article-ruling ~/mhrag/ruling.json \
    --output "$STORE/multihop-rag/$method.json"
done
```

Each article is one passage and the encoder reads its first 512 tokens. Treat
retrieval numbers with that in mind (see the notebook's section 6).

## 4. FINTRAC strategic intelligence (live)

Build the local snapshot once with network access to `fintrac-canafe.canada.ca`,
then pin it. Commit the manifest the first build writes; it holds digests and
metadata, no article text.

```bash
python $LAB/build_fintrac_corpus.py --pin       # first build: fetch, pin, check questions
python $LAB/build_fintrac_corpus.py             # later: fetch and verify against the manifest
python $LAB/build_fintrac_corpus.py --offline   # re-check the cached snapshot, no network
python $LAB/build_fintrac_corpus.py --allow-drift   # report changed pages instead of failing
```

Corpus names are `fintrac-train` (80 answerable questions on 18 publications),
`fintrac-test` (60 on the other 9) and `fintrac` (both, plus 3 questions that
span the two). No publication appears in both splits. Tune on train; run test
once.

```bash
for method in dense decomposition ircot; do
  python $LAB/run_benchmark.py --live --corpus fintrac-test --method $method \
    --per-category 0 --workers 4 \
    --output "$STORE/fintrac-test/$method.json"
done
```

`--per-category 0` matters here: the default of 10 would cut the 28 single-doc
and 16 cross-doc test questions to 10 each.

The build also runs an answer audit: every answer marked `span`, `items` or
`title` in `questions.json` must be found in its evidence passages or
publication titles, so a page edit that changes an answer fails the build.

Graph arms (HippoRAG 2, LightRAG) build their own index over all 564 FINTRAC
passages with RI #4's build code and settings, once per pinned snapshot. The
index holds article text, so it stays beside the snapshot in the corpus cache
(`<cache>/corpora/fintrac/graph/<snapshot digest>/<backend>/`) and is never
committed. Building is the expensive step: on the order of 1,500-2,500
extraction calls for LightRAG and about 600 for HippoRAG 2. Querying then makes
one or two retrieval calls per question plus the usual answer call, and the
reports pair with dense in `run_evaluation.py`.

```bash
for backend in hipporag2 lightrag; do
  python $LAB/run_fintrac_graph.py build --backend $backend      # live: index build
  python $LAB/run_fintrac_graph.py query --live --backend $backend --corpus fintrac-test \
    --workers 4 --output "$STORE/fintrac-test/$backend.json"
done
```

`query --build-missing` builds the index first when it is absent. A re-pinned
snapshot has a new digest, so it needs a fresh build.

In notebooks, [01_construction_provenance_store_fintrac.ipynb](01_construction_provenance_store_fintrac.ipynb)
builds, validates and inspects the indexes (`RUN_EXPENSIVE = True` builds);
notebook 06 only queries indexes that already exist.

## 5. Replay and pair any set of arms (no model calls)

`run_evaluation.py` re-scores each report against the pinned annotations and
bootstraps paired differences against dense. It reloads each corpus to check
provenance, so MultiHop-RAG needs the ruling again and FINTRAC needs the
snapshot. Write to your arm store, not over `outputs/evaluation/summary.json`.

```bash
for corpus in multihop-rag fintrac-test; do
  python $LAB/run_evaluation.py \
    --reports "$STORE/$corpus/dense.json" \
              "$STORE/$corpus/decomposition.json" \
              "$STORE/$corpus/ircot.json" \
    --article-ruling ~/mhrag/ruling.json \
    --output "$STORE/$corpus/summary.json"
done
```

For FINTRAC, add `"$STORE/fintrac-test/hipporag2.json"` and
`"$STORE/fintrac-test/lightrag.json"` to `--reports` once those arms have run.
`--article-ruling` is ignored for corpora that don't need it. Add
`--corrective-reports dense.json graded-single-pass.json corrective.json` to
attach a matched MuSiQue correction cohort.

Export a report without corpus text or agent traces, for sharing. The exporter
takes no ruling, so it works for MuSiQue, NQ and FINTRAC reports only:

```bash
python $LAB/export_results.py --input "$STORE/fintrac-test/ircot.json" \
  --output "$STORE/fintrac-test/ircot.export.json"
```

## 6. Notebooks

```bash
jupyter lab implementations/cross_document_synthesis/
```

| Notebook | Runs offline | Live switch |
| --- | --- | --- |
| `01_query_decomposition` to `04_graphrag_head_to_head` | yes, from reference artifacts | `RUN_EXPENSIVE = True` |
| `05_decision_grid` | yes | none |
| `01_construction_provenance_store_fintrac` | reads existing FINTRAC graph indexes | `RUN_EXPENSIVE = True` builds missing ones |
| `06_cross_corpus_comparison` | yes for MuSiQue/NQ; new corpora need sections 3-4 above | `RUN_EXPENSIVE = True` runs missing arms |
| `99_starter_agent` | yes | `RUN_EXPENSIVE = True` |

In notebook 06, set `ARTICLE_RULING = Path.home() / "mhrag" / "ruling.json"` to
include MultiHop-RAG.

## 7. Tests

```bash
python -m pytest implementations/cross_document_synthesis/tests -q
python -m pytest aieng-advanced-rag/tests/aieng/advanced_rag/corpora -q
pre-commit run --all-files
```

## Other runners

```bash
# Dense control through the shared harness (retrieval only unless --answer)
python $LAB/run_dense_baseline.py --answer

# Decomposition on MuSiQue, 10 per hop (0 for all)
python $LAB/run_decomposition.py --live --per-hop 10

# The migrated ADK MuSiQue lab
python $LAB/run_agent_lab.py --live --output 'Arm Store/ri2-agent-lab/report.json'
```

Use a new output path whenever a setting changes: runs resume from completed
questions only when the configuration matches, and refuse otherwise.

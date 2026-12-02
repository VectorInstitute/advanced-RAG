# FINTRAC strategic intelligence corpus

27 FINTRAC publications (operational alerts, special bulletins, operational
briefs, sectoral and geographic advisories, and the 2018 terrorist financing
assessment) listed at <https://fintrac-canafe.canada.ca/intel/sintel-eng>,
split into section-level passages, with 98 questions for training and testing.

| Category | Train | Test | What it tests |
| --- | ---: | ---: | --- |
| `single-doc` | 46 | 30 | One fact from one publication |
| `cross-doc` | 10 | 6 | Bridge, comparison, aggregation and temporal questions across two publications |
| `null` | 4 | 2 | Plausible questions no publication answers (abstention) |

The split is fixed in `questions.json`: within each category, the 40% of IDs
with the lowest `sha256("fintrac-split-v1:<id>")` are test. Cross-document
questions reuse facts that also appear in single-document questions, so a
model tuned on the train split has seen some test evidence; hold out by
publication if you need a strict split.

## Build

From the repository root, with network access to `fintrac-canafe.canada.ca`:

```bash
export PYTHONPATH=aieng-advanced-rag
python implementations/cross_document_synthesis/build_fintrac_corpus.py --pin   # first time
python implementations/cross_document_synthesis/build_fintrac_corpus.py         # later: verify
```

The first command writes the snapshot (article text) to the shared corpus cache
(`$ADVANCED_RAG_CORPUS_CACHE/fintrac/snapshot.json`) and `manifest.json` here
(metadata and per-publication text digests, no article text). Commit the
manifest. Later builds refuse a snapshot whose text differs from the manifest;
`--allow-drift` reports the changed publications instead, and `--offline`
re-checks the cached snapshot.

Every evidence anchor must resolve inside its publication or the build fails
and names the question. Anchors are short locator phrases, not excerpts; the
loader maps each to the passage that holds its first occurrence.

## Run

```bash
python implementations/cross_document_synthesis/run_benchmark.py --live \
  --corpus fintrac-test --method dense --per-category 0 \
  --output 'Arm Store/ri2-fintrac/dense.json'
```

`fintrac-train`, `fintrac-test` and `fintrac` (both splits) are corpus names.
Null questions are excluded from benchmark runs because supporting-passage
recall is undefined for them; load them with
`fintrac.load_questions(..., include_null=True)` for abstention studies.

## Rights

Crown copyright, reproduced under the Government of Canada
[terms and conditions](https://www.canada.ca/en/transparency/terms.html):
non-commercial reproduction is permitted with the full title, the author, a link
to the source and due diligence on accuracy. Commercial redistribution needs
written permission from FINTRAC. Article text therefore stays in the local
cache, and copies are not official versions. Questions and answers are written
for this repository.

Attribution: Financial Transactions and Reports Analysis Centre of Canada
(FINTRAC), strategic intelligence publications,
https://fintrac-canafe.canada.ca/intel/sintel-eng.

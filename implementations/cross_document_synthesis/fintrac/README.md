# FINTRAC strategic intelligence corpus

27 FINTRAC publications (operational alerts, special bulletins, operational
briefs, sectoral and geographic advisories, and the 2018 terrorist financing
assessment) listed at <https://fintrac-canafe.canada.ca/intel/sintel-eng>,
split into section-level passages, with 149 questions for training and testing.

## Question types

| Category | Train | Test | What it tests |
| --- | ---: | ---: | --- |
| `single-doc` | 51 | 28 | One fact from one publication |
| `cross-doc` | 15 | 16 | Bridge, comparison and temporal questions across two publications |
| `aggregation` | 5 | 6 | Lists gathered across two to four publications (STR keywords, sectors, partners) |
| `scenario` | 9 | 10 | A client situation to match to the publication(s) that apply, often with the STR keyword to use |
| `null` | 4 | 2 | Plausible questions no publication answers (abstention) |

Three further cross-document questions (`split: "cross-split"`) span both
partitions; they load only with the `fintrac` corpus name.

Scenario questions are written the way a compliance analyst meets the problem:
the question describes a client's behaviour without naming the topic, so
retrieval must connect it to the right indicator list. For example, a client
whose utility bills are paid in exact cash amounts and who shops at hydroponics
stores should be matched to the illicit cannabis alert.

## Split

The split holds out whole publications. Test questions use only these 9
publications, grouped by topic so related publications stay together:

- underground banking: the 2022 advisory, the 2019 casino-related alert, the
  2023 updated indicators;
- drugs: illicit cannabis, illicit synthetic opioids;
- fraud: romance fraud, COVID-19;
- virtual currency and gambling: virtual currency ATMs, online gambling.

A question is `test` if all its evidence comes from those publications, `train`
if none does, and `cross-split` otherwise. Null questions are split by hash.
A method tuned on train has therefore never seen a test publication's
evidence. The partition is recorded in `questions.json` under `split`.

## Answers, items and the audit

Each answerable question carries an `answer_check`:

| Check | Meaning | Audited automatically |
| --- | --- | --- |
| `span` | An accepted answer appears in the evidence | yes |
| `items` | Every required item appears in the evidence or a publication title | yes |
| `title` | The answer names the evidence publication(s) | yes |
| `derived` | The answer is reasoned from the evidence (an order, a comparison, yes or no) | no, reviewed by hand |

`items` lists what a complete answer must name, for example the STR keywords
`LEGION`, `Guardian` and `Dolus`. Token F1 penalizes a correct list in a
different order or wording, so `fintrac.item_recall(answer, items)` scores the
share of items named, ignoring case, punctuation and `#`/`*` prefixes. Notebook
06 reports it beside F1.

Every build runs `fintrac.audit_answers`. It fails if an audited answer is not
backed by its evidence, which catches both authoring mistakes and later edits to
a FINTRAC page. The current questions passed this audit against the live pages
when they were written (December 2026). That check was automated; a review by
a second person is still worthwhile for the 18 `derived` answers.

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
  --output 'Arm Store/ri2-cross-corpus/fintrac-test/dense.json'
```

`fintrac-train` (80 answerable), `fintrac-test` (60) and `fintrac` (both,
plus cross-split) are corpus names. Null questions are excluded from benchmark
runs because supporting-passage recall is undefined for them; load them with
`fintrac.load_questions(..., include_null=True)` for abstention studies.

## Not covered

The French pages (`-fra`) and content that exists only in a publication's PDF
are not part of the corpus.

## Rights

Crown copyright, reproduced under the Government of Canada
[terms and conditions](https://www.canada.ca/en/transparency/terms.html):
non-commercial reproduction is permitted with the full title, the author, a link
to the source and due diligence on accuracy. Commercial redistribution needs
written permission from FINTRAC. Article text therefore stays in the local
cache, and copies are not official versions. Questions and answers are written
for this repository; anchors are short locators of at most 20 words.

Attribution: Financial Transactions and Reports Analysis Centre of Canada
(FINTRAC), strategic intelligence publications,
https://fintrac-canafe.canada.ca/intel/sintel-eng.

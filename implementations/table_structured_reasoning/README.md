# RI #3: Table and structured-data reasoning

This reference implementation (RI) retrieves and answers over financial filings
whose answers sit in tables. It ingests filings into section folders, retrieves
table cells with their headers, and answers numeric questions from the retrieved
chunks. A filing corpus tests tables with nested headers, section structure, and
questions whose answer is a cell value or a ratio of two.

## Where it sits in the program

This RI varies what the pipeline indexes and keeps the agent unchanged. Section
folders and table-aware chunks are built, and a database queried with SQL
(Structured Query Language) is planned. RI #5 builds on it.

## What is built

- Docling ingestion of PDFs into one folder per document, with section files and
  a setting for how tables are stored.
- Table-aware chunking that keeps a table with its heading and repeats the header
  rows when a table is split.
- Retrieval judgments derived from the pages that FinanceBench's evidence entries
  name, scored in the RI #1 harness.
- A comparison of plain and table-aware chunking on the 150 questions, scored
  question by question so the two chunkings are compared on the same questions.
- A numeric answering step: a reader answers from the retrieved chunks, and a
  scorer checks the number it states against FinanceBench's reference, with
  units, scale words, percentages, signs, and rounding handled by stated rules.
- Two bounds for the answering step: the same reader with no context, and with
  the gold evidence pages in place of retrieved chunks.
- A single-run test that gives the reader the whole page behind each top chunk,
  with a length-matched control: plain chunks in rank order up to about the same
  number of characters.

## What is planned

- A comparison of ingestion routes and table storage settings on the 150
  questions.
- A database extension on the `financial` database of BIRD Mini-Dev, a text-to-SQL
  benchmark, behind a read-only SQL guard.

## Datasets

- FinanceBench (`PatronusAI/financebench`, CC-BY-NC-4.0): 150 analyst questions
  over SEC (Securities and Exchange Commission) filings, with PDFs and
  pre-aligned evidence pages. The 84 filings the questions cite are 64 10-Ks, 8
  10-Qs, 6 8-Ks, and 6 earnings releases. The licence is non-commercial. TAT-QA is an alternative
  that permits commercial use.
- BIRD Mini-Dev, `financial` database: the structured-data extension.

## Prerequisites

- Python and the bootcamp environment (see `docs/`).
- Familiarity with RI #1's evaluation harness.
- The package installed with the `docling` and `local` extras. The first installs
  the converter and the second the local embedding model.
- About 1.35 GB of disk: 166 MB for the PDFs, 590 MB for the section folders, and 590 MB
  for the parse cache.

## Run it

This procedure ingests the filings, scores both chunkings, and answers the
questions from each. Converting takes about half an hour split across three
processes, and step 3 takes about 75 minutes on a CPU. Step 4 embeds the same
chunks again, so on a CPU it takes about as long. To split the conversion,
run step 1 as three processes with `--shard 0/3`, `--shard 1/3`, and `--shard 2/3`.

1. Fetch the filings and convert them into section folders:
   `python implementations/table_structured_reasoning/ingest_financebench.py`.
2. Check the folders:
   `python implementations/table_structured_reasoning/ingest_financebench.py --summarise implementations/table_structured_reasoning/outputs/ingestion_summary.json`.
   It prints `84 documents, 11678 pages, 7600 tables, 0 failures`.
3. Score both chunkings:
   `python implementations/table_structured_reasoning/score_table_retrieval.py`.
   It prints retrieval rates and cell attachment for each chunking, and a second run
   reads the cached result.
4. Rank every question with both chunkings and write the paired comparison:
   `python implementations/table_structured_reasoning/paired_retrieval.py run --strategy plain table_aware`,
   then `python implementations/table_structured_reasoning/paired_retrieval.py report --out implementations/table_structured_reasoning/outputs/paired_retrieval.json`.
   Pass `--device cuda` to both commands to embed on a GPU, which takes about
   eight minutes for both chunkings. The run also writes each question's dense
   ranking, with chunk text, to your local cache for step 5, in a file named by
   a digest of the ranking, so step 5 always reads the ranking the report scored.
5. Answer the questions on a reader of your choice:
   `python implementations/table_structured_reasoning/answer_numeric.py run --model <model_name> --judge gpt-oss-120b`.
   `--judge` adds model-labelled scores for the 98 questions whose reference is a
   sentence. `gpt-oss-120b` is one of the on-prem models, so if your key does not
   reach them, leave `--judge` out, because the numeric scores do not need it. A
   paid model prints its estimate before the first call. The four arms of 150
   questions cost about $0.50 on `gemini-3.5-flash-lite`.
6. Run the same command a second time with `--arms plain_pages plain_long` and
   without `--judge`. That adds the whole-page test and its control, which answer
   only the 52 questions whose reference is a number.
7. Write the report:
   `python implementations/table_structured_reasoning/answer_numeric.py report --models <model_name>`.
8. Open `01_ingestion_and_table_retrieval.ipynb`. With `RUN_EXPENSIVE` set to `False`
   in its first code cell, it reads the results in `outputs/`.

Where `<model_name>` is any model your key can call through the Vector proxy, such as
`Qwen3_6-35B-A3B`, `gemini-3.5-flash-lite`, or `claude-haiku-5-5`
(`docs/models-and-spend.md` sets this up). Every call is cached, so a second run
of steps 5 and 6 costs nothing.

The PDFs and section folders stay in the local cache and are never committed.
`CORPUS.md` records the licence and the pins. If a download fails its digest check,
the upstream file changed: stop and read `CORPUS.md`.

## Results

Ingesting the 84 filings produced 11,678 pages with content and 7,600 tables, with
no failures. A page with no extracted content writes no page file, so a page
number can be missing from a folder.

Both chunkings cut the same serialised text at 1,200 characters. Retrieval is
scoped to the question's own filing and judged at `k=10` against the pages that
FinanceBench's evidence names. BM25 is a keyword-ranking function, and the dense
arm is `BAAI/bge-small-en-v1.5` run locally. MRR is mean reciprocal rank.

| Chunking | Chunks | Arm | Retrieval failure | MRR |
| --- | ---: | --- | ---: | ---: |
| Plain windows | 41,401 | BM25 | 0.6267 | 0.1965 |
| Plain windows | 41,401 | Dense | **0.3400** | 0.3459 |
| Table-aware | 53,715 | BM25 | 0.6600 | 0.1677 |
| Table-aware | 53,715 | Dense | 0.4000 | **0.3542** |

Table-aware chunking keeps a numeric cell in a chunk with its column header and
row label in 94.6% of its appearances, against 51.3% for plain windows. Of the
189,040 scored numeric cells, 99.9% appear complete in some chunk, against 62.5%.
It does not improve retrieval on these questions. The figures are in
`outputs/table_retrieval_scores.json`.

### The chunking gap, question by question

Dense failure rises from 0.34 to 0.40, which is nine questions of 150. Scored on
the same 150 questions, plain windows find a gold page that table-aware chunks
miss on 21 questions, and table-aware chunks find one that plain windows miss on
12. An exact McNemar test on those 33 gives p = 0.16, and the paired bootstrap
95% interval on the difference in failure runs from -0.013 to +0.133. The data
are consistent with no difference, and with table-aware chunking losing up to 13
points.

Table-aware chunking makes 53,715 chunks against 41,401, so its top 10 holds less
text. At an equal budget of 12,000 retrieved characters, which reaches 13.4
table-aware chunks on average, failure is 0.340 for plain windows and 0.353 for
table-aware chunks (14 questions against 12, p = 0.85). Most of the gap at
`k=10` is the chunk count. BM25 at the same budget leans towards table-aware chunks,
0.580 against 0.627, with an interval from -0.100 to +0.007. The figures are in
`outputs/paired_retrieval.json`.

### Numeric answers from the retrieved chunks

A reader answers each question from the top 10 dense chunks of one chunking and
ends with an `ANSWER:` line. On the 52 questions whose reference is a bare
number, `numeric_answers.py` scores that line under the rules in its docstring.
It takes the result after the last `=`, applies the question's unit ("in USD
millions") and any scale word, reads 0.061 as 6.1% against a percentage,
requires the sign to match, and scores two bounds such as `10-15%` as a range. A
value within 1% of the reference matches. A reply no more precise than the
reference may also differ by less than half a unit in its last written place, up
to 5% of the reference. When the question states a rounding, a reply written
more coarsely than asked must round to the reference at that place, and a reply
written at least that finely must round to it or be within 1%.

On a question that asks for a plain number, a percentage is read as a fraction
and must be within 1%. Nine replies, all to two return-on-assets questions,
match only after the question's rounding of the fraction, so they score
`percent_for_fraction` and do not count as correct.

The same reader also answers with no context and with the gold pages, which
bound what retrieval can add.

| Reader | No context | Plain windows | Table-aware | Gold pages |
| --- | ---: | ---: | ---: | ---: |
| `Qwen3_6-35B-A3B` | 3 / 52 | 20 / 52 | 18 / 52 | 47 / 52 |
| `gemini-3.5-flash-lite` | 14 / 52 | 19 / 52 | 19 / 52 | 45 / 52 |

On these 52 questions the chunking does not move answer accuracy. Table-aware
minus plain is -0.038 (95% interval -0.173 to +0.096) on Qwen and 0.000 (-0.135
to +0.135) on Gemini, so the data allow a loss of up to 17 points or a gain of
up to 14 for table-aware chunks. Each chunking answers 6 to 8 questions the
other misses, and the totals differ by at most two. The two arms also give the
reader different amounts of text: over the 150 questions, the top 10
table-aware chunks hold 8,828 characters on average, against 11,989 for plain
windows.

Retrieval limits accuracy. Given the gold pages, both readers answer 45 to 47 of
52, and given retrieved chunks, 18 to 20. With chunks, the readers reply "not
stated" on 24 to 29 questions and give a number that does not match, or a range,
on 4 to 8, so they decline when the chunks lack a figure rather than guess. Two
things leave the figure out:

- 23 of the 52 questions cite two pages, such as a ratio of figures from two
  statements. From chunks, the readers answer 3 to 6 of those 23, against 19 or
  20 from the gold pages.
- Retrieval failure counts a question as found when any chunk on a gold page
  reaches the top 10. On 19 to 23 of the 52 questions a gold page was found and
  the reader still declined or erred. The whole-page test below checks whether
  missing rows explain these.

Gemini answers 14 of 52 with no context, against 3 for Qwen, from what it
recalls of these public filings, so its gain from retrieval (14 to 19)
understates what the chunks supply. Per-question records for both readers, in
the shared scorecard's fields, are in `outputs/records/`. They hold verdicts and
no values, because a correct answer equals FinanceBench's reference. The summary
is in `outputs/numeric_answers.json`.

### Whole pages behind the top chunks

If missing rows explain the shortfall, giving the reader the whole page behind
each top chunk recovers it. This test ran once, with no repeat runs, on the 52
numeric questions. The top 10 plain chunks are each replaced by their page, in
rank order, up to 30,000 characters, the cap the gold pages use. A
length-matched control gives the reader plain chunks in rank order up to the
same cap.

| Reader | Plain top 10 | Chunks to the cap | Whole pages | Gold pages |
| --- | ---: | ---: | ---: | ---: |
| `Qwen3_6-35B-A3B` | 20 / 52 | 24 / 52 | 33 / 52 | 47 / 52 |
| `gemini-3.5-flash-lite` | 19 / 52 | 24 / 52 | 32 / 52 | 45 / 52 |
| Characters per question | 12,039 | 28,984 | 27,996 | 3,988 |

Whole pages beat the length-matched chunks by 0.173 on Qwen (95% interval 0.038
to 0.308, McNemar p = 0.022) and by 0.154 on Gemini (0.019 to 0.288, p = 0.057).
Length alone adds 0.077 to 0.096 over the plain top 10, with intervals that
reach zero.

The chunks to the cap reach every gold page on 42 of the 52 questions, against
28 for whole pages, but a chunk that reaches a page can show little of it. They
show at least half of every gold page on 20 questions and answer 15 of those.
Whole pages show every gold page in full on their 28 and answer 26, close to the
45 to 47 of 52 the readers answer from the gold pages.

Whole pages leave out a gold page on the other 24 questions. On 19 of them, no
top-10 chunk reached that page. On 5, the 30,000-character cap stopped before
it, and on 2 of those the reader misses an answer it gives from the gold pages.
On two-page questions whole pages answer 10 of 23, against 19 or 20 from the
gold pages. On one-page questions
they answer 22 or 23 of 29, against 26 or 27. The figures, and the gold pages'
length, are under `single_run` in `outputs/numeric_answers.json`.

On the other 98 questions, whose references are sentences, a judge model
(`gpt-oss-120b`, from neither reader's family) compared each reply with the
reference. These are model labels, not human labels. Table-aware minus plain
is -0.071 on Qwen (95% interval -0.153 to +0.010) and +0.031 on Gemini (-0.041
to +0.102), so both intervals include zero, and the gold pages add 34 to 40
points over table-aware chunks. On Gemini, answers from chunks (37 and 40 of 98)
score below answers with no context (41). Of the 20 questions it answers with no
context and misses from plain chunks, the judge marks 15 as declined, which the
`refused` field of the records in `outputs/records/` holds. The chunks lead it
to decline questions it answers from recall.

## Status

The loader, ingestion, judgments, table-aware retrieval, the paired chunking
comparison, numeric answering, and the notebook are done. The comparison of
ingestion routes and table storage settings, and the database extension, are not.

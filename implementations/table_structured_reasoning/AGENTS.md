# RI #3: table and structured-data reasoning

Docling ingestion of financial filings into section folders, and table-aware chunking that keeps a
table with its heading, scored on the FinanceBench questions. The root `AGENTS.md` rules on
keys, spend, and cached replay apply here.

## Entry points

- `01_ingestion_and_table_retrieval.ipynb` reads the committed results.
- `ingest_financebench.py` converts the PDFs into one folder per filing. `--limit`, `--docs`, and
  `--shard` keep a run small.
- `score_table_retrieval.py` scores plain against table-aware chunking, `paired_retrieval.py`
  compares the two question by question, and `answer_numeric.py` answers the numeric questions
  from each chunking's top chunks.
- The shared code is in `aieng-advanced-rag/aieng/advanced_rag/ingestion/` (Docling, tables) and
  `aieng-advanced-rag/aieng/advanced_rag/retrieval/tables.py`.

## Scripts and the models they call

Every script in this folder that runs from the command line. "Spend session" says whether
`ADVANCED_RAG_SPEND_LIMIT_USD` can stop the script. A script this table does not name is new:
treat it as live and paid.

| Script | Without options | Models | Spend session |
| --- | --- | --- | --- |
| `ingest_financebench.py` | Converts the filings with Docling on the CPU. | None | Not needed |
| `score_table_retrieval.py` | Scores plain against table-aware chunking on local embeddings. | None | Not needed |
| `paired_retrieval.py` | `run` ranks every question with one chunking on local embeddings; `report` compares the two chunkings and writes `outputs/paired_retrieval.json`. | None | Not needed |
| `answer_numeric.py` | `run` answers live on the model `--model` names; `report` scores the cached answers. | The model `--model` names, which can be paid; `--judge` names the judge | No. It prints its estimate, stops once live spend passes the estimate by half, and refuses a run whose estimate is over `--cap` |

## Data and cached results

- Data: `uv run python -m aieng.advanced_rag.corpora.download 3` fetches the 84 filings, 159 MB.
  FinanceBench is licensed CC-BY-NC-4.0, which is non-commercial. `CORPUS.md` records the pins.
- Cached results: `uv run python -m aieng.advanced_rag.cache implementations/table_structured_reasoning/reference-artifacts.json`.
  `outputs/ingestion_summary.json` and `outputs/table_retrieval_scores.json` are committed.
- The PDFs and the section folders stay in the local cache and are never committed.

## Adapt it to your corpus

- For PDFs with tables, parse them with the Docling ingestion in the shared library and index the
  parsed text. `ingest_financebench.py` is the worked example of the call.
- `README.md`, section "Status", lists what is built and what is not: the comparison of ingestion
  routes and table storage settings, and the database extension, are not built, so do not report
  them as results.
- To get questions for a team corpus, build them with RI #1's notebook 04 on the parsed text.

## Tests

From the repository root:

```bash
uv run python -m pytest implementations/table_structured_reasoning/tests
```

## Traps

- Converting all 84 filings takes about half an hour across three processes, and scoring about 75
  minutes. Run a few documents first.
- Ingestion needs about 1.35 GB of disk.
- Conversion, `score_table_retrieval.py`, and `paired_retrieval.py` run locally and call no
  model. `answer_numeric.py run` calls the model it names.

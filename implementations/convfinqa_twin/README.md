# ConvFinQA digital twin (BMO Three)

Replays ConvFinQA's scripted conversations against a RAG assistant over 1,806 pooled
annual-report pages, and scores every turn.

```bash
uv run python -m pytest -q implementations/convfinqa_twin/tests          # checks
uv run python implementations/convfinqa_twin/run_retrieval.py --all       # search-only scores, $0
uv run python implementations/convfinqa_twin/run_twin.py --dry-run --n 20 # plumbing, $0
uv run python implementations/convfinqa_twin/run_twin.py --tag baseline --query raw --answer direct
```

`run_twin.py --help` lists every flag. Each run appends a row to `outputs/results.csv`.

Data: ConvFinQA, MIT licence, https://github.com/czyssrs/ConvFinQA. It is downloaded to
`~/team/convfinqa` (outside the repo) on first use.

Every real run is traced to Langfuse automatically when the workspace has Langfuse keys
(one session per conversation, one trace per turn, scores attached). Add `--no-trace` to skip it.

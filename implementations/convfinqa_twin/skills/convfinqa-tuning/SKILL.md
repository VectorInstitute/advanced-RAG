---
name: convfinqa-tuning
description: Tune and track the ConvFinQA twin (retrieval, query building, page memory, answer mode). Use when asked to run, compare or tune ConvFinQA experiments, check what helped retrieval, or log results to MLflow.
---

# ConvFinQA twin: tuning workflow

Code: `implementations/convfinqa_twin/`. Spec: `docs/convfinqa-experiment-spec.md`.
Run everything from that folder with `uv run --with 'mlflow>=3.18,<3.19' --with 'sentence-transformers>=3.0' python ...`.

## Rules
1. Tune on `--split tune` (100 conversations). Report the final number once, on `--split heldout`.
2. Free first: `run_retrieval.py --sweep` scores query modes x page memory x rerank with no LLM.
   Only the best retrieval setting goes on to a paid run (`run_twin.py`, about $0.15-0.20 each at n=100 with Haiku 5.5).
3. One new `--tag` per run (the script refuses to overwrite; `--overwrite` to force). Never edit `outputs/`.
4. Compare by `config_id`, same `sample_id` and `prompt_hash`. A different `prompt_hash` means the prompts changed.
5. Commit before every paid run. `run_twin.py` refuses to start with uncommitted changes in the twin or library
   (`--allow-dirty` overrides). The full commit hash goes to MLflow as the `git_commit` tag/param on the run and every trace.
6. Prompt changes: one statement per rule, static text first, no worked numeric examples in the prompt (a sample
   expression got copied onto unrelated questions), and judge every change on the tune split (see docs/PIR_v2.5.pdf).
7. Never print or commit `.env`. The model key comes from `ANTHROPIC_API_KEY` (direct Anthropic, `claude-haiku-5-5`).

## Tried and rejected (free offline tests, tune split)
- Year-aware retrieval boost (pages whose report year equals the latest year mentioned): worse at every strength,
  failure@3 0.054 -> 0.077+. The gold page matches the latest mentioned year only ~70% of the time.
- Year-column check on operands (swap a value read from the wrong year column): about 1 true catch in 100 tune
  turns; on heldout it broke 12 correct turns and fixed none (tables with a year header cell, not columns, misread).
- Held-out `heldout_final` (commit e6faa5e) scored 0.653 vs 0.795 on tune: tune numbers are optimistic by ~14 points.

## Knobs
`--query raw|history|recent|focus|rewrite`, `--memory none|pages`, `--method bm25|dense|hybrid`, `--rerank`,
`--chunks plain|table_aware`, `--pages N`, `--answer direct|program`.

## Where results live
- `outputs/results.csv` and `outputs/run_<tag>.json`: the full local record (source of truth).
- MLflow experiment 14 at the server in `.env`: one **run** per experiment (params, metrics, tuning dataset),
  plus per-turn **traces**. Compare runs in the Runs table; filter by tag `convfinqa-twin`. The server's artifact
  upload can answer HTTP 500; that is logged and skipped, details stay in `outputs/`.
- `outputs/best_configs.md`: written by `python run_summary.py`, the long-term memory of what worked.

## After a batch
Run `python run_summary.py`, read the table, update the "Findings" in the spec, then commit.

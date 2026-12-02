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

- `--pages 5` (run pages5_ops_v2): failure@3 0.054 -> 0.020 but turn accuracy 0.775 vs 0.795 and cost +50%; extra
  pages add distractors. `--rerank` (run rerank_ops_v2): 0.786 vs 0.795, ~1 s per query; offline it only moves failure@3 0.060 -> 0.043.
- Laya (local decision model, `pip install laya`, free, CPU): rejected. Tried only the operation classifier (experiment C):
  it agreed with Haiku's operation on 50.8% of 319 tune turns (53.6% on correct turns, 37.0% on wrong ones; mostly
  "lookup" vs ratio/sum) and took about 1.4 s per call on CPU. Page-choice and answerable-vs-abstain tests were not run
  (stopped by the user). Our errors are wrong table values, not routing.
- Retry on wording mismatch (regex on the question wording vs the model's `operation`; offline, no tokens): flagged turns
  are wrong 24% of the time on tune vs a 20% base rate (35% vs 32% on held-out), so it barely separates errors. Rejected.
- Retry on expression mismatch (operation says difference but expression divides, or the reverse): flags 3 tune and 15
  held-out turns; nothing to retry. Rejected.
- Error cascade (offline): a turn after an earlier error in the same conversation is wrong 70-74% of the time vs 6-10%
  when all earlier turns were right (tune 54 and held-out 295 turns after an error). This is what `--carry expr` targets.
- `--carry expr` (run carry_expr, tune): showing each earlier turn's computed expression gave 0.8006 vs 0.8006 for
  `abstain_retry6`; paired CI [-1.2, +1.5] points, only 2 turns changed each way (McNemar p = 1.0), accuracy after an
  earlier error 0.28 vs 0.30, longer prompts. Tie, so the cheaper setup stays. The cascade is mostly an upstream
  wrong-value problem, not a carry-forward formatting problem. Not run on held-out.
- `--verify` (run verify_ops, tune): a second Haiku call re-checks each operand's row label and year column against the
  page and may correct the reply. 0.7835 vs 0.8006 for `abstain_retry6`; paired CI [-0.6, +4.7] points in favour of no
  verification, McNemar 8 vs 2 (p = 0.11), about 4x the cost per run uncached. Haiku re-checking itself changes correct
  answers as often as it fixes wrong ones. Rejected; not run on held-out.
- `--escalate claude-sonnet-5-5` (run escalate_sonnet, tune): a free router (abstain after the 6-page retry, or an
  operand that is not a number on the pages or in earlier answers) re-answers the turn with Sonnet 5.5 ($2 / $10 per 1M,
  20x Haiku), 6 pages, Haiku's draft shown as possibly wrong, Sonnet's reply replaces Haiku's. Flagged 4.3% of turns
  (15); Sonnet got 4 of those 15 right. 0.8034 vs 0.8006 (one turn, CI [-0.9, 0.0] points, McNemar 0 vs 1), $0.75 vs
  $0.05. Tie, so the cheaper setup stays. The free signals fire on the turns that are hardest for any model (the page
  is missing or the question is unanswerable); they do not see confident wrong answers, which are most errors
  (recall 0.19 offline). Not run on held-out. A router that reaches confident errors needs a model signal.
- Retrieval-only runs in MLflow (`search:...`) have no answer-side metrics by design; `run_retrieval.py` now also logs
  hit@1/3/5 and nDCG@5.

- `--page-rule first` (run page_rule_first, tune): prompt rule to pick the filing year by the question, else the first
  listed page, and keep one answer's numbers on one page. turn_accuracy 0.7949 vs 0.8006 (paired -0.6 points, CI
  [-1.8, +3.2] reading A-B, McNemar 7 vs 5, p=0.77), cost $0.244 vs $0.051. wrong_page fell to 3 turns but others
  rose. A tie, so rejected (costlier, no gain). The flag stays for reference.

## Why turns fail (70 wrong tune turns of `abstain_retry6`, `twin/diagnose.py`)

Computed from the replies and the gold page, not from the model's own story (Haiku's self-diagnoses were noisy).
Every trace now carries `cause` and `reason`; summaries carry `cause_*` shares.

| Cause | Turns | First errors |
|---|---|---|
| cascade (an earlier turn already wrong) | 38 | 0 |
| wrong cell, row, year or operation on the right page | 12 | 12 |
| retrieval miss (gold page not in prompt) | 6 | 6 |
| sign flipped | 5 | 5 |
| read from another page in the prompt | 4 | 4 |
| abstained with the page shown | 2 | 2 |
| operand on no page (misread/carry) | 2 | 2 |
| ratio inverted | 1 | 1 |

- 54% of wrong turns are cascades, so fixing first errors (32 turns) fixes most of the rest.
- Sign and inversion are 6 of 32 first errors; "losses printed in brackets" returns the negative where gold keeps the magnitude.
- Several wrong-page cases are a company with 3 filing years in scope and no year in the question (the model picks the newest).

## Best config so far (commit after e6faa5e, `--abstain-retry`)
`--query history --memory pages --method hybrid --chunks table_aware --scope company --pages 3 --answer program --abstain-retry 6`
- If the model abstains, it is asked once more with the top 6 pages (about 12% of turns, so about +25% cost uncached).
- Tune: 0.801 (vs 0.795). Held-out `heldout_retry6`: 0.679 vs 0.653 for `heldout_final`; paired difference
  +2.6 points, 95% CI [+1.2, +4.2], McNemar exact on 1139 turns: 31 fixed vs 2 broken, p = 1e-7. Abstention on
  unanswerable stayed 1.0. The held-out set has now been used twice, so do not tune further on it.

## Knobs
`--query raw|history|recent|focus|rewrite`, `--memory none|pages`, `--method bm25|dense|hybrid`, `--rerank`,
`--chunks plain|table_aware`, `--pages N`, `--answer direct|program`, `--abstain-retry N`,
`--carry operands|expr` (show earlier turns' computed expression too), `--verify` (rejected second pass), `--escalate MODEL` (rejected: free router too narrow).

## Where results live
- `outputs/results.csv` and `outputs/run_<tag>.json`: the full local record (source of truth).
- MLflow experiment 14 at the server in `.env`: one **run** per experiment (params, metrics, tuning dataset),
  plus per-turn **traces**. Compare runs in the Runs table; filter by tag `convfinqa-twin`. The server's artifact
  upload can answer HTTP 500; that is logged and skipped, details stay in `outputs/`.
- `outputs/best_configs.md`: written by `python run_summary.py`, the long-term memory of what worked.

## After a batch
Run `python run_summary.py`, read the table, update the "Findings" in the spec, then commit.

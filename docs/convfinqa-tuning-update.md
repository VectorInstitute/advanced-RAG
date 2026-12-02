# ConvFinQA twin: tuning update (1–2 Dec 2026)

Status update for the team. Code is in `implementations/convfinqa_twin/`; the running log of rejected ideas is
`implementations/convfinqa_twin/skills/convfinqa-tuning/SKILL.md`.

All runs use Haiku 5.5 unless stated, on the **tune split** (100 conversations, 351 scored turns). Held-out is used
sparingly. Decision rule (from the experiment spec): keep a change only if the 95% paired, conversation-clustered
confidence interval on turn accuracy excludes zero; a tie goes to the cheaper setup.

## Best config so far

```
--query history --memory pages --method hybrid --chunks table_aware --scope company \
--pages 3 --answer program --abstain-retry 6
```

| Split | Turn accuracy | Conversation accuracy |
|---|---|---|
| Tune (`abstain_retry6`) | 0.801 | 0.68 |
| Held-out (`heldout_retry6`) | 0.679 | 0.536 |

Tune scores run about 14 points higher than held-out, so quote held-out when reporting.

## What worked

| # | Change | Turn accuracy | Verdict |
|---|---|---|---|
| 1 | Baseline: raw question, BM25, direct answer | 0.527 | Starting point |
| 2 | History-aware query, hybrid retrieval, table-aware chunks | 0.690 | Kept (+16 points) |
| 3 | Model writes an arithmetic expression, Python computes it | 0.781 | Kept (+9 points) |
| 4 | Page memory, typed answer format, restructured prompt, commit-before-paid-run gate | 0.769 | Kept (cheaper per run, plumbing for later tests) |
| 5 | Wording rules (change vs percent change vs ratio) plus sum/lookup rules | 0.795 | Kept (+2.6 points over run 3's 0.769) |
| 6 | `--abstain-retry 6`: on abstain, ask once more with 6 pages | 0.801 tune; held-out 0.679 vs 0.653 | Kept as best config (held-out +2.6 points) |

## What did not work

| Experiment | Result | Why |
|---|---|---|
| 5 pages in the prompt | 0.775 vs 0.795, cost +50% | Page misses fell 5.4% to 2.0%, but extra pages add distractors |
| Reranker | 0.786 vs 0.795, about 1 s per query | Small offline gain on page misses, none on answers |
| Year boost in retrieval | Worse at every strength | Gold page matches the latest year in the question only about 70% of the time |
| Year-column check on operands | Fixed none, broke 12 correct turns on held-out | Misreads come from header cells, not columns |
| Graph RAG | Rejected | No gain on this data |
| Laya (small local decision model) | Agreed with Haiku on 50.8% of operations, about 1.4 s per call | Errors are wrong table values, not routing. Only one of three planned tests was run |
| Retry on wording mismatch | Flagged turns wrong 24% vs 20% base rate | Barely separates errors |
| Retry on expression mismatch | Flags 3 tune and 15 held-out turns | Too few to matter |
| `--carry expr` (show earlier expressions) | 0.801 vs 0.801 | Tie; the cascade is an upstream wrong-value problem |
| `--verify` (second Haiku call re-checks operands) | 0.784 vs 0.801, about 4x cost | Re-checking changes right answers as often as wrong ones |
| `--escalate` to Sonnet via a free router | 0.803 vs 0.801, $0.75 vs $0.05 | Sonnet fixed 4 of the 15 flagged turns; free signals miss confident errors |
| `--page-rule first` (pick the filing year) | 0.795 vs 0.801, $0.24 vs $0.05 | Fixed wrong-page cases but other errors rose |

None of the rejected changes were adopted, and most were not run on held-out because they failed on tune.

## Why turns fail

70 wrong tune turns of `abstain_retry6`, classified by `twin/diagnose.py` from the reply and the gold page (not from
the model's own explanation, which was noisy).

| Cause | Turns | First errors |
|---|---|---|
| Cascade (an earlier turn was already wrong) | 38 | 0 |
| Right page, wrong cell, row, year or operation | 12 | 12 |
| Gold page not in the prompt | 6 | 6 |
| Sign flipped | 5 | 5 |
| Read from another page in the prompt | 4 | 4 |
| Abstained although the page was shown | 2 | 2 |
| Number on no page (misread or carried wrongly) | 2 | 2 |
| Ratio inverted | 1 | 1 |

54% of wrong turns follow an earlier wrong turn, so only 32 are first errors. After one error a turn is wrong 70–74%
of the time, against 6–10% otherwise. Fixing first errors fixes most of the rest.

## Infrastructure added

- Fixed tune/held-out split, offline scoring, and `compare_runs.py` (paired confidence interval and McNemar test).
- MLflow: every run logged with params and metrics; per-turn traces; 70 failure traces in experiment 14.
- Every trace carries `cause`, `reason`, the model reply and the pages shown. Every run records `note`,
  `changes_vs_best`, `changes_vs_prev` and `commit_subject`, so it is easy to see what changed between runs.
- Flags: `--abstain-retry`, `--carry`, `--verify`, `--escalate`, `--page-rule`, `--note`.

## Caveats

- Held-out has been used twice (`heldout_final`, `heldout_retry6`). Keep the third use for the final report.
- The MLflow server's artifact store returns HTTP 500, so file uploads fail. Traces, params and metrics work.
- Costs are partly cached: `abstain_retry6` cost $0.05 because most replies were cached. Compare cost within the same
  cache state.

## Possible next step

A Sonnet ceiling check on the tune split (about $4) to tell whether the 12 wrong-cell errors are a model limit or a
prompt problem.

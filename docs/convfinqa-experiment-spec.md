# ConvFinQA twin: experiment spec

Agree this before any paid run. It fixes the questions we ask, the runs we make, the scores we read,
and the rule for deciding what wins. Background lives in
[rag-techniques-and-metrics.md](rag-techniques-and-metrics.md) and the step-by-step in
[bmo3-build-plan.md](bmo3-build-plan.md).

Status: **draft for review**. Nothing here has been run with a real model yet. The only real numbers
so far are the retrieval scores in the build plan (Step 2).

## 1. Goal

Find the cheapest setup that answers ConvFinQA follow-up questions correctly, and say which part of
the pipeline each gain came from.

Primary question: **which of the six changes in the build plan (Step 4) improve `turn_accuracy`,
by how much, and at what cost?**

Out of scope: new retrieval methods (GraphRAG, ColBERT, agentic search), judge-based scoring, MLflow.
They are listed in section 9 as follow-ups.

## 2. What we vary

One factor changes per run. Everything else stays at the baseline.

| ID | Factor | Baseline | Alternatives | Flag | Needs LLM |
| --- | --- | --- | --- | --- | --- |
| F1 | Query form | `raw` | `history`, `rewrite` | `--query` | only `rewrite` |
| F2 | Answering | `direct` | `program` (calculator) | `--answer` | yes, both |
| F3 | Search method | `bm25` | `dense`, `hybrid` | `--method` | no |
| F4 | Reranker | off | on | `--rerank` | no (cross-encoder) |
| F5 | Chunking | `plain` | `table_aware` | `--chunks` | no |
| F6 | Generation model | cheapest in family | `claude-opus-5-5` or `onprem` | `--model`, `--family` | yes |
| F7 | Pages in prompt | 3 | 1, 5 | `--pages` | yes |
| F8 | Scope | `company` | `global` | `--scope` | no |

F7 and F8 are secondary. Run them only after F1 to F6 are done.

Fixed for every run: `--n 100`, `--seed 7`, `--nulls 0.25`, same model family. Changing any of these
makes runs incomparable, so a different value starts a new baseline.

## 2a. Data split and leakage rules

How the data is split (checked against `~/team/convfinqa/data/`):

| File | Conversations | Unique pages | Role today |
| --- | --- | --- | --- |
| `train.json` | 3,037 | 1,588 | Pages only. They pad the search corpus as distractors. |
| `dev.json` | 421 | 218 | Pages, and the questions and answers we replay and score. |
| Overlap | | 0 pages in both | |
| Pooled corpus | | 1,806 | What search runs over |

Several conversations share one page, so the record counts are larger than the page counts. No model
is trained. The embedding model and reranker are used as released, and the answering model is an API
call. The only thing that is "fitted" is our choice of settings.

Rules:

1. **Index-time enrichment reads page text only.** Anything built before the questions arrive
   (cell tables, summaries, entities, hypothetical questions) must never read `dialogue_break`,
   `turn_program` or `exe_ans_list` from a dev conversation. Enriching dev pages from their own text
   is fine, because it is the same as indexing them.
2. **Train annotations may be used for few-shot examples and prompt tuning.** Train and dev share no
   pages, so this does not leak into the dev scores. Check the page overlap again if the data version
   changes.
3. **Tune and report on different questions.** Choosing the best setting on a sample and then
   reporting on a set that contains it makes the final number slightly optimistic. So:
   - Exploration runs (`--n 100`, `--seed 7`) are tuning runs. Prefer train conversations for tuning
     where the code allows it.
   - The final comparison (`final_base`, `final_best`) is reported only on dev conversations that no
     tuning run used. With the fixed seed, that is the 321 dev conversations left after the 100-conversation
     tuning sample. State the count in the report.
   - Do not change a setting after seeing the final numbers. If you do, the final set is no longer held out.
4. **Unanswerable questions** are built from dev conversations by swapping in a missing year. They
   test abstention only, and carry no answers from the pages.

> `run_twin.py --split tune|heldout|all` picks the fixed 100-conversation tuning sample or the 321 held-out
> ones (`twin/runinfo.py`, seed fixed). A unit test checks they are disjoint. Every run is stamped with
> `run_id`, `config_id`, `prompt_hash`, `git_sha`, `sample_id` and `split` (in `results.csv`, the run file and
> the MLflow trace tags). A saved `--tag` is not overwritten unless `--overwrite` is passed.

## 3. Hypotheses

Each hypothesis names the score that should move and the score that must not get worse.

| ID | Hypothesis | Should improve | Must not worsen |
| --- | --- | --- | --- |
| H1 | History in the query fixes follow-up retrieval. | `gold_page_hit@3`, `acc_turn_2`, `acc_turn_3plus` | `latency_p95` |
| H2 | LLM rewrite beats plain history concatenation. | `gold_page_hit@3` over `history` | `cost_per_correct_turn_usd` |
| H3 | Calculator removes arithmetic slips. | `turn_accuracy`, share of `scale_slip` and `wrong_value` | `ungrounded_program_rate` |
| H4 | Hybrid search beats BM25 and dense alone. | `gold_page_hit@3`, MRR | `latency_p95` |
| H5 | Reranker lifts the right page into the top 3. | `ndcg@5`, `gold_page_hit@3` | `latency_p95` |
| H6 | Table-aware chunks help numeric lookups. | `acc_page_shown` | `gold_page_hit@3` |
| H7 | A bigger model reduces misreads when the page is shown. | `acc_page_shown` | `cost_per_correct_turn_usd` |
| H8 | Abstention is the weak spot on unanswerable questions. | `abstention_f1`, `selective_accuracy` | `turn_accuracy` on answerable turns |

Prior evidence, retrieval only: H1 and H4 are already supported (miss rate 44% to 9%). H6 was flat
for BM25. H2, H3, H5, H7 and H8 have no evidence yet.

## 4. Scores

Reported by [run_twin.py](../implementations/convfinqa_twin/run_twin.py) from
[metrics.py](../implementations/convfinqa_twin/twin/metrics.py). None of them calls a judge model.

| Group | Scores | What a change tells us |
| --- | --- | --- |
| Headline | `turn_accuracy`, `turn_accuracy_strict`, with 95% interval | Did it work overall |
| Retrieval | `gold_page_hit@k`, MRR, `ndcg@5` | Did search find the page |
| Failure shape | shares of `correct`, `scale_slip`, `false_abstain`, `retrieval_miss`, `sign_error`, `wrong_value` | Where the remaining errors are |
| Attribution | `acc_page_shown`, `acc_page_missed` | Retrieval problem or reading problem |
| Conversation | `acc_turn_1`, `acc_turn_2`, `acc_turn_3plus`, `acc_after_earlier_error`, `acc_after_clean_history`, `conversation_progress` | Do errors compound across turns |
| Abstention | precision, recall, F1, `selective_accuracy`, `coverage` | Does it say "I don't know" at the right time |
| Grounding | `ungrounded_number_rate`, `ungrounded_program_rate` | Is it inventing numbers not on the page |
| Cost and speed | `cost_per_correct_turn_usd`, `tokens_per_correct_turn`, `latency_p50`, `latency_p95` | Is the gain worth paying for |

Not used, and why:

- LLM judges for correctness: the gold answer is a number, so a judge only adds noise.
- Faithfulness, relevancy, nugget recall, citation scores: answers are a number or a calculation, not prose.
- Risk-coverage curves and calibration error: the twin returns no confidence value yet.

## 5. Run plan

Run in this order. Each stage starts from the best setup so far (the build plan's Step 4 loop).
`$0` stages go first so the paid runs use the best search setup.

| Stage | Runs | Cost | Question answered |
| --- | --- | --- | --- |
| 0 | `--dry-run --n 20 --tag dry` | $0 | Does the plumbing work |
| 1 | `run_retrieval.py --all` (F3, F4, F5, history) | $0 | Best search setup (H1, H4, H5, H6) |
| 2 | `baseline`: `raw` + `direct` + `bm25` | paid | Reference row |
| 3 | `hist`: baseline with `--query history` | paid | H1 end to end |
| 4 | `rewrite`: baseline with `--query rewrite` | paid | H2 |
| 5 | `calc`: best query form with `--answer program` | paid | H3 |
| 6 | `search`: best so far with the Stage 1 winner for F3 to F5 | paid | H4 to H6 end to end |
| 7 | `bigger`: best so far with F6 | paid | H7 |
| 8 | `final_base`, `final_best` on the held-out dev conversations (section 2a) | paid | Frozen numbers |

Stage 2 comes first among paid runs, and all later stages compare against it with
[compare_runs.py](../implementations/convfinqa_twin/compare_runs.py).

Expected paid runs: 7 at `--n 100`, then 2 on the held-out dev set (321 conversations, see section 2a). Repeat runs reuse cached model replies,
so re-running a tag costs nothing.

### Budget

Estimate before spending, then record the real figure.

1. Run Stage 2 only. Read `cost_per_correct_turn_usd` and the total in the summary.
2. Multiply by the number of planned runs (about 7, since calculator and rewrite add extra calls).
3. Scale the two final runs by 321/100 (the held-out set).
4. Compare with the budget left on the team key (`choose_models(show=True)` prints it, see
   [models-and-spend.md](models-and-spend.md)).

| Item | Value |
| --- | --- |
| Stage 2 cost | _fill after run_ |
| Projected total | _fill after Stage 2_ |
| Budget left on key | _fill_ |
| Go / no-go | _decide after Stage 2_ |

Spend so far (list-price estimate, Haiku 5.5): about $0.20 per tune run and $0.64 for a full uncached held-out run;
cached replays cost almost nothing (`heldout_retry6` cost $0.17). Best config and the rejected experiments are in
[the tuning skill](../implementations/convfinqa_twin/skills/convfinqa-tuning/SKILL.md).

Stop if the projection is above the budget. Use `--family onprem` for exploration in that case.

## 6. Decision rules

Decide in advance so we don't read the numbers to fit a story.

1. **Keep a change** if the 95% conversation-clustered interval on the difference in `turn_accuracy`
   (new minus best-so-far) excludes zero, and no "must not worsen" score in section 3 drops by more
   than its tolerance.
2. **Ties go to the cheaper setup.** If the interval includes zero, keep the change only when
   `cost_per_correct_turn_usd` and `latency_p95` are both no worse.
3. **Check `mcnemar_exact`** on shared turns as a second opinion. If the two tests disagree, report
   both and do not call it a win.
4. **Tolerances:** `latency_p95` up to 2x the baseline; `cost_per_correct_turn_usd` up to 1.5x unless
   accuracy rises by at least 5 points; `abstention_f1` no more than 5 points lower.
5. **Combination:** after stages 3 to 7, combine the kept changes in one run (`final_best`). If it
   scores below the best single change, drop the last-added change and retest.
6. **One setup per question.** Do not change the prompt, seed, or sample between runs. Code or prompt
   edits in `twin/answer.py` start a new baseline.

## 7. Reading the results

For each run, look at three things in order:

1. Headline and interval. Is the change real?
2. Failure shape. Did the targeted bucket shrink (for example `scale_slip` for the calculator), or
   did errors only move to another bucket?
3. Attribution. If `acc_page_shown` barely moved while `gold_page_hit@3` rose, the gain came from
   search. If the reverse, from reading or arithmetic.

Sample size caveat: at `--n 100` there are about 350 turns in about 100 conversations. Intervals will
be wide (several points). Treat differences smaller than the interval as unproven and settle them on the
held-out set.

Record each decision in the table below as it is made.

| Stage | Tag | `turn_accuracy` | Diff vs best (95% interval) | Cost per correct turn | Decision |
| --- | --- | --- | --- | --- | --- |
| 2 | baseline | | | | reference |
| 3 | hist | | | | |
| 4 | rewrite | | | | |
| 5 | calc | | | | |
| 6 | search | | | | |
| 7 | bigger | | | | |
| 8 | final_best | | | | |

## 8. Risks and known limits

- **Dry runs prove plumbing only.** The fake model returns 0, so accuracy-based scores are
  meaningless there. Only retrieval scores are real.
- **Null questions are synthetic.** They swap in a year missing from the company's pages, so
  abstention scores measure that construction, not real unanswerable questions.
- **Lenient numeric match.** `is_correct` allows 1% tolerance and a x100 or /100 slip. Report
  `turn_accuracy_strict` next to it so the leniency is visible.
- **Cache hides prompt edits.** Cached replies are keyed on the call, so check that a changed prompt
  produces new calls before trusting a "free" rerun.
- **Dense and hybrid need a model download and embedding** (12,884 chunks, 5 to 15 minutes on CPU).
  A dry-run with `--method hybrid` failed earlier and has not been investigated.
- **One seed.** Results come from one sample of 100 conversations. The final run on the held-out
  conversations is the check.
- **Leftover files.** `outputs/run_a.json`, `run_b.json` and `results.csv` are stale dry-run outputs
  and should be removed before real runs so `results.csv` is not misread.

## 9. Follow-ups, after the final runs

| Idea | Why wait |
| --- | --- |
| Confidence score for abstention, then risk-coverage curve | Needs a new output field from the model |
| LLM judge for rewrite faithfulness | Only matters if H2 shows rewrite helps |
| Optional MLflow logger for run history | Useful once there are many runs; Langfuse already covers traces |
| Agentic or GraphRAG retrieval | Larger build; try only if the failure shape shows retrieval is still the main bucket |

## 10. Open questions

1. Which model family do we run on, and what is the budget on the key?
2. Do we accept the lenient `is_correct` as the headline, or lead with `turn_accuracy_strict`?
3. Do we run F7 and F8 at all, or stop after the final runs?
4. Who owns each stage (see the Day 2 table in the build plan)?

# BMO Three — Advanced RAG Bootcamp Build Plan (ConvFinQA)

Dec 1, 2026 · Jay

## Goal

Build a chat assistant that answers number questions about annual-report pages. Then show that 2–3 changes make it more accurate.

For each question, the assistant:

1. Rewrites the question using the chat history.
2. Finds the right page.
3. Reads the table and computes the answer with a calculator.
4. Answers, or says "I don't know" if the page doesn't have it.

We test it by replaying 421 scripted conversations (1,490 questions) with known answers. This replay is our "digital twin": a simulated customer testing the assistant.

**Due by end of Day 3**

- [ ] Working pipeline
- [ ] Baseline score
- [ ] 2–3 changes, each scored against the baseline
- [ ] One line per change: why it helped or didn't
- [ ] Daily report slide (tracker pages 8–10)

## How it works

```mermaid
flowchart TB
    subgraph once["Done once"]
        direction LR
        P["Report pages<br/>1,806"] --> C["Chunks<br/>change 5"] --> I["Search index<br/>BM25 + dense"]
    end
    subgraph every["Every question"]
        direction LR
        Q["Customer asks<br/>digital twin"] --> R["Rewrite<br/>change 1"] --> S["Search the index<br/>changes 3–4"] --> M["Compute<br/>changes 2, 6"] --> A{"Answer or<br/>I don't know"}
        A -. "next turn + chat history" .-> Q
    end
    once ==> every
    classDef change fill:#E6F1FB,stroke:#185FA5,color:#0C447C
    class R,S,M,A change
```

Blue boxes are where our changes apply. Change numbers are from Step 4.

## The data

[ConvFinQA](https://github.com/czyssrs/ConvFinQA): scripted conversations about annual-report pages. MIT licence, on Vector's approved list.

| Item | Count |
| --- | --- |
| Report pages (train + dev, pooled) | 1,806 |
| Companies | 133 (median 8 pages each) |
| Test conversations (dev) | 421 |
| Test questions | 1,490 |

Example conversation (Jack Henry, 2009 annual report, page 28):

```mermaid
%%{init: {"sequence": {"mirrorActors": false}}}%%
sequenceDiagram
    actor C as Customer (digital twin)
    participant A as Assistant
    C->>A: what was the weighted average exercise price per share in 2007?
    A-->>C: 60.94 (read from table)
    C->>A: and what was it in 2005?
    A-->>C: 25.14 (read from table)
    C->>A: what was, then, the change over the years?
    A-->>C: 35.8 = 60.94 − 25.14
    C->>A: and how much is that change relative to the 2005 price?
    A-->>C: 1.424 = 35.8 ÷ 25.14
```

Notes:

- The dataset gives each conversation its page. We pool all pages so the assistant has to find it.
- Questions rarely name the company. Main test: search only that company's pages. Harder test: search all pages.
- Percent answers are decimals: 0.126, not 12.6.

## What we measure

```mermaid
flowchart LR
    S["Search"] --- M1["Retrieval failure@3<br/>MRR"]
    A["Answer"] --- M2["Turn accuracy<br/>Conversation accuracy"]
    N["I don't know"] --- M3["Abstention<br/>False abstention"]
    W["Whole run"] --- M4["Cost per conversation"]
```

| Metric | Meaning | Better |
| --- | --- | --- |
| Retrieval failure@3 | Right page not among the 3 pages given to the model | Lower |
| MRR | How high the right page ranks (1.0 = always first) | Higher |
| Turn accuracy | Answer within 1% of the correct number | Higher |
| Conversation accuracy | Every turn in the chat correct | Higher |
| Abstention | Says "I don't know" on unanswerable questions | Higher |
| False abstention | Says "I don't know" when the answer is there | Lower |
| Cost | $ per conversation | Lower |

Rules:

1. Same questions every run: 100 conversations for quick tests, all 421 for the final run.
2. Change one thing at a time.
3. After each run, read 10 wrong answers and note why they failed.

## 3-day plan at a glance

Days 1–2 are for building and testing. Day 3 is only for presentation prep: no new experiments.

```mermaid
timeline
    title Build days
    Day 1 - Baseline : Setup and code, Steps 0–1 : Search scores, Step 2 : Baseline run and failure buckets, Step 3
    Day 2 - Improve : Each pair runs its changes : Combine winners into one best setup : Final runs on all 421 conversations
    Day 3 - Present : Results and method slides : Lessons learned : Practice run of the presentation
```

### Who does what (all three days)

Six people, three pairs. Each pair owns one area for all three days.

```mermaid
flowchart LR
    T["Team of 6"] --> A["Pair A<br/>Question rewrite + calculator<br/>changes 1–2"]
    T --> B["Pair B<br/>Search<br/>changes 3–5"]
    T --> C["Pair C<br/>I don't know + model size<br/>Step 5, change 6, tracker"]
```

| Pair | Members | Owns |
| --- | --- | --- |
| A | ___ and ___ | Change 1 (rewrite), change 2 (calculator) |
| B | ___ and ___ | Changes 3–5 (hybrid, reranker, table-aware chunks) |
| C | ___ and ___ | Step 5 ("I don't know"), change 6 (model size), tracker slides |

---

# Day 1 · Baseline · Steps 0–3

> [!NOTE]
> **Today's goal:** everyone set up, code in the repo, a baseline score and search scores to beat.

## Day 1: who does what

| Who | Task | Done when |
| --- | --- | --- |
| Everyone (morning) | Step 0: setup | Environment check passes |
| Pair A | Step 1: add the code and push | Teammates can `git pull` it |
| Everyone else | Step 1, part 3: `git pull` and run the checks | `3 passed` and `1806 pages…` |
| Pair A | Step 3: dry run, then baseline; post the summary table in the team chat | `baseline` row in `results.csv`; team has the numbers |
| Pair B | Step 2: `run_retrieval.py --all`, plus `--rerank`; post the best line | Search scores shared |
| Pair C | Step 3 part 3: with Pair A (screen share, or Pair A opens `outputs/run_baseline.json`), sort 10 failures into buckets | Buckets shared |
| Pair C | Fill in the tracker slides from **Tracker text** at the bottom; write the Day 1 report | Slides updated |
| Everyone (end of day, 15 min) | Agree which changes to run first, from the buckets and search scores | Order set for Day 2 |

## Step 0: Set up (everyone, ~10 min)

Our team repo is [jb1998/advanced-RAG-BMO3](https://github.com/jb1998/advanced-RAG-BMO3). **Everyone works on `main`.**

```mermaid
flowchart LR
    W["Your workspace<br/>~/advanced-RAG, branch main"] -- "git push" --> R["jb1998/advanced-RAG-BMO3<br/>main"]
    R -- "git pull" --> W
```

1. Open your workspace → **JupyterLab** → run `implementations/getting_started/00_environment_check.ipynb` with the **Advanced RAG Bootcamp** kernel. Everything should say PASS.
2. **Repo owner** adds the team under Settings → Collaborators. **Everyone** accepts the GitHub invite.
3. **Everyone** links GitHub: on [platform.vectorinstitute.ai](https://platform.vectorinstitute.ai), account menu → **Account** → **External Authentication** → link GitHub. Then **restart** your workspace. This adds the workspace's SSH key to your GitHub account.
4. **Everyone**: point your workspace at the team repo. In the workspace terminal:

```bash
cd ~/advanced-RAG
git remote set-url origin git@github.com:jb1998/advanced-RAG-BMO3.git
git pull
```

Check: `ls docs` shows `bmo3-build-plan.md`. From now on, plain `git pull` and `git push` use the team repo's `main`.

If `git pull` says `Permission denied (publickey)`, run `coder publickey`, add the `ssh-ed25519 ...` line at [github.com/settings/ssh/new](https://github.com/settings/ssh/new), and try again.

5. **Everyone**: check your key can use the model. In a notebook:

```python
from aieng.advanced_rag.models import choose_models
choose_models("anthropic", show=True)
```

It should print prices and the budget. A 403 error means the model isn't granted to your key, so use `"onprem"` instead.

**Working on a shared `main`:**

- Run `git pull` before you start and before you push.
- Commit small and push often.
- Put your own experiments in a notebook named with your initials (for example `convfinqa_twin/jj_baseline.ipynb`), so two people never edit the same file.
- Never `git add .`: add files by name, so data and scratch files stay out. The repo is public.

**Where things live:**

```text
~/advanced-RAG/implementations/convfinqa_twin/   our code (committed to the team repo)
~/team/convfinqa/                                  the dataset (never committed)
```

## Step 1: Add the code and load the data (one person, then everyone pulls)

The code is in `convfinqa_twin.zip` (from Jay).

| File | What it does |
| --- | --- |
| `twin/data.py` | Downloads ConvFinQA, pools the 1,806 pages, makes unanswerable questions |
| `twin/retrieval.py` | Chunks pages; BM25, dense, hybrid and reranked search |
| `twin/llm.py` | Model calls through the Vector proxy, with a cache so repeat runs are free |
| `twin/answer.py` | Prompts, the calculator, the scorer |
| `twin/replay.py` | Replays each conversation turn by turn and scores it |
| `run_retrieval.py` | Step 2: search-only scores, no model, $0 |
| `run_twin.py` | Steps 3–5: the full pipeline, one row per run in `outputs/results.csv` |
| `tests/test_twin.py` | Checks the calculator and scorer |

1. **One person**: in JupyterLab, upload `convfinqa_twin.zip` into `~/advanced-RAG/implementations/`. Then, in the terminal:

```bash
cd ~/advanced-RAG/implementations && unzip convfinqa_twin.zip && rm convfinqa_twin.zip
cd ~/advanced-RAG
git add implementations/convfinqa_twin
git commit -m "Add ConvFinQA twin starter"
git push
```

2. **Everyone else**:

```bash
cd ~/advanced-RAG && git pull
```

3. **Everyone**: run the checks. The first run downloads the data to `~/team/convfinqa`.

```bash
cd ~/advanced-RAG
uv run python -m pytest -q implementations/convfinqa_twin/tests
uv run python implementations/convfinqa_twin/run_retrieval.py --method bm25
```

Expected: `3 passed`, then `1806 pages, 421 dev conversations, 1490 turns` and one line of scores.

## Step 2: Score search alone ($0, no model)

Already measured on all 1,490 test questions. Lower is better.

```mermaid
xychart-beta
    title "Right page missed (failure@3, company pages)"
    x-axis ["BM25", "BM25 + history", "Dense", "Dense + history", "Hybrid", "Hybrid + history"]
    y-axis "Share of questions" 0 --> 0.5
    bar [0.436, 0.150, 0.421, 0.099, 0.392, 0.092]
```

| Search | Query | Failure@3, company pages | MRR, company pages | Failure@3, all pages |
| --- | --- | --- | --- | --- |
| BM25 | question only | 0.436 | 0.428 | 0.771 |
| BM25 | + chat history | 0.150 | 0.690 | 0.640 |
| Dense | question only | 0.421 | 0.453 | — |
| Dense | + chat history | 0.099 | 0.748 | — |
| Hybrid | question only | 0.392 | 0.474 | — |
| Hybrid | + chat history | **0.092** | **0.766** | 0.341 |

What this tells us:

- Follow-up questions are the main problem. Adding chat history cuts misses from 44% to 15% with BM25.
- Hybrid search with history is best: 9% miss.
- Searching all 1,806 pages is much harder: 34% miss with the best setup.
- Table-aware chunks didn't help BM25 (0.144 vs 0.150).

To reproduce or fill the gaps (reranker, table-aware dense):

```bash
uv run python implementations/convfinqa_twin/run_retrieval.py --method hybrid --query history
uv run python implementations/convfinqa_twin/run_retrieval.py --method hybrid --query history --rerank
uv run python implementations/convfinqa_twin/run_retrieval.py --all
```

The first dense or hybrid run embeds 12,884 chunks on CPU (5–15 min). After that it's cached.

## Step 3: Run the full pipeline

1. Plumbing check with a fake model ($0, ~1 min):

```bash
uv run python implementations/convfinqa_twin/run_twin.py --dry-run --n 20 --tag dry
```

Expected: a summary table. Accuracy is 0 because the fake model always answers 0.

2. Baseline: 100 conversations, Haiku, raw questions, model does its own math:

```bash
uv run python implementations/convfinqa_twin/run_twin.py --tag baseline --query raw --answer direct
```

3. Open `outputs/run_baseline.json`. Take 10 turns with `"correct": false` and sort each one:

```mermaid
flowchart TD
    W["Wrong answer"] --> Q1{"in_prompt is true?"}
    Q1 -- no --> B1["Wrong page<br/>try changes 1, 3–5"]
    Q1 -- yes --> Q2{"pred is ABSTAIN?"}
    Q2 -- yes --> B2["Said I don't know<br/>see Step 5"]
    Q2 -- no --> Q3{"pred is 100 × gold?"}
    Q3 -- yes --> B3["Percent form<br/>fix the prompt rule"]
    Q3 -- no --> Q4{"Right numbers in raw_reply?"}
    Q4 -- yes --> B4["Math slip<br/>try change 2"]
    Q4 -- no --> B5["Misread the table<br/>try changes 5, 6"]
```

The biggest bucket tells us which change to try first.

Every run adds a row to `outputs/results.csv`. Repeat runs reuse cached model replies, so they're free.

> [!IMPORTANT]
> **End of Day 1: done when**
>
> - Everyone passed Step 0 and can `git pull` the code
> - `baseline` row exists in Pair A's `results.csv`, and the team has seen it
> - Pair B shared the best search setup (lowest `failure@3`)
> - Failure buckets shared; Day 2 change order agreed
> - Tracker slides and Day 1 report updated


---

# Day 2 · Improve · Steps 4–5

> [!NOTE]
> **Today's goal:** measure 2–3 changes against the baseline and freeze the final numbers.

## Day 2: who does what

| Who | Task | Done when |
| --- | --- | --- |
| Pair A | Changes 1 and 2 on `--n 100` | Rows in `results.csv` |
| Pair B | Best search setup (changes 3–5) in the full pipeline on `--n 100` | Rows in `results.csv` |
| Pair C | Step 5 abstention tuning; change 6 model comparison | Rows in `results.csv` |
| Everyone (afternoon) | Combine the winning changes into one best setup | One `best` command agreed |
| Everyone (end of day) | Final runs: baseline and best, `--n 421`; Day 2 report | Final numbers frozen |

Stretch goal, only if the final runs are done: all-pages search (`--scope global`) or the agent.

## Step 4: Try the changes, one at a time

```mermaid
flowchart LR
    B["Best run so far"] --> F["Add one flag"] --> R["Run on 100 conversations"] --> C{"Beats the best?"}
    C -- yes --> K["Keep it: new best"] --> B
    C -- no --> D["Drop it, note why"] --> F
```

| # | Change | Flag | Fixes |
| --- | --- | --- | --- |
| 1 | Rewrite follow-up questions | `--query rewrite` (no-model version: `--query history`) | Wrong page on follow-ups |
| 2 | Calculator | `--answer program` | Math slips |
| 3 | Hybrid search | `--method hybrid` | Wrong page |
| 4 | Reranker | `--rerank` | Wrong page |
| 5 | Table-aware chunks | `--chunks table_aware` | Wrong page, wrong number |
| 6 | Model size | `--family onprem` (free) or `--model claude-opus-5-5` | Cost vs accuracy |

Example for change 2, if change 1 helped:

```bash
uv run python implementations/convfinqa_twin/run_twin.py --tag calc --query rewrite --answer program
```

Changes 3–5 affect search only, so test them free first:

```bash
uv run python implementations/convfinqa_twin/run_retrieval.py --all
```

**Sharing results on `main`:** every workspace writes its own `outputs/results.csv`. Don't commit `outputs/`: two pairs pushing the same file will conflict. Instead, each pair copies its rows into the team results table (a shared sheet or the tracker) once a day. Code changes, such as a prompt edit in `twin/answer.py`, do go to `main`: `git pull`, commit, `git push`.

**Final run (end of Day 2):** run the baseline and the best setup on all 421 conversations with `--n 421`.

**Stretch goals:**

- `--scope global`: search all 1,806 pages, not just the company's.
- An agent that can search again: adapt `implementations/regulatory_policy_qa/99_starter_agent.ipynb` with our search and calculator as tools.

## Step 5: Check "I don't know"

Every run already includes unanswerable questions: 25 per 100 conversations.

```mermaid
flowchart LR
    O["…exercise price per share in 2007?<br/>answerable"] -- "swap in a year on none of the company's pages" --> N["…exercise price per share in 1995?<br/>unanswerable"]
    N --> E{"Assistant replies"}
    E -- "I don't know" --> G["Correct"]
    E -- "a number" --> X["Wrong"]
```

Read two numbers together:

| Metric | Goal |
| --- | --- |
| `abstention_on_unanswerable` | High |
| `false_abstention` | Low |

If abstention is low, make the "I don't know" rule stronger in `_RULES` in `twin/answer.py` and rerun. A good change raises abstention without raising false abstention much.

> [!IMPORTANT]
> **End of Day 2: done when**
>
> - Every change run on `--n 100`, each pair's rows copied into the team results table
> - One best setup agreed (one `run_twin.py` command)
> - Final runs done: baseline and best on `--n 421`
> - Numbers frozen: no new experiments after today
> - Day 2 report updated


---

# Day 3 · Present · no new experiments

> [!NOTE]
> **Today's goal:** turn the frozen numbers into a clear presentation.

## Day 3: who does what

| Who | Task |
| --- | --- |
| Pair A | Results slides: the results table, and what each change did and why |
| Pair B | Method slides: pipeline diagram, search setup, how we measured |
| Pair C | Problem slide (business need, digital twin), lessons learned, Day 3 report |
| Everyone (afternoon) | Practice the full presentation once, timed |


> [!IMPORTANT]
> **End of Day 3: done when**
>
> - Slides done: problem, pipeline, results table, what each change did, lessons learned
> - Presentation practised once, timed
> - Day 3 report updated


---

# Reference

## Tracker text (copy into the slides)

**Learn Day 2 → Experiment design**

- Question set: ConvFinQA dev, 421 conversations (1,490 questions), plus about 105 unanswerable questions we generate.
- Baseline: BM25 over the company's pages, raw question, Claude Haiku 5.5 answers directly.
- Changes: (1) rewrite follow-ups using chat history, (2) calculator for arithmetic, (3) hybrid search with reranking.
- Metrics: retrieval failure@3, MRR, turn accuracy, conversation accuracy, abstention, false abstention, cost per conversation.
- Models: `claude-haiku-5-5`; on-prem Qwen as a free comparison.
- Success: higher turn accuracy and abstention than the baseline, with no rise in false abstention.

**Learn Day 2 → Build plan**

- Reuse: bootcamp retrieval library (BM25, dense, hybrid, reranker), retrieval scoring, spend meter.
- Adapt: RI #1's "not stated" abstention approach; RI #3's table-aware chunking.
- New: ConvFinQA loader, conversation replay harness (the digital twin), calculator, unanswerable-question generator.

**Updated project description**

- Use case: narrowed to a digital-twin test harness. Scripted customer conversations are replayed against a RAG assistant over financial reports.
- Minimum goals: (1) working pipeline and baseline on ConvFinQA; (2) 2–3 measured improvements; (3) abstention measured on unanswerable questions.
- Stretch goals: search across all companies; an agent with search and calculator tools; model-size comparison.
- Dataset: ConvFinQA (curated list).

**Day 1 report (starting point)**

- Achievements: pipeline built; search baseline measured on 1,490 questions. Adding chat history cut page misses from 44% to 15% (BM25); hybrid search cut them to 9%.
- Challenges: follow-up questions can't be searched on their own; all-pages search still misses 34%.
- Next steps: model-based question rewriting, calculator, reranker.

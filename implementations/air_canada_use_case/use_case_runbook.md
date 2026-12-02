# Air Canada use case runbook

Two pieces: the **crawler** (fetch aircanada.com help pages into a corpus) and the **test data** (labelled FAQ questions to score retrieval against). Run everything from this directory.

```
implementations/air_canada_use_case/
  aco_crawler/          crawler package (+ testdata.py loaders, tests/)
  data/aco/             crawl output (created by the crawler, git-ignored)
  data/non_negotiable/  must-answer FAQ questions
  data/silver/          synthetic questions + the page text they came from
```

## 1. Setup

```bash
pip install requests beautifulsoup4 lxml pytest     # or: pip install -e ".[dev]"
python -m pytest -q                                  # offline, ~5 s; nothing touches the site
```

Python 3.12. The crawler has no database, model, or browser dependency.

## 2. Crawl aircanada.com

**Scope.** The ACO help tree on `www.aircanada.com`, `ca/en` and `ca/fr` only. It starts from 13 hub pages (baggage, pets, special assistance, check-in, Aeroplan, ...) and follows links under `/aco/home/{fly,plan,book,aeroplan,about,legal}/`, 4 hops deep. Route landing pages (`/flights-to-`), news archives, and promotions are skipped. Edit `aco_profile()` in `aco_crawler/scope.py` to change seeds, locales, or the allow/deny lists.

**Try a small crawl first.**

```bash
python -m aco_crawler crawl --limit 20
python -m aco_crawler extract
```

**Full crawl.**

```bash
python -m aco_crawler crawl            # resumable; safe to Ctrl-C and re-run
python -m aco_crawler extract          # writes data/aco/pages_text.jsonl
```

At the default 2.5 s per request per host this is **hours** for a few thousand pages. It is polite on purpose: aircanada.com sits behind Akamai Bot Manager, and being blocked costs more than being slow. Check with the site owners before raising `--workers` or lowering `--delay`. The crawl obeys robots.txt (`--ignore-robots` exists, so don't use it without sign-off).

**Outputs** (`--out`, default `data/aco/`):

| File | What it is |
| --- | --- |
| `html/<sha1>.html.gz` | Raw HTML, one file per page, so extraction never re-fetches |
| `pages.jsonl` | One row per URL: `status`, `lang`, `region`, `depth`, `fetched_at`. This is the checkpoint |
| `pages_text.jsonl` | One row per usable page: `url`, `title`, `sections[{heading,text}]`, `text`, `lang` |

**Statuses in `pages.jsonl`.**

| Status | Meaning | On re-run |
| --- | --- | --- |
| `ok` | Saved | Skipped, but its links still feed the frontier |
| `redirect` | HTTP or JS-stub redirect; target is queued if in scope | Skipped |
| `not-found` | 404/410 | Skipped |
| `robots-disallowed` | Blocked by robots.txt | Skipped |
| `shell` | JS app shell over plain HTTP (check-in, flight status) | Skipped |
| `error` | Non-200 or a bot-manager challenge page | Skipped |
| `throttled` | Timeouts/429/5xx after 3 tries | **Retried** |

To retry `error` rows, delete those lines from `pages.jsonl`. To recrawl everything, delete `data/aco/`.

**Reading the result.** `python -c "import json,collections; print(collections.Counter(json.loads(l)['status'] for l in open('data/aco/pages.jsonl')))"`. Expect mostly `ok`. A run full of `error` or `throttled` means the site is blocking you: stop, wait, and re-run with a larger `--delay`.

**What was left behind.** The platform's `aco-sync/v3` also does browser rendering (Playwright) for pages whose content arrives after JavaScript (some tab panes, `fleet.html`, `medical-mobility.html`), nightly change detection with ETags, EN/FR sibling pairing, Vacations and Cargo sites, and Postgres indexing. These were not ported. Pages needing a browser land as `shell`, or come back thinner than the live page. Compare a few against the live site before trusting coverage of those pages.

## 3. Test data

Copied from `evals/faq_retrieval/data` and `results/2026-10-26-non_negotiable` in `ac-cct-bravo-platform`.

| Set | Files | Size | Use |
| --- | --- | --- | --- |
| Non-negotiable | `data/non_negotiable/non_negotiables_FAQ.csv` | 123 questions | The originals: category, question, expected answer, expected link |
| | `seeds_2026-10-26.json`, `cases_2026-10-26.jsonl` | 246 rows | The same set expanded into EN/FR variants (`augmentation` field). Score against these |
| | `augment_cache.json` | | Cache of LLM translations/paraphrases, keyed by question hash |
| Synthetic (silver) | `data/silver/cases.jsonl` | 489 cases (245 EN, 244 FR) | Questions an LLM wrote from page text, each with `expected_urls` and facts backed by a verbatim quote |
| | `data/silver/pages.jsonl` | 100 pages | The page text those questions came from |
| | `cases.stats.json` | | Generation run: model, prompt version, rejects |

```python
from aco_crawler import testdata as t
t.load_non_negotiable_csv()      # 123 originals
t.load_non_negotiable_cases()    # 246 EN/FR rows (flat shape)
t.load_silver_cases()            # 489 cases (inputs/outputs shape)
t.load_silver_pages()            # 100 pages, with `web_url` and `text`
```

**Scoring.** A retrieval is a hit when a retrieved page URL matches one of `expected_urls` (silver) or `expected_links` (non-negotiable). The platform scores hit_rate@k, MAP@5, and MRR. The two sets answer different questions: non-negotiable asks whether the questions the business cares about get the right page, and silver gives volume and fact-level coverage but inherits the generator's bias toward what a page says.

**Corpus caveat.** The silver pages are the platform's *index* snapshot of 2026-10-22, not output of this crawler, and the URLs in the expected links are the live site's. If you retrieve over your own crawl, some expected URLs may be missing from it (out of scope, `shell`, or changed since). Count a case as *answerable* only if its expected URL is `ok` in `data/aco/pages.jsonl`, and report scores over the answerable subset as well as the full set:

```python
import json
from aco_crawler import testdata as t
ok = {json.loads(l)["url"] for l in open("data/aco/pages.jsonl") if json.loads(l)["status"] == "ok"}
answerable = [c for c in t.load_silver_cases() if any(u in ok for u in c["outputs"]["expected_urls"])]
```

Links in the non-negotiable data sometimes carry fragments (`...children.html#/`). Strip the fragment before comparing.

## 3a. Notebooks: prepare data and baseline

Run these in order, with the repo's `.venv` as the kernel (it has `aieng.advanced_rag`).

| Notebook | What it does | Network |
| --- | --- | --- |
| `00_prepare_data.ipynb` | Optionally runs the crawler (`RUN_CRAWL`), merges the crawl with the shipped silver pages into `data/prepared/corpus.jsonl`, builds `data/prepared/queries.jsonl` from both labelled sets, and prints how many questions the corpus can answer | Only with `RUN_CRAWL=True` |
| `01_harness_and_baseline.ipynb` | Scores BM25 and (with `RUN_DENSE=True`) a dense model and a BM25+dense hybrid (weighted RRF, weight sweep) at page level, by set and language; compares chunk sizes at equal text budget; adds fact-level scores for silver; lists misses | Only the dense model download |

`faq_baseline.py` holds the helpers both use. Both notebooks are saved with outputs from a run on the shipped pages only (no crawl): 100 pages, 526 of 687 questions answerable, BM25 hit@10 0.884 (the dense and hybrid sections are saved without results, because they need the embedding model). Those numbers change when the crawl grows the corpus, so re-run both notebooks after every crawl.

## 4. Refreshing the test data from the platform

These need the platform repo, its Postgres tunnel, and AWS access. They are not runnable from here.

```bash
# in ac-cct-bravo-platform
source scripts/faq_local_setup.sh tunnel
PYTHONPATH=. .venv/bin/python -m evals.faq_retrieval extract --sample 100   # pages.jsonl
PYTHONPATH=. .venv/bin/python -m evals.faq_retrieval generate               # silver cases.jsonl
```

Then copy `evals/faq_retrieval/data/{silver,non_negotiable}/` and the newest `results/*-non_negotiable/{seeds.json,cases.jsonl}` over the files here, and update the default filenames in `aco_crawler/testdata.py`.

## 5. Handling the data

- `non_negotiables_FAQ.csv` and the seeds are internal Air Canada content (business-chosen must-answer questions and approved answers). `data/silver/pages.jsonl` and your crawl output are public web pages. Confirm the repo's visibility and that sharing the non-negotiable set is allowed before pushing it anywhere public, including the `origin` remote. See [docs/private-data.md](../../docs/private-data.md).
- The crawl output (`data/aco/`) is git-ignored. It is large and reproducible.

## 6. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| Nearly every page `error` or `throttled` | Bot manager is blocking you. Stop, wait, raise `--delay`. Don't add workers |
| Many `shell` rows | Pages that render client-side. Not fixable over HTTP; needs the platform's Playwright path |
| `robots-disallowed` for everything | robots.txt fetch failed with a 5xx; the crawler fails closed. Re-run later |
| Crawl found few pages | A seed redirected out of scope, or the link graph was thin over HTTP. Check `redirect` rows in `pages.jsonl` |
| Extracted text has duplicated lines or menu text | Tune `extract_page` in `aco_crawler/extract.py` (`_NOISE_TAGS`, `_NOISE_SELECTORS`) |
| Test run hangs when started through `uv run --with ...` | First-time dependency download. Install the packages and run `python -m pytest` directly |

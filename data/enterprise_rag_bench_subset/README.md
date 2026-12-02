# EnterpriseRAG-Bench — 100-document hard-negative subset

A small slice of [onyx-dot-app/EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) (MIT licence) for fast RAG experiments. The full corpus is a fictional company ("Redwood Inference") with about 512k documents. The subset is built so that retrieval behaves like it does on the full corpus.

Everything is Markdown with YAML frontmatter.

| Path | Contents |
|---|---|
| `documents/<doc_id>.md` | 100 docs. The frontmatter has `doc_id`, `source_type`, `role` (`gold` / `hard_negative` / `random`) and `title`; the body is `# title` followed by the content. |
| `questions/<question_id>.md` | 24 questions. The frontmatter has `question_id`, `question_type`, `source_types`, `expected_doc_ids` and `hard_negative_doc_ids`. The body has the sections `## Question`, `## Gold answer` and `## Answer facts`. |
| `manifest.md` | Seed, embedder, and counts by role, source and question type |

## How it was built

`scripts/build_enterprise_rag_subset.py`, seed 42.

1. **31 gold docs.** 24 questions are sampled across 9 categories. `high_level` is left out because it needs the whole corpus. Every gold doc of each kept question is included, so every question can be answered from the subset.
2. **56 hard negatives.** For each question, BM25 over all 512k docs takes the top 200. These are reranked with `BAAI/bge-small-en-v1.5`, and the two rankings are merged with reciprocal rank fusion (RRF). The highest non-gold docs are taken in turns across the questions. Near-exact copies of a gold doc (cosine ≥ 0.97) are skipped, because they would probably contain the answer too.
3. **13 random docs** make up the background, drawn in proportion to each source's share of the corpus.

The 4 `info_not_found` questions also have mined hard negatives. These are on-topic docs that do not contain the answer, so they test whether a system abstains.

## Baseline (bge-small, dense only, 20 answerable questions)

| recall@1 | recall@3 | recall@5 | recall@10 |
|---|---|---|---|
| 0.35 | 0.67 | 0.77 | 0.91 |

Of the non-gold documents in the top 5, 69 of 79 are mined hard negatives. This leaves clear room for gains from hybrid search, reranking, query rewriting and other techniques.

```python
import re
from pathlib import Path

import yaml

ROOT = Path("data/enterprise_rag_bench_subset")

def load(path):
    _, front, body = path.read_text().split("---\n", 2)
    return {**yaml.safe_load(front), "body": body.strip()}

docs = [load(p) for p in sorted((ROOT / "documents").glob("*.md"))]
qs = [load(p) for p in sorted((ROOT / "questions").glob("*.md"))]
# The question text sits under "## Question" in each question's body.
for q in qs:
    q["question"] = re.search(r"## Question\n\n(.*?)\n\n## ", q["body"], re.S).group(1)
```

Caveats:
- 24 questions is a small sample, so read changes of a few points as noise.
- Scores here cannot be compared with the leaderboard.
- The source repeats 4 `doc_id`s; the build keeps the first row for each.
- The dataset card asks that benchmark data never appear in model training corpora.

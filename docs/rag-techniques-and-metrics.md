# RAG quality techniques, metrics and LLM-judge prompts

A working reference that collates three things: the quality techniques already in this repo, new techniques from recent arXiv papers, and the metrics and judge prompts we can use to compare them.

Method note: the repo sections come from reading module docstrings and class names, not from running code. The arXiv section comes from three web searches that returned titles and snippets only, so read a paper before building on it.

## 1. Techniques already in the repo (simplest to most complex)

| # | Technique | Where | What it does | LLM needed? | Non-LLM alternative |
|---|---|---|---|---|---|
| 1 | Plain dense retrieval (control) | `retrieval/retrievers.py`, `embedders.py` | bge-small embeddings, top-k in Qdrant | No (local embedder) | `HashEmbedder` for tests |
| 2 | Chunking strategies | `retrieval/chunkers.py` | Fixed, recursive token, semantic, sentence windows | No | |
| 3 | Table-aware chunking | `chunkers.py`, `retrieval/tables.py`, `ingestion/tables.py` | Keeps tables with their headers; scores structure preserved | No | |
| 4 | Query-template stripping | `pipeline/rewrite.py` (`TemplateRewriter`) | Removes known boilerplate from the question | No | |
| 5 | Correct query prompts | `embedders.py` | Applies each model's published query prefix | No | |
| 6 | BM25 sparse retrieval | `retrieval/sparse.py` | Lexical ranking | No | |
| 7 | Hybrid fusion (weighted RRF) | `sparse.py` | Merges dense and BM25 rankings | No | |
| 8 | SPLADE and ColBERT | `retrieval/representations.py` | Learned sparse expansion; per-token MaxSim | No (local encoders) | |
| 9 | Late chunking | `retrieval/late.py` | Embed whole document, then pool per chunk | No (long-context encoder) | |
| 10 | Metadata header chunks | `retrieval/contextual.py` (`header_chunks`) | Prepends document name and section heading | No | |
| 11 | Cross-encoder reranking | `retrieval/rerankers.py` | CPU rescoring of top candidates | No (local model) | |
| 12 | Parent-child / small-to-big | `pipeline/hierarchical.py` | Rank small chunks, read large parents | No | |
| 13 | Heuristic evidence grading | `pipeline/grading.py` (`HeuristicGrader`) | Term-overlap relevance score | No | |
| 14 | Contextual retrieval | `retrieval/contextual.py` | LLM writes a situating sentence per chunk before embedding | **Yes** (index time, per chunk) | Metadata headers (#10) |
| 15 | LLM query rewriting | `rewrite.py` (`LLMRewriter`) | Rewrites on retry using the grader's reason | **Yes** | `TemplateRewriter` (#4) |
| 16 | Grounded generation, citations, abstention | `pipeline/generate.py`, `evaluation/citations.py` | Answers only from sources; "not stated" is valid | **Yes** | |
| 17 | LLM evidence grading | `grading.py` (`LLMGrader`) | Per-passage correct/ambiguous/incorrect | **Yes** (one call per passage) | `HeuristicGrader` (#13) |
| 18 | Query decomposition | `answering.py` (`DecompositionAnalysis`) | Sub-questions, one retrieval each | **Yes** | |
| 19 | Corrective loop (CRAG-style) | `answering.py` (`CorrectivePolicy`), `spine.py` | Retrieve, grade, then answer, rewrite or abstain | Yes with LLM grader/rewriter | Heuristic grader + template rewriter |
| 20 | Mixed-source routing | `special_topics/mixed_source_routing` | Route to prose, tables (guarded SQL) or both | Depends on router | `EmbeddingRouter` |
| 21 | Visual-document handling | `special_topics/visual_documents` | Parse vs LLM-enrich vs embed page images | **Yes** for enrich/vision arms | Plain parsing |
| 22 | Program-based answering for numbers | `convfinqa_twin` (`--answer program`) | Model writes a calculation | **Yes** | Direct answer |
| 23 | IRCoT / interleaved retrieval | `cross_document_synthesis/synthesis_lab/ircot.py` | Next retrieval chosen from reasoning so far | **Yes** | |
| 24 | Agentic retrieval | `agents/loop.py`, `corpus_tools.py` | Agent uses `search`, `grep`, `open` with budgets | **Yes** | |
| 25 | Describe-your-data tools | `agents/profile.py` | Corpus profile becomes tools and prompt | **Yes** (agent) | |
| 26 | GraphRAG (extracted graph, LightRAG, HippoRAG 2) | `graphrag/` | One extraction pass, retrieval walks the graph | **Yes** for extraction; query-time mostly local | Plain dense control |

Groupings:
- No LLM at query time: #1-13. Runs offline on CPU.
- LLM at index time only: #14 and #26 extraction. Cost is paid once.
- LLM at query time: #15-25. Adds latency and cost per question; #13, #15 and #17 have non-LLM fallbacks.

Supporting code: `agents/plugins.py` caches responses and caps calls per question; `reasoning.py` and `agents/thinking.py` switch off reasoning-token spend.

## 2. New techniques from recent arXiv papers

| Idea | Paper | Fits where | LLM needed? |
|---|---|---|---|
| Reasoning ("verbal") reranker | [Verbal-R3](https://arxiv.org/pdf/2605.01399); Re³Rank (title only, see the [Agentic Era survey](https://arxiv.org/pdf/2611.30181)) | New arm next to `CrossEncoderReranker` | Yes |
| Reranker trained on generator feedback via RL | [Optimizing RAG Rerankers with LLM Feedback](https://arxiv.org/pdf/2604.02091) | Same | Yes (training) |
| Hierarchical retrieval tools for the agent | [A-RAG](https://arxiv.org/html/2602.03442v1) | Extends `agents/corpus_tools.py` | Yes |
| Keyword/grep retrieval vs embeddings | GrepRAG (2601.23254) and "Keyword search is all you need" (2602.23368), both cited in [Rethinking Agentic RAG](https://arxiv.org/pdf/2605.27123) | Matches `grep_probe.py` | Yes |
| Failure-aware repair of agentic runs | [Doctor-RAG](https://arxiv.org/pdf/2604.00865) | Extends the corrective loop | Yes |
| Token-efficient agentic RAG | [TeaRAG](https://arxiv.org/pdf/2511.05385) | Budget caps in `plugins.py` | Yes |
| RL search agents that avoid over-searching | [SAAS](https://arxiv.org/pdf/2605.29796), [R²-Searcher](https://arxiv.org/pdf/2606.28566) | Reference points for agent labs | Yes (training) |
| Is GraphRAG still needed under agentic search? | [RAGSearch](https://www.alphaxiv.org/de/abs/2604.09666) | Closest to `graph_or_not` | Yes |
| Graph retrieval that learns from experience | [LivingRAG](https://arxiv.org/pdf/2608.25960), [GTA-RAG](https://arxiv.org/pdf/2608.22479) | Graph arms | Yes |
| Late fusion of signals instead of a graph | [Less Is More](https://arxiv.org/pdf/2609.19417) | `visual_documents`, RRF | Mostly no |
| Per-query retriever choice | RAGCompass (title only) | Extends `mixed_source_routing` | Partly |
| Reranking and generation in one model | RankRAG, covered in the Agentic Era survey | Comparison arm | Yes |

Overviews: [SoK: Agentic RAG](https://arxiv.org/pdf/2603.07379), [RAG in the Agentic Era](https://arxiv.org/pdf/2611.30181). No 2026 late-interaction paper was found; a ColBERT-specific search is still open.

## 3. Metrics

### Already in `evaluation/`
- Retrieval: recall@k, hit@k, MRR, nDCG@k, retrieval-failure rate, all-gold recall, supporting recall.
- Abstention: null detection.
- Answers: exact match, token F1, LLM answer judge (`correct`, `grounded`, `abstained`), coverage judge.
- Citations: precision and recall, via an LLM checker or MiniCheck.
- Agents: tool-order trajectory score.
- Statistics and cost: paired bootstrap, McNemar's test, threshold sweep with priced operating points.

### Candidates to add

| Level | Metric | Why | LLM needed? | Status |
|---|---|---|---|---|
| Retrieval | Recall@k at fixed token budget | Fair across chunk sizes | No | Partly there (`budget_k`) |
| Retrieval | Context precision | Share of retrieved chunks that are relevant | Optional | New |
| Retrieval | Context utilisation | Whether the answer used the retrieved chunks | Yes | New |
| Retrieval | Latency p50/p95, cost per question | Rank arms by price and speed | No | Latency percentiles new |
| Generation | Nugget recall and precision | Share of gold facts the answer states ([Great Nugget Recall](https://arxiv.org/pdf/2504.15068), [LiveRAG](https://arxiv.org/pdf/2507.04942)) | Yes | New; `judge_coverage` is close |
| Generation | Claim-level faithfulness | Per-claim support check; one paper adds an HHEM-2.1 backstop ([2607.24663](https://arxiv.org/pdf/2607.24663v1)) | Yes, or HHEM | Partly (`MiniCheckChecker`) |
| Generation | Judge-vs-human support agreement | Trust in the judge ([TREC 2024](https://arxiv.org/pdf/2504.15205)) | Yes | `agreement` exists |
| Generation | Answer relevancy | Addresses the question, separate from correctness | Yes | New |
| Generation | Faithful-but-wrong rate | Grounded in wrong context ([survey](https://arxiv.org/pdf/2407.13193)) | Yes | New, computable from existing judge output |
| Abstention | Abstention precision/recall/F1 | | No | Partly there |
| Abstention | Risk-coverage curve and area under it | Accuracy as the pipeline answers more | No | New; fits the sweep |
| Abstention | Expected calibration error | Grader confidence vs actual accuracy | No | New |
| Agents | Tool calls per question, over-search rate | Wasted searches | No | New |
| Agents | Tokens per correct answer | Cost and quality in one number | No | New |
| Agents | Failure-mode taxonomy | Why runs fail | Yes | New |
| Judges | Cross-judge agreement | Guards against one judge's bias | Yes | New |

## 4. LLM-as-judge prompts

### Existing prompts

| Prompt | File | Produces | Input |
|---|---|---|---|
| `JUDGE_PROMPT` | `evaluation/answers.py:40` | `correct`, `grounded`, `abstained`, reason | Question, reference, evidence, answer |
| `COVERAGE_PROMPT` | `evaluation/answers.py:431` | Per-document covered flag | Question, required contributions, answer |
| `SUPPORT_PROMPT` | `evaluation/citations.py:137` | `support` = full / partial / none | Question, source text, one statement |
| `GRADE_PROMPT` | `pipeline/grading.py:387` | 0-1 passage relevance | Question, one passage |

Design rules they follow: judge each field independently; ask for JSON only plus a short reason; parse defensively with defaults; take the judge as a plain `complete(prompt) -> text` function so it can be cached, metered and batched; judge against supplied text only.

### New prompts to write

| Metric | Prompt idea | Output |
|---|---|---|
| Nugget recall/precision | Step 1 (cached per question): split the reference into atomic facts. Step 2: label each fact supports / partial / none against the answer. | Recall = share supported, partial = 0.5 |
| Claim-level faithfulness | Step 1: list the answer's claims. Step 2: reuse `SUPPORT_PROMPT` per claim against the evidence. | Share of claims fully supported |
| Answer relevancy | Ignoring correctness, does the answer address the question? 0, 0.5 or 1. | One score |
| Context utilisation | Which numbered passages did the answer rely on? | Used passages / retrieved passages |
| Context precision | Reuse `GRADE_PROMPT`; count passages scoring 0.5 or higher. | Share relevant |
| Faithful-but-wrong | No new prompt: `grounded` true and `correct` false. | Rate |
| Failure-mode taxonomy | Pick one cause: retrieval missed, evidence ignored, reasoning/arithmetic error, over-abstained, hallucinated. | Label counts |
| Pairwise preference | Which of A and B is better, or tie? Run in both orders. | Win rate, counting only verdicts where both orders agree |

### Making judge scores trustworthy
1. Hand-label about 50 answers and compute judge-vs-human agreement (`Agreement`, `citation_pairs` exist).
2. Use two different judge models and report their agreement.
3. Swap order in pairwise prompts.
4. Keep the judge separate from the answering model.
5. Run at temperature 0 with cached responses so scores reproduce.
6. Test the judge with known wrong and known abstaining answers (`evaluation/synthetic/nulls.py` can help).
7. Report bootstrap intervals on judge-based scores.

## 5. Suggested first step

Implement the nugget prompts plus a risk-coverage report. Both reuse `complete`, the cache and `paired_bootstrap`, so they fit the existing sweep.

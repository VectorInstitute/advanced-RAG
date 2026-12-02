"""Plan, run and tabulate one method grid across RI #2's four corpora.

The committed release covers MuSiQue and NaturalQuestions. MultiHop-RAG needs
an article rights record and FINTRAC needs a locally built snapshot, so their
reports live in the participant's arm store. Everything here reads saved
reports or builds command lines; only :func:`run_command` executes anything.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parents[1]

#: Methods every corpus can run through ``run_benchmark.py``.
CORE_METHODS = ("dense", "decomposition", "ircot")

#: Metrics shown in the cross-corpus tables, in order.
METRICS = (
    "token_f1",
    "exact_match",
    "recall_at_5",
    "recall_at_20",
    "generation_all_supports",
    "abstained",
    "failure",
)


@dataclass(frozen=True)
class CorpusPlan:
    """How one corpus enters the comparison."""

    name: str
    label: str
    tests: str
    per_category: int
    committed: bool
    needs: str


PLANS = (
    CorpusPlan(
        "musique",
        "MuSiQue",
        "Chained 2-4 hop questions over Wikipedia paragraphs",
        0,
        True,
        "nothing: committed reports",
    ),
    CorpusPlan(
        "nq",
        "NaturalQuestions",
        "Single-hop control over Wikipedia passages",
        0,
        True,
        "nothing: committed reports",
    ),
    CorpusPlan(
        "multihop-rag",
        "MultiHop-RAG (news)",
        "Inference, comparison and temporal questions over news articles",
        10,
        False,
        "an approved article ruling (--article-ruling)",
    ),
    CorpusPlan(
        "fintrac-test",
        "FINTRAC (test split)",
        "Lookups, cross-publication, list and compliance-scenario questions over FINTRAC intelligence",
        0,
        False,
        "a pinned snapshot from build_fintrac_corpus.py",
    ),
)
PLAN = {p.name: p for p in PLANS}


def report_path(arm_store: Path, corpus: str, method: str) -> Path:
    """Where a participant run for ``corpus`` and ``method`` is saved."""
    return Path(arm_store) / corpus / f"{method}.json"


def summary_path(arm_store: Path, corpus: str) -> Path:
    """Where the replayed summary for one participant corpus is saved."""
    return Path(arm_store) / corpus / "summary.json"


def benchmark_command(
    corpus: str,
    method: str,
    output: Path,
    *,
    per_category: int | None = None,
    workers: int = 4,
    article_ruling: Path | None = None,
) -> list[str]:
    """Return the ``run_benchmark.py --live`` command for one arm."""
    plan = PLAN[corpus]
    command = [
        sys.executable,
        str(LAB / "run_benchmark.py"),
        "--live",
        "--corpus",
        corpus,
        "--method",
        method,
        "--per-category",
        str(plan.per_category if per_category is None else per_category),
        "--workers",
        str(workers),
        "--output",
        str(output),
    ]
    if corpus == "multihop-rag":
        if article_ruling is None:
            raise ValueError("MultiHop-RAG runs need an article ruling")
        command += ["--article-ruling", str(article_ruling)]
    return command


def evaluation_command(reports: Sequence[Path], output: Path, *, article_ruling: Path | None = None) -> list[str]:
    """Return the ``run_evaluation.py`` command; scoring makes no model calls."""
    command = [sys.executable, str(LAB / "run_evaluation.py"), "--reports"]
    command += [str(p) for p in reports]
    command += ["--output", str(output)]
    if article_ruling is not None:
        command += ["--article-ruling", str(article_ruling)]
    return command


def run_command(command: Sequence[str]) -> None:
    """Run a lab command from the repository root with the package importable."""
    env = dict(os.environ)
    paths = [str(ROOT / "aieng-advanced-rag"), str(LAB)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    subprocess.run(list(command), cwd=ROOT, env=env, check=True)


def prerequisites(*, article_ruling: Path | None, fintrac_snapshot: Path) -> dict[str, tuple[bool, str]]:
    """Return, per corpus, whether it can run here and why not."""
    manifest = LAB / "fintrac" / "manifest.json"
    ruling_ok = article_ruling is not None and Path(article_ruling).exists()
    fintrac_ok = Path(fintrac_snapshot).exists() and manifest.exists()
    return {
        "musique": (True, "committed"),
        "nq": (True, "committed"),
        "multihop-rag": (
            ruling_ok,
            "ruling found" if ruling_ok else "set ARTICLE_RULING to an approved record",
        ),
        "fintrac-test": (
            fintrac_ok,
            "snapshot and manifest found" if fintrac_ok else "run build_fintrac_corpus.py --pin",
        ),
    }


def load_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON file, or return None when it does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    value: dict[str, Any] = json.loads(path.read_text())
    return value


def summary_rows(
    summary: Mapping[str, Any],
    *,
    corpus_label: Mapping[str, str] | None = None,
    group: str = "overall",
    methods: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Flatten a ``run_evaluation`` summary into one row per corpus and method.

    ``group`` is ``overall`` or a category name such as ``3-hop`` or
    ``cross-doc``; reports without that category are skipped.
    """
    labels = corpus_label or {p.name: p.label for p in PLANS}
    wanted = set(methods) if methods is not None else None
    rows = []
    for report in summary.get("reports", []):
        if wanted is not None and report["method"] not in wanted:
            continue
        scores = report["scores"].get(group)
        if scores is None:
            continue
        n = scores["questions"]
        usage = scores.get("usage", {})
        row = {
            "corpus": labels.get(report["corpus"], report["corpus"]),
            "group": group,
            "method": report["method"],
            "questions": n,
            "calls_per_question": usage.get("calls", 0) / n if n else 0.0,
            "cache_hits_per_question": usage.get("cache_hits", 0) / n if n else 0.0,
        }
        row.update({m: scores["metrics"].get(m) for m in METRICS})
        rows.append(row)
    return rows


def categories(summary: Mapping[str, Any]) -> list[str]:
    """Return the non-overall score groups present in a summary, in order."""
    seen: dict[str, None] = {}
    for report in summary.get("reports", []):
        for key in report["scores"]:
            if key != "overall":
                seen[key] = None
    return list(seen)


def comparison_rows(
    summary: Mapping[str, Any], *, corpus_label: Mapping[str, str] | None = None
) -> list[dict[str, Any]]:
    """Return paired comparisons against their controls with 95% intervals."""
    labels = corpus_label or {p.name: p.label for p in PLANS}
    rows = []
    for c in summary.get("comparisons", []):
        f1 = c["differences"]["token_f1"]
        support = c["differences"].get("generation_all_supports", {})
        rows.append(
            {
                "corpus": labels.get(c["corpus"], c["corpus"]),
                "method": c["method"],
                "control": c["control"],
                "questions": c["questions"],
                "f1_diff": f1["mean"],
                "f1_low": f1["low"],
                "f1_high": f1["high"],
                "supports_diff": support.get("mean"),
                "supported": c["quality_improvement_supported"],
                "added_calls": c.get("added_calls"),
            }
        )
    return rows


def headroom_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Recall the reader never sees: evidence found in the top 20 but not the top 5."""
    out = []
    for r in rows:
        if r.get("recall_at_5") is None or r.get("recall_at_20") is None:
            continue
        out.append(
            {
                "corpus": r["corpus"],
                "method": r["method"],
                "recall_at_5": r["recall_at_5"],
                "recall_at_20": r["recall_at_20"],
                "rerank_headroom": r["recall_at_20"] - r["recall_at_5"],
                "generation_all_supports": r["generation_all_supports"],
            }
        )
    return out


def paired_answers(
    reports: Mapping[str, Mapping[str, Any]],
    *,
    gold: Mapping[str, Sequence[str]] | None = None,
    question_ids: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Line up per-question answers and token F1 across methods for one corpus.

    ``reports`` maps method name to a saved report. Live reports store answers
    but not per-question scores, so F1 is computed against ``gold`` (question ID
    to accepted answers) with the shared scorer; abstentions and failures score
    zero. Exported reports carry ``token_f1`` and no answer text, and their
    stored score is used.
    """
    from aieng.advanced_rag.evaluation.multihop import token_f1  # noqa: PLC0415

    by_method = {m: {r["question_id"]: r for r in rep.get("records", [])} for m, rep in reports.items()}
    if question_ids is not None:
        ids = list(question_ids)
    elif by_method:
        ids = sorted(set.intersection(*(set(v) for v in by_method.values())))
    else:
        ids = []
    rows = []
    for qid in ids:
        row: dict[str, Any] = {"question_id": qid}
        for method, records in by_method.items():
            record = records.get(qid) or {}
            answer = record.get("answer", "")
            if "token_f1" in record and "answer" not in record:
                score = float(record["token_f1"])
            elif gold is not None and qid in gold and record:
                spoken = "" if record.get("abstained", True) or record.get("failure") else answer
                score = token_f1(spoken, list(gold[qid]))
            else:
                score = None
            row[f"{method}_answer"] = answer
            row[f"{method}_token_f1"] = score
        rows.append(row)
    return rows


def fintrac_questions() -> dict[str, dict[str, Any]]:
    """Return the committed FINTRAC questions by ID (no article text)."""
    payload = json.loads((LAB / "fintrac" / "questions.json").read_text())
    return {q["id"]: q for q in payload["questions"]}


def item_recall_rows(
    reports: Mapping[str, Mapping[str, Any]], questions: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Mean item recall per method and category for questions with required items.

    List and scenario answers can be right in substance and still score low
    token F1, so each answer is also scored by the share of required items it
    names. Abstentions and failures score zero.
    """
    from aieng.advanced_rag.corpora.fintrac import item_recall  # noqa: PLC0415

    rows = []
    for method, report in reports.items():
        totals: dict[str, list[float]] = {}
        for record in report.get("records", []):
            q = questions.get(record["question_id"])
            if not q or not q.get("items"):
                continue
            spoken = "" if record.get("abstained", True) or record.get("failure") else record.get("answer", "")
            totals.setdefault(q["category"], []).append(item_recall(spoken, q["items"]))
        for category, scores in sorted(totals.items()):
            rows.append(
                {
                    "method": method,
                    "category": category,
                    "questions": len(scores),
                    "item_recall": sum(scores) / len(scores),
                    "complete": sum(score == 1.0 for score in scores) / len(scores),
                }
            )
    return rows
